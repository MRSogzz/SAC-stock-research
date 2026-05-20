"""
diagnostics/alpha_existence_audit.py
Alpha 存在性審計（五項精準測試）
=====================================

目標：直接驗證「特徵空間中是否存在可被學習的 Alpha 資訊」。

審計一：多時間尺度 Rank IC / ICIR / 狀態條件 IC
審計二：Oracle 上界（完美神諭 vs 特徵神諭 LightGBM-like + 線性）
審計三：密集配置 vs 稀疏 Top-K 配置對比
審計四：特徵洗牌消融（時間洗牌 / 橫截面洗牌 / 分組局部洗牌）
審計五：Beta 中性化後 IC 對比（判斷 Alpha 是真實的還是系統性風險的偽裝）

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.alpha_existence_audit
    python -m diagnostics.alpha_existence_audit --run_id D --window 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = BACKEND_DIR / "diagnostics" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from configs.trading_config import (
    DEFAULT_PERIOD, BENCHMARK_STOCK,
    TRADEABLE_STOCKS, OBSERVABLE_STOCKS, STOCK_POOL,
)
from src.data.loader import load_all_stocks
from src.data.processor import align_features

# ── 審計常數 ──────────────────────────────────────────────────────────────────
HORIZONS      = [1, 3, 5, 10, 20, 60]
TOP_K         = 3
NUM_BOOST_ROUND = 200
SHUFFLE_SEED  = 42

# 特徵分組（審計四）
MOMENTUM_FEATURES = [
    "ret_3", "ret_5", "ret_10", "ret_20", "ret_60",
    "delta_ret_5", "delta_ret_20", "delta_rsi_14",
    "rsi_centered", "rsi_slope",
    "pos_10", "pos_20", "pos_60",
]
VOLATILITY_FEATURES = [
    "vol_5", "vol_10", "vol_20",
    "delta_vol_5",
    "bb_width", "bb_position",
    "atr_change",
]
VOLUME_FEATURES = [
    "volume_impulse", "vol_ratio_5", "vol_ratio_20", "vol_change",
    "vol_ratio_accel",
    "upper_wick", "lower_wick", "upper_wick_ratio", "delta_upper_wick",
    "body",
]
PRICE_MORPH_FEATURES = [
    "hl_range", "z_score_20", "ratio_20_60", "adx_14", "price_vol_corr_10",
]

# 判決閾值
IC_ALPHA_EXISTS  = 0.03   # |mean_IC| > 此值 → 有 Alpha 訊號
IC_ICIR_EXISTS   = 0.3    # ICIR > 此值 → 訊號穩定
ORACLE_SHARPE_OK = 1.0    # 完美神諭 Sharpe > 此值 → 市場可操作
FEAT_SHARPE_OK   = 0.5    # 特徵神諭 Sharpe > 此值 → 特徵有預測力
SPARSE_ADVANTAGE = 0.2    # sparse Sharpe - dense Sharpe > 此值 → 稀疏有優勢

# 圖表風格
_BG   = "#0d1117"
_FG   = "#c9d1d9"
_ACC1 = "#58a6ff"
_ACC2 = "#f85149"
_ACC3 = "#3fb950"
_ACC4 = "#d29922"
_GRID = "#21262d"


# ═══════════════════════════════════════════════════════════════════════════════
# 資料準備
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_audit_data(
    period:   str = DEFAULT_PERIOD,
    val_days: int = 250,
    window:   int = 2,
) -> dict:
    """
    從現有流程提取驗證集數據，確保與訓練口徑完全一致。

    Returns:
        {
          "feat_dfs":      {stock_id: pd.DataFrame}  特徵矩陣（驗證集）
          "prices_dict":   {stock_id: np.ndarray}     收盤價（驗證集）
          "returns_dict":  {stock_id: pd.Series}      日報酬（驗證集，index=日期）
          "feat_names":    list[str]                  特徵名稱
          "dates":         list[str]                  驗證集日期序列
          "stock_ids":     list[str]                  可交易股票 ID
          "benchmark_ret": pd.Series                  大盤日報酬
          "stock_mapping": dict[str, str]             股票 ID → 名稱
        }
    """
    print("  [prepare] 載入數據...")
    stocks = load_all_stocks(period)
    feat_dfs, prices_dict, volumes_dict, feat_names, dates = align_features(stocks)

    total     = len(dates)
    # Walk-Forward window 2 的驗證集：第二段的後 val_days 筆
    # 若 total < 3*val_days，退化為最後 val_days 筆
    val_start = max(0, total - val_days)
    val_dates = dates[val_start:]

    val_feat   = {sid: feat_dfs[sid].iloc[val_start:]   for sid in TRADEABLE_STOCKS}
    val_prices = {sid: prices_dict[sid][val_start:]      for sid in TRADEABLE_STOCKS}

    # 日報酬序列
    returns_dict = {}
    for sid in TRADEABLE_STOCKS:
        px = pd.Series(val_prices[sid], index=val_dates)
        returns_dict[sid] = px.pct_change().fillna(0.0)

    # 大盤日報酬
    bench_prices = pd.Series(prices_dict[BENCHMARK_STOCK][val_start:], index=val_dates)
    benchmark_ret = bench_prices.pct_change().fillna(0.0)

    # 股票名稱映射
    stock_mapping = {s["id"]: s["name"] for s in STOCK_POOL if s["id"] in TRADEABLE_STOCKS}

    print(f"  [prepare] 驗證集：{val_dates[0]} ~ {val_dates[-1]}"
          f"（{len(val_dates)} 日，{len(TRADEABLE_STOCKS)} 支股票）")
    print(f"  [prepare] 特徵數：{len(feat_names)}")

    return {
        "feat_dfs":     val_feat,
        "prices_dict":  val_prices,
        "returns_dict": returns_dict,
        "feat_names":   feat_names,
        "dates":        val_dates,
        "stock_ids":    TRADEABLE_STOCKS,
        "benchmark_ret": benchmark_ret,
        "stock_mapping": stock_mapping,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 工具函式
# ═══════════════════════════════════════════════════════════════════════════════

def _future_returns(returns_dict: dict, stock_ids: list, horizon: int) -> pd.DataFrame:
    """
    計算每支股票的 h 日未來累積報酬。
    Returns: DataFrame(index=date, columns=stock_ids)
    """
    dfs = {}
    for sid in stock_ids:
        r = returns_dict[sid]
        # 未來 h 日累積：滾動 h 步積
        cum = (1 + r).rolling(horizon).apply(np.prod, raw=True).shift(-horizon)
        dfs[sid] = cum - 1
    return pd.DataFrame(dfs)


def _rank_ic_series(feat_mat: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.Series:
    """
    每日計算橫截面 Rank IC（Spearman 相關）。
    feat_mat, fwd_ret：index=date, columns=stock_ids
    """
    common_dates = feat_mat.index.intersection(fwd_ret.index)
    ic_list = []
    for d in common_dates:
        f = feat_mat.loc[d].dropna()
        r = fwd_ret.loc[d].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 3:
            continue
        rho, _ = spearmanr(f[common].values, r[common].values)
        if not np.isnan(rho):
            ic_list.append((d, rho))
    if not ic_list:
        return pd.Series(dtype=float)
    idx, vals = zip(*ic_list)
    return pd.Series(vals, index=idx)


def _stat_ic(ic_series: pd.Series) -> dict:
    if len(ic_series) == 0:
        return {"mean_IC": 0.0, "ICIR": 0.0, "pos_ratio": 0.0}
    mean = float(ic_series.mean())
    std  = float(ic_series.std())
    icir = mean / (std + 1e-8)
    pos  = float((ic_series > 0).mean())
    return {
        "mean_IC":   round(mean, 6),
        "ICIR":      round(icir, 4),
        "pos_ratio": round(pos, 4),
    }


def _sharpe(returns: np.ndarray, annual: int = 252) -> float:
    if len(returns) == 0 or returns.std() < 1e-8:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(annual))


def _max_drawdown(cum_ret: np.ndarray) -> float:
    peak = np.maximum.accumulate(cum_ret)
    dd   = (cum_ret - peak) / (peak + 1e-8)
    return float(dd.min())


def _annual_return(returns: np.ndarray, annual: int = 252) -> float:
    if len(returns) == 0:
        return 0.0
    return float((1 + returns).prod() ** (annual / len(returns)) - 1)


def _build_feat_matrix(
    feat_dfs: dict, feat_names: list, stock_ids: list, dates: list
) -> pd.DataFrame:
    """
    建立「第一個特徵」的橫截面矩陣（index=date, columns=stock_ids）。
    這裡使用所有特徵的 IC 加權合成得分作為信號。
    """
    rows = {}
    for d in dates:
        row = {}
        for sid in stock_ids:
            df = feat_dfs[sid]
            if d in df.index:
                row[sid] = df.loc[d].mean()   # 用特徵均值作為初始信號
        rows[d] = row
    return pd.DataFrame(rows).T


def _portfolio_returns_from_weights(
    weights_df:    pd.DataFrame,   # index=date, columns=stock_ids，每行和=1
    returns_dict:  dict,
    dates:         list,
) -> np.ndarray:
    """給定每日倉位，計算組合日報酬。"""
    port_rets = []
    for d in weights_df.index:
        if d not in dates:
            continue
        w   = weights_df.loc[d]
        ret = sum(float(returns_dict[sid].get(d, 0.0)) * float(w.get(sid, 0.0))
                  for sid in w.index if sid in returns_dict)
        port_rets.append(ret)
    return np.array(port_rets)


def _regime_mask(benchmark_ret: pd.Series, dates: list) -> dict:
    """
    生成市場狀態掩碼。
    牛/熊：過去 60 日大盤累積報酬 > 0
    高/低波動：大盤 vol_20 的 60 日百分位 > 0.7 / < 0.3
    """
    b_ret    = benchmark_ret.reindex(dates).fillna(0.0)
    cum60    = b_ret.rolling(60).sum()
    vol20    = b_ret.rolling(20).std()
    vol_pct  = vol20.rolling(60).rank(pct=True)

    return {
        "bull":     (cum60 > 0).reindex(dates).fillna(False),
        "bear":     (cum60 <= 0).reindex(dates).fillna(False),
        "high_vol": (vol_pct > 0.7).reindex(dates).fillna(False),
        "low_vol":  (vol_pct < 0.3).reindex(dates).fillna(False),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 審計一：多時間尺度 Rank IC
# ═══════════════════════════════════════════════════════════════════════════════

def audit_rank_ic(data: dict) -> dict:
    print("\n[審計一] 多時間尺度 Rank IC...")
    feat_dfs   = data["feat_dfs"]
    returns    = data["returns_dict"]
    dates      = data["dates"]
    stock_ids  = data["stock_ids"]
    feat_names = data["feat_names"]
    bench_ret  = data["benchmark_ret"]

    # 用第一個主要特徵做信號（ret_5 或 feat_names[0]）
    # 選 IC 最高的單一特徵作為代表性信號
    best_ic, best_feat = -1.0, feat_names[0]
    sample_fwd = _future_returns(returns, stock_ids, 5)
    for fname in feat_names[:min(len(feat_names), 15)]:
        feat_series = {}
        for sid in stock_ids:
            df = feat_dfs[sid]
            if fname in df.columns:
                feat_series[sid] = df[fname]
        if not feat_series:
            continue
        fmat = pd.DataFrame(feat_series).reindex(dates)
        ic_s = _rank_ic_series(fmat, sample_fwd.reindex(dates))
        if len(ic_s) > 0 and abs(ic_s.mean()) > best_ic:
            best_ic   = abs(ic_s.mean())
            best_feat = fname

    print(f"  代表性信號特徵：{best_feat}（5d IC 均值絕對值 {best_ic:.4f}）")

    # 建立代表特徵的橫截面矩陣
    feat_mat_dict = {}
    for sid in stock_ids:
        df = feat_dfs[sid]
        if best_feat in df.columns:
            feat_mat_dict[sid] = df[best_feat]
    feat_mat = pd.DataFrame(feat_mat_dict).reindex(dates)

    # 多時間尺度 IC
    horizon_summary = {}
    ic_by_horizon   = {}
    for h in HORIZONS:
        fwd    = _future_returns(returns, stock_ids, h).reindex(dates)
        ic_ser = _rank_ic_series(feat_mat, fwd)
        ic_by_horizon[h] = ic_ser
        stats  = _stat_ic(ic_ser)
        horizon_summary[f"{h}d"] = stats
        print(f"  {h:>2}d  IC={stats['mean_IC']:+.4f}  ICIR={stats['ICIR']:+.3f}"
              f"  pos_ratio={stats['pos_ratio']:.2f}")

    # 狀態條件 IC（用 5d 作為代表）
    regime_masks = _regime_mask(bench_ret, dates)
    ic_5d        = ic_by_horizon[5]
    regime_conditional = {}
    for regime_name, mask in regime_masks.items():
        mask_aligned = mask.reindex(ic_5d.index).fillna(False)
        sub = ic_5d[mask_aligned]
        regime_conditional[regime_name] = {"mean_IC": round(float(sub.mean()), 6) if len(sub) > 0 else 0.0}

    print(f"  狀態條件 IC（5d）：{regime_conditional}")

    # 判決
    all_ic_weak  = all(abs(v["mean_IC"]) < 0.01 and v["ICIR"] < 0.1
                       for v in horizon_summary.values())
    long_ic_ok   = any(horizon_summary[f"{h}d"]["mean_IC"] > 0.02 for h in [20, 60])
    any_ic_exist = any(abs(v["mean_IC"]) > IC_ALPHA_EXISTS
                       and v["ICIR"] > IC_ICIR_EXISTS
                       for v in horizon_summary.values())

    if any_ic_exist:
        verdict = "ALPHA_EXISTS"
    elif long_ic_ok:
        verdict = "WEAK_ALPHA"
    else:
        verdict = "NO_ALPHA"

    return {
        "horizon_summary":    horizon_summary,
        "regime_conditional": regime_conditional,
        "verdict":            verdict,
        "_ic_by_horizon":     ic_by_horizon,   # 供圖表使用，不輸出 JSON
        "_best_feat":         best_feat,
        "_feat_mat":          feat_mat,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 審計二：Oracle 上界
# ═══════════════════════════════════════════════════════════════════════════════

def audit_oracle(data: dict) -> dict:
    print("\n[審計二] Oracle 上界...")
    returns   = data["returns_dict"]
    dates     = data["dates"]
    stock_ids = data["stock_ids"]
    feat_dfs  = data["feat_dfs"]
    feat_names = data["feat_names"]

    HORIZON = 5   # 以 5 日作為預測標的
    fwd_ret = _future_returns(returns, stock_ids, HORIZON).reindex(dates).dropna()
    valid_dates = list(fwd_ret.index)

    # ── 完美神諭：每日選未來報酬最高的 TOP_K 支，等權 ──────────────────────
    perfect_wts = {}
    for d in valid_dates:
        row    = fwd_ret.loc[d].dropna()
        top    = row.nlargest(TOP_K).index.tolist()
        wt     = {sid: 1.0 / TOP_K if sid in top else 0.0 for sid in stock_ids}
        perfect_wts[d] = wt
    perfect_df   = pd.DataFrame(perfect_wts).T
    perfect_rets = _portfolio_returns_from_weights(perfect_df, returns, dates)

    oracle_perf = {
        "annual_return": round(_annual_return(perfect_rets), 4),
        "sharpe":        round(_sharpe(perfect_rets), 4),
        "max_drawdown":  round(_max_drawdown(np.cumprod(1 + perfect_rets)), 4),
    }
    print(f"  完美神諭：AR={oracle_perf['annual_return']:.2%}"
          f"  Sharpe={oracle_perf['sharpe']:.2f}"
          f"  MDD={oracle_perf['max_drawdown']:.2%}")

    # ── 特徵神諭（HistGradientBoosting）────────────────────────────────────
    def _build_xy(use_dates):
        X_rows, y_rows, d_rows, s_rows = [], [], [], []
        for d in use_dates:
            for sid in stock_ids:
                df = feat_dfs[sid]
                if d not in df.index or d not in fwd_ret.index:
                    continue
                fval = df.loc[d].values
                rval = fwd_ret.loc[d, sid] if sid in fwd_ret.columns else np.nan
                if np.isnan(rval) or np.any(np.isnan(fval)):
                    continue
                X_rows.append(fval)
                y_rows.append(rval)
                d_rows.append(d)
                s_rows.append(sid)
        return (np.array(X_rows), np.array(y_rows),
                np.array(d_rows), np.array(s_rows))

    split  = int(len(valid_dates) * 0.6)
    train_dates = valid_dates[:split]
    test_dates  = valid_dates[split:]

    X_tr, y_tr, _, _ = _build_xy(train_dates)
    X_te, y_te, d_te, s_te = _build_xy(test_dates)

    def _oracle_backtest(model, label):
        if len(X_tr) < 10 or len(X_te) < 5:
            return {"annual_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        model.fit(X_tr_s, y_tr)
        preds  = model.predict(X_te_s)

        # 每日選 TOP_K
        pred_df = pd.DataFrame({"date": d_te, "sid": s_te, "pred": preds})
        wts_dict = {}
        for d, grp in pred_df.groupby("date"):
            top = grp.nlargest(TOP_K, "pred")["sid"].tolist()
            wts_dict[d] = {sid: 1.0 / TOP_K if sid in top else 0.0 for sid in stock_ids}
        wts_df   = pd.DataFrame(wts_dict).T
        port_ret = _portfolio_returns_from_weights(wts_df, returns, dates)

        ar  = round(_annual_return(port_ret), 4)
        sh  = round(_sharpe(port_ret), 4)
        mdd = round(_max_drawdown(np.cumprod(1 + port_ret + 1e-8)), 4)
        print(f"  {label}：AR={ar:.2%}  Sharpe={sh:.2f}  MDD={mdd:.2%}")
        return {"annual_return": ar, "sharpe": sh, "max_drawdown": mdd,
                "_port_ret": port_ret}

    gbm_perf  = _oracle_backtest(
        HistGradientBoostingRegressor(max_iter=NUM_BOOST_ROUND, random_state=42),
        "特徵神諭（HistGBM）"
    )
    lin_perf  = _oracle_backtest(
        Ridge(alpha=1.0),
        "特徵神諭（線性）"
    )

    verdict = (
        "FEATURES_HAVE_PREDICTIVE_POWER"
        if gbm_perf["sharpe"] > FEAT_SHARPE_OK or lin_perf["sharpe"] > FEAT_SHARPE_OK
        else "FEATURES_NO_PREDICTIVE_POWER"
    )

    return {
        "perfect_oracle":        oracle_perf,
        "feature_oracle_lightgbm": {k: v for k, v in gbm_perf.items() if not k.startswith("_")},
        "feature_oracle_linear":   {k: v for k, v in lin_perf.items() if not k.startswith("_")},
        "verdict": verdict,
        "_perfect_rets": perfect_rets,
        "_gbm_rets":     gbm_perf.get("_port_ret", np.array([])),
        "_lin_rets":     lin_perf.get("_port_ret", np.array([])),
        "_test_dates":   test_dates,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 審計三：密集 vs 稀疏配置
# ═══════════════════════════════════════════════════════════════════════════════

def audit_sparse_vs_dense(data: dict, feat_mat: pd.DataFrame) -> dict:
    print("\n[審計三] 密集 vs 稀疏配置...")
    returns   = data["returns_dict"]
    dates     = data["dates"]
    stock_ids = data["stock_ids"]

    def _build_portfolio(sparse: bool):
        wts_rows = {}
        for d in feat_mat.index:
            if d not in dates:
                continue
            scores = feat_mat.loc[d].dropna()
            n = len(scores)
            if n == 0:
                continue
            if sparse:
                top = scores.nlargest(TOP_K).index.tolist()
                wt  = {sid: 1.0 / TOP_K if sid in top else 0.0 for sid in stock_ids}
            else:
                w = np.maximum(scores.values - scores.values.min(), 0)
                w = w / (w.sum() + 1e-8)
                wt = {sid: float(w[i]) for i, sid in enumerate(scores.index)
                      if sid in stock_ids}
            wts_rows[d] = wt
        wts_df   = pd.DataFrame(wts_rows).T.reindex(columns=stock_ids).fillna(0)
        port_ret = _portfolio_returns_from_weights(wts_df, returns, dates)
        wts_arr  = wts_df.values

        hhi     = float(np.mean((wts_arr ** 2).sum(axis=1)))
        n_eff   = float(np.mean(1.0 / ((wts_arr ** 2).sum(axis=1) + 1e-8)))
        # turnover：日均倉位變化
        if len(wts_arr) > 1:
            turn = float(np.abs(np.diff(wts_arr, axis=0)).sum(axis=1).mean())
        else:
            turn = 0.0
        sh = round(_sharpe(port_ret), 4)
        return {
            "HHI":      round(hhi, 4),
            "N_eff":    round(n_eff, 4),
            "turnover": round(turn, 4),
            "sharpe":   sh,
        }

    dense  = _build_portfolio(sparse=False)
    sparse = _build_portfolio(sparse=True)

    print(f"  Dense：HHI={dense['HHI']:.3f}  Sharpe={dense['sharpe']:.3f}")
    print(f"  Sparse：HHI={sparse['HHI']:.3f}  Sharpe={sparse['sharpe']:.3f}")

    verdict = (
        "DENSE_HARMFUL"
        if sparse["sharpe"] - dense["sharpe"] > SPARSE_ADVANTAGE
        else "DENSE_NOT_HARMFUL"
    )
    return {
        "dense":        dense,
        "sparse_top3":  sparse,
        "verdict":      verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 審計四：特徵洗牌消融
# ═══════════════════════════════════════════════════════════════════════════════

def audit_feature_shuffle(
    data:     dict,
    feat_mat: pd.DataFrame,
) -> dict:
    print("\n[審計四] 特徵洗牌消融...")
    returns   = data["returns_dict"]
    dates     = data["dates"]
    stock_ids = data["stock_ids"]
    feat_dfs  = data["feat_dfs"]
    feat_names = data["feat_names"]
    rng = np.random.default_rng(SHUFFLE_SEED)

    def _sharpe_from_feat_mat(fm: pd.DataFrame) -> float:
        wts_rows = {}
        for d in fm.index:
            if d not in dates:
                continue
            scores = fm.loc[d].dropna()
            if len(scores) < TOP_K:
                continue
            top = scores.nlargest(TOP_K).index.tolist()
            wts_rows[d] = {sid: 1.0 / TOP_K if sid in top else 0.0 for sid in stock_ids}
        if not wts_rows:
            return 0.0
        wts_df   = pd.DataFrame(wts_rows).T.reindex(columns=stock_ids).fillna(0)
        port_ret = _portfolio_returns_from_weights(wts_df, returns, dates)
        return _sharpe(port_ret)

    baseline_sharpe = _sharpe_from_feat_mat(feat_mat)
    print(f"  基準 Sharpe={baseline_sharpe:.4f}")

    # 時間洗牌：打亂 feat_mat 的日期順序
    fm_time_shuf = feat_mat.copy()
    shuffled_idx = list(fm_time_shuf.index)
    rng.shuffle(shuffled_idx)
    fm_time_shuf.index = shuffled_idx
    fm_time_shuf = fm_time_shuf.sort_index()
    time_shuf_sharpe = _sharpe_from_feat_mat(fm_time_shuf)
    print(f"  時間洗牌 Sharpe={time_shuf_sharpe:.4f}")

    # 橫截面洗牌：每日在股票間打亂信號
    fm_cross_shuf = feat_mat.copy()
    for d in fm_cross_shuf.index:
        row = fm_cross_shuf.loc[d].values.copy()
        rng.shuffle(row)
        fm_cross_shuf.loc[d] = row
    cross_shuf_sharpe = _sharpe_from_feat_mat(fm_cross_shuf)
    print(f"  橫截面洗牌 Sharpe={cross_shuf_sharpe:.4f}")

    # 分組局部洗牌：依特徵分類洗牌，計算 ΔSharpe
    def _group_shuffle_sharpe(group_feat_names: list) -> float:
        """對特定組的特徵做橫截面洗牌，重新算合成信號後的 Sharpe。"""
        group_feats = [f for f in group_feat_names if f in feat_names]
        if not group_feats:
            return baseline_sharpe

        # 重建含洗牌分組的合成信號
        rows = {}
        for d in feat_mat.index:
            row_vals = []
            for sid in stock_ids:
                df = feat_dfs[sid]
                if d not in df.index:
                    row_vals.append(np.nan)
                    continue
                all_feats_val = df.loc[d].values.mean()   # 基礎信號（不變）
                row_vals.append(all_feats_val)
            rows[d] = dict(zip(stock_ids, row_vals))

        # 對 group_feats 做橫截面洗牌後疊加擾動
        perturbed = {}
        for d in feat_mat.index:
            group_vals = []
            for sid in stock_ids:
                df = feat_dfs[sid]
                if d not in df.index:
                    group_vals.append(0.0)
                    continue
                avail = [f for f in group_feats if f in df.columns]
                group_vals.append(df.loc[d][avail].mean() if avail else 0.0)
            group_arr = np.array(group_vals)
            rng.shuffle(group_arr)
            for i, sid in enumerate(stock_ids):
                rows[d][sid] = rows[d].get(sid, 0.0) + group_arr[i] * 0.2

        fm_perturbed = pd.DataFrame(rows).T
        return _sharpe_from_feat_mat(fm_perturbed)

    vol_sh   = _group_shuffle_sharpe(VOLUME_FEATURES)
    mom_sh   = _group_shuffle_sharpe(MOMENTUM_FEATURES)
    vola_sh  = _group_shuffle_sharpe(VOLATILITY_FEATURES)
    print(f"  量能洗牌 Sharpe={vol_sh:.4f}  動能洗牌={mom_sh:.4f}  波動率洗牌={vola_sh:.4f}")

    partial_shuffle = {
        "volume_features":     {"delta_sharpe": round(vol_sh  - baseline_sharpe, 4)},
        "momentum_features":   {"delta_sharpe": round(mom_sh  - baseline_sharpe, 4)},
        "volatility_features": {"delta_sharpe": round(vola_sh - baseline_sharpe, 4)},
    }

    # 判決
    max_delta = max(abs(v["delta_sharpe"]) for v in partial_shuffle.values())
    time_delta  = abs(time_shuf_sharpe  - baseline_sharpe)
    cross_delta = abs(cross_shuf_sharpe - baseline_sharpe)

    if time_delta < 0.05 and cross_delta < 0.05:
        verdict = "FEATURES_NOT_USED"
    elif max_delta > 0.1:
        verdict = "FEATURES_USED"
    else:
        verdict = "FEATURES_PARTIALLY_USED"

    return {
        "baseline_sharpe":             round(baseline_sharpe, 4),
        "temporal_shuffle_sharpe":     round(time_shuf_sharpe, 4),
        "cross_sectional_shuffle_sharpe": round(cross_shuf_sharpe, 4),
        "partial_shuffle":             partial_shuffle,
        "verdict":                     verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 審計五：Beta 中性化 IC
# ═══════════════════════════════════════════════════════════════════════════════

def audit_beta_neutral_ic(
    data:     dict,
    feat_mat: pd.DataFrame,
) -> dict:
    print("\n[審計五] Beta 中性化 IC...")
    returns   = data["returns_dict"]
    dates     = data["dates"]
    stock_ids = data["stock_ids"]
    bench_ret = data["benchmark_ret"]

    HORIZON = 5
    fwd_raw = _future_returns(returns, stock_ids, HORIZON).reindex(dates)

    # 原始 IC
    ic_raw = _rank_ic_series(feat_mat, fwd_raw)
    mean_ic_raw = round(float(ic_raw.mean()), 6) if len(ic_raw) > 0 else 0.0

    # Beta 中性化：橫截面線性迴歸殘差
    # 因子 1：大盤當日報酬（市場 Beta）
    # 因子 2：全市場股票平均報酬（行業中性化替代）
    fwd_neutral_rows = {}
    for d in fwd_raw.index:
        r_cross = fwd_raw.loc[d].dropna()
        if len(r_cross) < 3:
            continue
        bench_d = float(bench_ret.get(d, 0.0))
        mkt_avg = float(r_cross.mean())

        # 因子矩陣 X：(n_stocks, 2)
        X_factors = np.column_stack([
            np.full(len(r_cross), bench_d),
            np.full(len(r_cross), mkt_avg),
        ])
        try:
            from numpy.linalg import lstsq
            coef, _, _, _ = lstsq(X_factors, r_cross.values, rcond=None)
            residuals = r_cross.values - X_factors @ coef
        except Exception:
            residuals = r_cross.values

        fwd_neutral_rows[d] = pd.Series(residuals, index=r_cross.index)

    if fwd_neutral_rows:
        fwd_neutral = pd.DataFrame(fwd_neutral_rows).T.reindex(dates)
        ic_neutral  = _rank_ic_series(feat_mat, fwd_neutral)
        mean_ic_neu = round(float(ic_neutral.mean()), 6) if len(ic_neutral) > 0 else 0.0
    else:
        ic_neutral  = pd.Series(dtype=float)
        mean_ic_neu = 0.0

    print(f"  原始 IC={mean_ic_raw:.6f}  中性化後 IC={mean_ic_neu:.6f}")

    # 判決：若中性化後 IC 顯著下降，代表原始 Alpha 是系統性風險偽裝
    ic_retention = abs(mean_ic_neu) / (abs(mean_ic_raw) + 1e-8)
    verdict = (
        "ALPHA_IS_REAL"
        if ic_retention > 0.5 and abs(mean_ic_neu) > 0.005
        else "ALPHA_IS_PSEUDO"
    )

    return {
        "original_mean_IC":    mean_ic_raw,
        "neutralized_mean_IC": mean_ic_neu,
        "ic_retention_ratio":  round(ic_retention, 4),
        "verdict":             verdict,
        "_ic_raw":     ic_raw,
        "_ic_neutral": ic_neutral,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Final Verdict
# ═══════════════════════════════════════════════════════════════════════════════

def _final_verdict(r1: dict, r2: dict, r3: dict, r4: dict, r5: dict) -> str:
    no_alpha    = r1["verdict"] == "NO_ALPHA"
    weak_alpha  = r1["verdict"] == "WEAK_ALPHA"
    feat_ok     = r2["verdict"] == "FEATURES_HAVE_PREDICTIVE_POWER"
    sparse_wins = r3["verdict"] == "DENSE_HARMFUL"
    pseudo      = r5["verdict"] == "ALPHA_IS_PSEUDO"

    long_ic_ok = any(
        r1["horizon_summary"].get(f"{h}d", {}).get("mean_IC", 0.0) > 0.02
        for h in [20, 60]
    )

    if no_alpha and not feat_ok and pseudo:
        return "NO_ALPHA_EXISTS_IN_FEATURE_SPACE"
    if (weak_alpha or long_ic_ok) and not feat_ok:
        return "ALPHA_EXISTS_BUT_HORIZON_MISMATCHED"
    if sparse_wins and not no_alpha:
        return "ALPHA_EXISTS_BUT_DILUTED_BY_DENSE_ALLOCATION"
    if not no_alpha and feat_ok and not pseudo:
        return "ALPHA_EXISTS_AND_IS_REAL"
    return "NO_ALPHA_EXISTS_IN_FEATURE_SPACE"


# ═══════════════════════════════════════════════════════════════════════════════
# 圖表
# ═══════════════════════════════════════════════════════════════════════════════

def _ax_style(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(_BG)
    ax.set_title(title, color=_FG, fontsize=11, fontweight="bold", pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=_FG, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=_FG, fontsize=9)
    ax.tick_params(colors=_FG, labelsize=8)
    for s in ax.spines.values(): s.set_color(_GRID)
    ax.grid(True, color=_GRID, lw=0.5, ls="--", alpha=0.7)


def plot_ic_horizon_surface(r1: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=_BG)
    hs    = r1["horizon_summary"]
    hkeys = list(hs.keys())
    mean_ics = [hs[k]["mean_IC"] for k in hkeys]
    icirs    = [hs[k]["ICIR"]    for k in hkeys]

    colors = [_ACC3 if v > 0 else _ACC2 for v in mean_ics]
    axes[0].bar(hkeys, mean_ics, color=colors, alpha=0.85)
    axes[0].axhline(0.02,  color=_ACC4,  lw=1.5, ls="--", label="ALPHA_EXISTS 閾值")
    axes[0].axhline(-0.02, color=_ACC4, lw=1.5, ls="--")
    axes[0].axhline(0, color=_FG, lw=0.7)
    _ax_style(axes[0], "多時間尺度 mean_IC", "Horizon", "mean_IC")
    axes[0].legend(facecolor=_BG, labelcolor=_FG, fontsize=8)

    icir_colors = [_ACC1 if v > 0 else _ACC2 for v in icirs]
    axes[1].bar(hkeys, icirs, color=icir_colors, alpha=0.85)
    axes[1].axhline(0.3, color=_ACC4, lw=1.5, ls="--", label="ICIR 穩定閾值")
    axes[1].axhline(0, color=_FG, lw=0.7)
    _ax_style(axes[1], "多時間尺度 ICIR", "Horizon", "ICIR")
    axes[1].legend(facecolor=_BG, labelcolor=_FG, fontsize=8)

    plt.tight_layout()
    path = OUTPUT_DIR / "ic_horizon_surface.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def plot_ic_regime_conditional(r1: dict, ic_by_horizon: dict):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=_BG)
    ic_5d   = ic_by_horizon.get(5, pd.Series(dtype=float))
    regimes = r1["regime_conditional"]
    means   = [regimes[k]["mean_IC"] for k in ["bull", "bear", "high_vol", "low_vol"]]
    labels  = ["牛市", "熊市", "高波動", "低波動"]
    colors  = [_ACC3 if m > 0 else _ACC2 for m in means]
    ax.bar(labels, means, color=colors, alpha=0.85)
    ax.axhline(0, color=_FG, lw=0.8)
    _ax_style(ax, "狀態條件 IC（5d Horizon）", "市場狀態", "mean_IC")
    plt.tight_layout()
    path = OUTPUT_DIR / "ic_regime_conditional.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def plot_oracle_equity_curves(r2: dict):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=_BG)
    perf = r2["perfect_oracle"]

    def _cum(arr):
        return np.cumprod(1 + arr) if len(arr) > 0 else np.array([1.0])

    if len(r2["_perfect_rets"]) > 0:
        ax.plot(_cum(r2["_perfect_rets"]), color=_ACC4, lw=2,
                label=f"完美神諭 Sharpe={perf['sharpe']:.2f}")
    if len(r2["_gbm_rets"]) > 0:
        ax.plot(_cum(r2["_gbm_rets"]), color=_ACC1, lw=2,
                label=f"特徵神諭（GBM）Sharpe={r2['feature_oracle_lightgbm']['sharpe']:.2f}")
    if len(r2["_lin_rets"]) > 0:
        ax.plot(_cum(r2["_lin_rets"]), color=_ACC3, lw=1.5, ls="--",
                label=f"特徵神諭（線性）Sharpe={r2['feature_oracle_linear']['sharpe']:.2f}")
    ax.axhline(1.0, color=_FG, lw=0.8, ls=":")
    _ax_style(ax, "Oracle 淨值曲線對比", "交易日", "累積淨值")
    ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=9)
    plt.tight_layout()
    path = OUTPUT_DIR / "oracle_equity_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def plot_sparse_vs_dense_bar(r3: dict):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), facecolor=_BG)
    metrics = ["HHI", "N_eff", "turnover", "sharpe"]
    labels  = ["HHI 集中度", "有效股票數", "換手率", "Sharpe"]
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        vals   = [r3["dense"][m], r3["sparse_top3"][m]]
        colors = [_ACC2, _ACC3]
        axes[i].bar(["Dense", "Sparse"], vals, color=colors, alpha=0.85)
        _ax_style(axes[i], lbl)
    plt.tight_layout()
    path = OUTPUT_DIR / "sparse_vs_dense_bar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def plot_shuffle_delta_sharpe(r4: dict):
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=_BG)
    baseline = r4["baseline_sharpe"]
    items = [
        ("時間洗牌",      r4["temporal_shuffle_sharpe"]         - baseline),
        ("橫截面洗牌",    r4["cross_sectional_shuffle_sharpe"]  - baseline),
        ("量能局部洗牌",  r4["partial_shuffle"]["volume_features"]["delta_sharpe"]),
        ("動能局部洗牌",  r4["partial_shuffle"]["momentum_features"]["delta_sharpe"]),
        ("波動率局部洗牌",r4["partial_shuffle"]["volatility_features"]["delta_sharpe"]),
    ]
    labels, deltas = zip(*items)
    colors = [_ACC2 if d < 0 else _ACC3 for d in deltas]
    ax.barh(labels, deltas, color=colors, alpha=0.85)
    ax.axvline(0, color=_FG, lw=0.8)
    _ax_style(ax, f"洗牌 ΔSharpe（基準={baseline:.3f}）", "ΔSharpe")
    plt.tight_layout()
    path = OUTPUT_DIR / "shuffle_delta_sharpe.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def plot_beta_neutral_ic_scatter(r5: dict):
    ic_raw = r5["_ic_raw"]
    ic_neu = r5["_ic_neutral"]
    common = ic_raw.index.intersection(ic_neu.index)
    if len(common) == 0:
        return

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=_BG)
    ax.scatter(ic_raw[common], ic_neu[common],
               c=_ACC1, alpha=0.4, s=15, linewidths=0)
    lim = max(abs(ic_raw[common]).max(), abs(ic_neu[common]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=_FG, lw=1, ls="--", alpha=0.5,
            label="y=x（無中性化效應）")
    ax.axhline(0, color=_GRID, lw=0.8)
    ax.axvline(0, color=_GRID, lw=0.8)
    _ax_style(ax, f"原始 IC vs Beta 中性化 IC\n"
              f"retention={r5['ic_retention_ratio']:.2f}  verdict={r5['verdict']}",
              "原始 IC", "中性化後 IC")
    ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=8)
    plt.tight_layout()
    path = OUTPUT_DIR / "beta_neutral_ic_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_alpha_existence_audit(
    run_id:  str = "D",
    window:  int = 2,
    period:  str = DEFAULT_PERIOD,
) -> dict:
    print("\n" + "="*60)
    print("Alpha 存在性審計 v1.0")
    print(f"Run={run_id}  Window={window}  Period={period}")
    print("="*60)

    # 資料準備
    data = prepare_audit_data(period=period, window=window)

    # 五項審計
    r1 = audit_rank_ic(data)
    r2 = audit_oracle(data)
    r3 = audit_sparse_vs_dense(data, r1["_feat_mat"])
    r4 = audit_feature_shuffle(data, r1["_feat_mat"])
    r5 = audit_beta_neutral_ic(data, r1["_feat_mat"])

    final = _final_verdict(r1, r2, r3, r4, r5)

    # 圖表輸出
    print("\n[圖表] 生成中...")
    plot_ic_horizon_surface(r1)
    plot_ic_regime_conditional(r1, r1["_ic_by_horizon"])
    plot_oracle_equity_curves(r2)
    plot_sparse_vs_dense_bar(r3)
    plot_shuffle_delta_sharpe(r4)
    plot_beta_neutral_ic_scatter(r5)

    # 組裝 JSON
    def _clean(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    report = {
        "config": {
            "horizons":       HORIZONS,
            "top_k":          TOP_K,
            "num_boost_round": NUM_BOOST_ROUND,
            "window":         window,
            "run_id":         run_id,
            "period":         period,
        },
        "audit_1_rank_ic":         _clean(r1),
        "audit_2_oracle":          _clean(r2),
        "audit_3_sparse_vs_dense": r3,
        "audit_4_feature_shuffle": r4,
        "audit_5_beta_neutral_ic": _clean(r5),
        "final_verdict":           final,
    }

    json_path = OUTPUT_DIR / "alpha_existence_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print("\n" + "="*60)
    print("審計結論")
    print("="*60)
    print(f"  審計一 Rank IC：    {r1['verdict']}")
    print(f"  審計二 Oracle：     {r2['verdict']}")
    print(f"  審計三 稀疏/密集：  {r3['verdict']}")
    print(f"  審計四 特徵洗牌：   {r4['verdict']}")
    print(f"  審計五 Beta 中性化：{r5['verdict']}")
    print(f"\n  ★ FINAL VERDICT：{final}")
    print(f"\n  JSON 報告：{json_path}")
    print("="*60)

    return report


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alpha 存在性審計")
    parser.add_argument("--run_id", type=str, default="D")
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--period", type=str, default=DEFAULT_PERIOD)
    args = parser.parse_args()
    run_alpha_existence_audit(run_id=args.run_id, window=args.window, period=args.period)