"""
diagnostics/alpha_geometry_identification.py
Alpha 幾何識別與策略空間重建
=====================================

核心目標：在嚴格防止未來資訊洩漏的條件下，驗證「線性排序 + 稀疏配置」
          能否擊敗現有 RL 策略，並找出 Alpha 的時間尺度結構。

強制風險防禦機制：
  1. Horizon Leakage 防禦：訓練集最後一天 = T_split - h
  2. 換手頻率同步：再平衡週期 = horizon h

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.alpha_geometry_identification
    python -m diagnostics.alpha_geometry_identification --window 2 --period 6y
"""

from __future__ import annotations

import argparse
import json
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
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from configs.trading_config import (
    DEFAULT_PERIOD, BENCHMARK_STOCK,
    TRADEABLE_STOCKS, STOCK_POOL,
)
from src.data.loader import load_all_stocks
from src.data.processor import align_features

# ── 參數 ──────────────────────────────────────────────────────────────────────
HORIZONS    = [1, 3, 5, 10, 20, 60]
TOP_K_LIST  = [1, 3, 5, 10]
TRAIN_RATIO = 0.5

# 換手週期同步表（h → 再平衡間隔天數）
REBALANCE_FREQ = {1: 1, 3: 3, 5: 5, 10: 10, 20: 20, 60: 60}

# 黃金基準 Sharpe（若有現成數值請替換；此處作為 placeholder，由 audit_2 完美神諭推算）
BENCHMARK_SHARPE_PLACEHOLDER = None   # 若為 None，以等權買入全部股票作為基準

# 判決閾值
SHARPE_DECISIVE_EDGE  = 0.3   # sparse Sharpe - benchmark > 此值 → SPARSE_RANKING 勝
SHARPE_MARGINAL_EDGE  = 0.05  # > 此值但 < DECISIVE → MARGINAL

# 圖表風格
_BG   = "#0d1117"; _FG = "#c9d1d9"
_ACC1 = "#58a6ff"; _ACC2 = "#f85149"
_ACC3 = "#3fb950"; _ACC4 = "#d29922"; _GRID = "#21262d"


# ═══════════════════════════════════════════════════════════════════════════════
# 資料準備（與 alpha_existence_audit 相同口徑）
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_data(period: str = DEFAULT_PERIOD, val_days: int = 250) -> dict:
    """從現有流程提取驗證集數據。"""
    print("  [data] 載入 align_features...")
    stocks = load_all_stocks(period)
    feat_dfs, prices_dict, _, feat_names, dates = align_features(stocks)

    total     = len(dates)
    val_start = max(0, total - val_days)
    val_dates = list(dates[val_start:])

    val_feat   = {sid: feat_dfs[sid].iloc[val_start:]   for sid in TRADEABLE_STOCKS}
    val_prices = {sid: prices_dict[sid][val_start:]      for sid in TRADEABLE_STOCKS}

    # 日報酬
    returns_dict = {}
    for sid in TRADEABLE_STOCKS:
        px = pd.Series(val_prices[sid], index=val_dates)
        returns_dict[sid] = px.pct_change().fillna(0.0)

    # 大盤日報酬
    bench_px  = pd.Series(prices_dict[BENCHMARK_STOCK][val_start:], index=val_dates)
    bench_ret = bench_px.pct_change().fillna(0.0)

    stock_mapping = {s["id"]: s["name"] for s in STOCK_POOL if s["id"] in TRADEABLE_STOCKS}

    print(f"  [data] {val_dates[0]} ~ {val_dates[-1]}"
          f"（{len(val_dates)} 日，{len(TRADEABLE_STOCKS)} 支，{len(feat_names)} 特徵）")

    return {
        "feat_dfs":     val_feat,
        "returns_dict": returns_dict,
        "feat_names":   feat_names,
        "dates":        val_dates,
        "stock_ids":    TRADEABLE_STOCKS,
        "bench_ret":    bench_ret,
        "stock_mapping": stock_mapping,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 基礎統計工具
# ═══════════════════════════════════════════════════════════════════════════════

def _sharpe(rets: np.ndarray, ann: int = 252) -> float:
    if len(rets) < 2 or rets.std() < 1e-10:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(ann))


def _annual_return(rets: np.ndarray, ann: int = 252) -> float:
    if len(rets) == 0:
        return 0.0
    return float((1 + rets).prod() ** (ann / max(len(rets), 1)) - 1)


def _max_drawdown(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    cum  = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(cum)
    dd   = (cum - peak) / (peak + 1e-10)
    return float(dd.min())


def _turnover(weights_df: pd.DataFrame) -> float:
    """平均單日換手率（倉位絕對變化之和的均值）。"""
    if len(weights_df) < 2:
        return 0.0
    diffs = weights_df.diff().iloc[1:].abs().sum(axis=1)
    return float(diffs.mean())


def _hhi(weights_arr: np.ndarray) -> float:
    return float(np.mean((weights_arr ** 2).sum(axis=1)))


def _gini(weights_arr: np.ndarray) -> float:
    """平均 Gini 係數（衡量集中度）。"""
    ginis = []
    for row in weights_arr:
        row = np.sort(row)
        n   = len(row)
        if n == 0 or row.sum() < 1e-10:
            ginis.append(0.0)
            continue
        idx = np.arange(1, n + 1)
        g   = (2 * (idx * row).sum() / (n * row.sum())) - (n + 1) / n
        ginis.append(float(g))
    return float(np.mean(ginis))


def _n_effective(weights_arr: np.ndarray) -> float:
    hhi = (weights_arr ** 2).sum(axis=1)
    return float(np.mean(1.0 / (hhi + 1e-10)))


def _top_k_overlap(weights_df: pd.DataFrame, k: int, freq: int) -> float:
    """
    相鄰換手期之間 Top-K 股票重疊率。
    weights_df：每 freq 日一行（換手日）。
    """
    overlaps = []
    prev_top = None
    for i, row in weights_df.iterrows():
        top = set(row.nlargest(k).index.tolist())
        if prev_top is not None and len(top) > 0 and len(prev_top) > 0:
            overlaps.append(len(top & prev_top) / k)
        prev_top = top
    return round(float(np.mean(overlaps)), 4) if overlaps else 0.0


def _future_returns_df(returns_dict: dict, stock_ids: list,
                       dates: list, h: int) -> pd.DataFrame:
    """
    h 日累積未來報酬 DataFrame（index=date, columns=stock_ids）。
    使用非重疊窗口避免標籤重複。
    """
    rows = {}
    for d_idx, d in enumerate(dates):
        end_idx = d_idx + h
        if end_idx >= len(dates):
            continue
        row = {}
        for sid in stock_ids:
            r = returns_dict[sid]
            window = [float(r.iloc[d_idx + j]) if d_idx + j < len(r) else 0.0
                      for j in range(1, h + 1)]
            row[sid] = float(np.prod([1 + x for x in window]) - 1)
        rows[d] = row
    return pd.DataFrame(rows).T.reindex(dates)


# ═══════════════════════════════════════════════════════════════════════════════
# 核心：線性排序模型 + Horizon Leakage 防禦
# ═══════════════════════════════════════════════════════════════════════════════

def _build_xy(feat_dfs: dict, returns_dict: dict, feat_names: list,
              stock_ids: list, dates: list, h: int) -> tuple:
    """
    建立特徵矩陣 X 與標籤 y（h 日未來報酬）。

    Horizon Leakage 防禦：
      標籤 y[t] = 未來第 t+1 到 t+h 日的累積報酬。
      因此特徵 X[t] 必須是 t 日的特徵（已知），
      但訓練集的最後一個有效 t 不能超過 T_split - h，
      否則 y[t] 的計算範圍會延伸到驗證期。
    """
    X_rows, y_rows, d_rows, s_rows = [], [], [], []
    fwd_df = _future_returns_df(returns_dict, stock_ids, dates, h)

    for d_idx, d in enumerate(dates):
        if d not in fwd_df.index or pd.isna(fwd_df.loc[d]).all():
            continue
        for sid in stock_ids:
            df = feat_dfs[sid]
            if d not in df.index:
                continue
            fval = df.loc[d].values.astype(float)
            rval = fwd_df.loc[d, sid] if sid in fwd_df.columns else np.nan
            if np.isnan(rval) or np.any(np.isnan(fval)) or np.any(np.isinf(fval)):
                continue
            X_rows.append(fval)
            y_rows.append(rval)
            d_rows.append(d)
            s_rows.append(sid)

    if not X_rows:
        return np.zeros((0, len(feat_names))), np.zeros(0), np.array([]), np.array([])
    return (np.array(X_rows, dtype=np.float32),
            np.array(y_rows, dtype=np.float32),
            np.array(d_rows), np.array(s_rows))


def train_linear_model(
    feat_dfs: dict, returns_dict: dict, feat_names: list,
    stock_ids: list, dates: list, h: int, train_ratio: float,
) -> tuple[Ridge, StandardScaler, int]:
    """
    訓練線性迴歸模型，嚴格執行 Horizon Leakage 防禦。

    Returns: (model, scaler, T_split_idx)
    T_split_idx：訓練集最後一天的 index（= split - h）
    """
    T      = len(dates)
    split  = int(T * train_ratio)
    # Horizon Leakage 防禦：訓練集最後一天 = T_split - h
    safe_split = max(0, split - h)

    train_dates = dates[:safe_split]

    X_tr, y_tr, _, _ = _build_xy(feat_dfs, returns_dict, feat_names,
                                  stock_ids, train_dates, h)
    if len(X_tr) < 10:
        return None, None, split

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    model  = Ridge(alpha=1.0, max_iter=1000)
    model.fit(X_tr_s, y_tr)

    return model, scaler, split


# ═══════════════════════════════════════════════════════════════════════════════
# 回測引擎：換手頻率同步
# ═══════════════════════════════════════════════════════════════════════════════

def backtest_topk(
    model:        Ridge,
    scaler:       StandardScaler,
    feat_dfs:     dict,
    returns_dict: dict,
    stock_ids:    list,
    dates:        list,
    h:            int,
    k:            int,
    split_idx:    int,
) -> dict:
    """
    在驗證集上執行 Top-K 等權策略回測。

    換手頻率同步：每 h 日才重新平衡一次（REBALANCE_FREQ[h]）。
    此後只在換手日更新倉位，中間持倉不變。
    """
    freq = REBALANCE_FREQ[h]
    val_dates = dates[split_idx:]

    # 每日倉位（初始為等權）
    n_stocks  = len(stock_ids)
    daily_wts = np.zeros((len(val_dates), n_stocks))
    curr_wts  = np.zeros(n_stocks)
    rebal_wts_by_date = {}   # 換手日 → 倉位（供延續性計算）

    for t_idx, d in enumerate(val_dates):
        # 換手日：重新預測排序
        if t_idx % freq == 0:
            scores = {}
            for s_idx, sid in enumerate(stock_ids):
                df = feat_dfs[sid]
                if d not in df.index:
                    scores[sid] = 0.0
                    continue
                fval = df.loc[d].values.astype(float)
                if np.any(np.isnan(fval)) or np.any(np.isinf(fval)):
                    scores[sid] = 0.0
                    continue
                fval_s = scaler.transform(fval.reshape(1, -1))
                scores[sid] = float(model.predict(fval_s)[0])

            # 選 top-k
            sorted_sids = sorted(scores, key=lambda x: scores[x], reverse=True)
            top_k_sids  = sorted_sids[:k]
            curr_wts    = np.array([
                1.0 / k if sid in top_k_sids else 0.0
                for sid in stock_ids
            ], dtype=np.float32)
            rebal_wts_by_date[d] = dict(zip(stock_ids, curr_wts))

        daily_wts[t_idx] = curr_wts

    # 計算每日組合報酬
    port_rets = np.zeros(len(val_dates))
    for t_idx, d in enumerate(val_dates):
        day_ret = sum(
            float(returns_dict[sid].get(d, 0.0)) * float(daily_wts[t_idx, s_idx])
            for s_idx, sid in enumerate(stock_ids)
        )
        port_rets[t_idx] = day_ret

    wts_df = pd.DataFrame(daily_wts, index=val_dates, columns=stock_ids)

    # 延續性：只在換手日計算
    rebal_df   = pd.DataFrame(rebal_wts_by_date).T.reindex(columns=stock_ids).fillna(0)
    continuity = _top_k_overlap(rebal_df, k, freq)

    wts_arr = daily_wts[daily_wts.sum(axis=1) > 0]

    return {
        "annual_return": round(_annual_return(port_rets), 4),
        "sharpe":        round(_sharpe(port_rets), 4),
        "max_drawdown":  round(_max_drawdown(port_rets), 4),
        "turnover":      round(_turnover(wts_df), 6),
        "hhi":           round(_hhi(wts_arr), 4) if len(wts_arr) > 0 else 0.0,
        "gini":          round(_gini(wts_arr), 4) if len(wts_arr) > 0 else 0.0,
        "n_effective":   round(_n_effective(wts_arr), 4) if len(wts_arr) > 0 else 0.0,
        "top_k_continuity": continuity,
        "_port_rets":    port_rets,
        "_weights_df":   wts_df,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 基準策略：等權買入全部股票
# ═══════════════════════════════════════════════════════════════════════════════

def benchmark_equal_weight(returns_dict: dict, stock_ids: list, dates: list,
                            split_idx: int) -> dict:
    val_dates = dates[split_idx:]
    n = len(stock_ids)
    port_rets = np.array([
        sum(float(returns_dict[sid].get(d, 0.0)) / n for sid in stock_ids)
        for d in val_dates
    ])
    return {
        "annual_return": round(_annual_return(port_rets), 4),
        "sharpe":        round(_sharpe(port_rets), 4),
        "max_drawdown":  round(_max_drawdown(port_rets), 4),
        "_port_rets":    port_rets,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 穩定性診斷
# ═══════════════════════════════════════════════════════════════════════════════

def rolling_ic_stability(
    feat_dfs:     dict,
    returns_dict: dict,
    feat_names:   list,
    stock_ids:    list,
    dates:        list,
    h:            int = 5,
    window:       int = 60,
    best_feat:    str = None,
) -> pd.DataFrame:
    """252 日滾動 IC 均值與標準差。"""
    # 選代表特徵（預設用 ret_5 或 feat_names[0]）
    fname = best_feat or ("ret_5" if "ret_5" in feat_names else feat_names[0])

    feat_mat = {}
    for sid in stock_ids:
        df = feat_dfs[sid]
        if fname in df.columns:
            feat_mat[sid] = df[fname]
    feat_df = pd.DataFrame(feat_mat).reindex(dates)

    fwd_df = _future_returns_df(returns_dict, stock_ids, dates, h)

    # 每日橫截面 IC
    ic_list = []
    for d in dates:
        f = feat_df.loc[d].dropna()
        r = fwd_df.loc[d].dropna() if d in fwd_df.index else pd.Series(dtype=float)
        common = f.index.intersection(r.index)
        if len(common) < 3:
            ic_list.append((d, np.nan))
            continue
        rho, _ = spearmanr(f[common].values, r[common].values)
        ic_list.append((d, rho))

    ic_series = pd.Series(
        [v for _, v in ic_list],
        index=[d for d, _ in ic_list]
    ).dropna()

    roll_mean = ic_series.rolling(window).mean()
    roll_std  = ic_series.rolling(window).std()

    return pd.DataFrame({"ic_mean": roll_mean, "ic_std": roll_std})


def ic_decay_curve(
    feat_dfs:     dict,
    returns_dict: dict,
    feat_names:   list,
    stock_ids:    list,
    dates:        list,
    best_feat:    str = None,
) -> dict:
    """IC 隨 horizon 的衰減曲線。"""
    fname = best_feat or ("ret_5" if "ret_5" in feat_names else feat_names[0])

    feat_mat = {}
    for sid in stock_ids:
        df = feat_dfs[sid]
        if fname in df.columns:
            feat_mat[sid] = df[fname]
    feat_df = pd.DataFrame(feat_mat).reindex(dates)

    decay = {}
    for h in HORIZONS:
        fwd_df = _future_returns_df(returns_dict, stock_ids, dates, h)
        ic_vals = []
        for d in dates:
            f = feat_df.loc[d].dropna()
            r = fwd_df.loc[d].dropna() if d in fwd_df.index else pd.Series(dtype=float)
            common = f.index.intersection(r.index)
            if len(common) < 3:
                continue
            rho, _ = spearmanr(f[common].values, r[common].values)
            if not np.isnan(rho):
                ic_vals.append(rho)
        decay[h] = {
            "mean_IC": round(float(np.mean(ic_vals)), 6) if ic_vals else 0.0,
            "ICIR":    round(float(np.mean(ic_vals) / (np.std(ic_vals) + 1e-8)), 4)
                       if ic_vals else 0.0,
        }
    return decay


def rank_correlation_matrix(
    feat_dfs:     dict,
    returns_dict: dict,
    stock_ids:    list,
    dates:        list,
) -> pd.DataFrame:
    """
    不同 horizon 預測排名之間的 Spearman 相關矩陣。
    揭示 Alpha 結構是否跨週期一致。
    """
    fwd_dfs = {h: _future_returns_df(returns_dict, stock_ids, dates, h)
               for h in HORIZONS}

    # 對每個 horizon，彙總所有日期的橫截面排名
    rank_means = {}
    for h, fdf in fwd_dfs.items():
        ranks = []
        for d in dates:
            if d not in fdf.index:
                continue
            row = fdf.loc[d].dropna()
            if len(row) < 3:
                continue
            ranks.append(row.rank(pct=True))
        if ranks:
            rank_means[h] = pd.concat(ranks, axis=1).mean(axis=1)

    if len(rank_means) < 2:
        return pd.DataFrame()

    df = pd.DataFrame(rank_means)
    corr_mat = df.corr(method="spearman").round(4)
    corr_mat.index   = [f"{h}d" for h in corr_mat.index]
    corr_mat.columns = [f"{h}d" for h in corr_mat.columns]
    return corr_mat


# ═══════════════════════════════════════════════════════════════════════════════
# 最終判決
# ═══════════════════════════════════════════════════════════════════════════════

def _final_verdict(best_sparse_sharpe: float, benchmark_sharpe: float) -> str:
    edge = best_sparse_sharpe - benchmark_sharpe
    if edge > SHARPE_DECISIVE_EDGE:
        return "ALPHA_IS_SPARSE_RANKING"
    if edge > SHARPE_MARGINAL_EDGE:
        return "ALPHA_IS_SPARSE_RANKING_BUT_MARGINAL"
    return "ALPHA_REQUIRES_COMPLEX_GEOMETRY"


# ═══════════════════════════════════════════════════════════════════════════════
# 圖表
# ═══════════════════════════════════════════════════════════════════════════════

def _ax(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(_BG)
    ax.set_title(title, color=_FG, fontsize=10, fontweight="bold", pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=_FG, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=_FG, fontsize=8)
    ax.tick_params(colors=_FG, labelsize=7)
    for s in ax.spines.values(): s.set_color(_GRID)
    ax.grid(True, color=_GRID, lw=0.4, ls="--", alpha=0.6)


def plot_rolling_ic(rolling_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4), facecolor=_BG)
    ax.plot(range(len(rolling_df)), rolling_df["ic_mean"].values,
            color=_ACC1, lw=1.5, label="滾動 IC 均值（60日）")
    ax.fill_between(
        range(len(rolling_df)),
        (rolling_df["ic_mean"] - rolling_df["ic_std"]).values,
        (rolling_df["ic_mean"] + rolling_df["ic_std"]).values,
        color=_ACC1, alpha=0.15, label="±1σ"
    )
    ax.axhline(0, color=_FG, lw=0.7)
    ax.axhline(0.02,  color=_ACC4, lw=1, ls="--", alpha=0.7, label="Alpha 存在閾值")
    ax.axhline(-0.02, color=_ACC4, lw=1, ls="--", alpha=0.7)
    _ax(ax, "滾動 IC 穩定性（60日窗口）", "時間", "IC 均值")
    ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=8)
    plt.tight_layout()
    p = OUTPUT_DIR / "rolling_ic_stability.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_ic_decay(decay: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=_BG)
    hs = list(decay.keys())
    mean_ics = [decay[h]["mean_IC"] for h in hs]
    icirs    = [decay[h]["ICIR"]    for h in hs]

    axes[0].plot([f"{h}d" for h in hs], mean_ics,
                 color=_ACC3, lw=2, marker="o", markersize=6)
    axes[0].axhline(0, color=_FG, lw=0.7)
    axes[0].fill_between(range(len(hs)), mean_ics, 0,
                         where=[v > 0 for v in mean_ics],
                         color=_ACC3, alpha=0.2)
    _ax(axes[0], "IC 衰減曲線（mean_IC vs Horizon）", "Horizon", "mean_IC")

    axes[1].plot([f"{h}d" for h in hs], icirs,
                 color=_ACC1, lw=2, marker="s", markersize=6)
    axes[1].axhline(0, color=_FG, lw=0.7)
    axes[1].axhline(0.3, color=_ACC4, lw=1.2, ls="--", label="穩定閾值 0.3")
    _ax(axes[1], "ICIR 衰減曲線", "Horizon", "ICIR")
    axes[1].legend(facecolor=_BG, labelcolor=_FG, fontsize=8)

    plt.tight_layout()
    p = OUTPUT_DIR / "ic_decay_curve.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_rank_corr_matrix(corr_mat: pd.DataFrame):
    if corr_mat.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=_BG)
    im = ax.imshow(corr_mat.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr_mat.columns)))
    ax.set_yticks(range(len(corr_mat.index)))
    ax.set_xticklabels(corr_mat.columns, color=_FG, fontsize=9)
    ax.set_yticklabels(corr_mat.index,   color=_FG, fontsize=9)
    for i in range(len(corr_mat)):
        for j in range(len(corr_mat.columns)):
            val = corr_mat.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if abs(val) > 0.5 else _FG, fontsize=8)
    plt.colorbar(im, ax=ax).ax.yaxis.label.set_color(_FG)
    ax.set_title("排序穩定性矩陣（不同 Horizon 預測排名的 Spearman 相關）",
                 color=_FG, fontsize=10, pad=10)
    ax.set_facecolor(_BG)
    plt.tight_layout()
    p = OUTPUT_DIR / "rank_correlation_matrix.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_sharpe_heatmap(results_grid: dict):
    """Sharpe 熱圖：X=horizon，Y=top_k。"""
    h_labels  = [f"{h}d" for h in HORIZONS]
    k_labels  = [f"Top{k}" for k in TOP_K_LIST]
    mat       = np.zeros((len(TOP_K_LIST), len(HORIZONS)))

    for i, k in enumerate(TOP_K_LIST):
        for j, h in enumerate(HORIZONS):
            key = f"h{h}_k{k}"
            mat[i, j] = results_grid.get(key, {}).get("sharpe", 0.0)

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=_BG)
    vmax = max(abs(mat.max()), abs(mat.min()), 0.1)
    im   = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(HORIZONS)))
    ax.set_yticks(range(len(TOP_K_LIST)))
    ax.set_xticklabels(h_labels, color=_FG, fontsize=9)
    ax.set_yticklabels(k_labels, color=_FG, fontsize=9)
    for i in range(len(TOP_K_LIST)):
        for j in range(len(HORIZONS)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    color="white" if abs(mat[i,j]) > vmax * 0.6 else _FG, fontsize=8)
    plt.colorbar(im, ax=ax, label="Sharpe").ax.yaxis.label.set_color(_FG)
    ax.set_title("Top-K × Horizon Sharpe 熱圖", color=_FG, fontsize=11, pad=10)
    ax.set_facecolor(_BG)
    plt.tight_layout()
    p = OUTPUT_DIR / "sharpe_heatmap.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_equity_curves(results_grid: dict, bench_rets: np.ndarray):
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=_BG)

    # 基準
    cum_bench = np.cumprod(1 + bench_rets)
    ax.plot(cum_bench, color=_FG, lw=1.5, ls="--", alpha=0.7, label="等權基準")

    # 找 Sharpe 最高的 3 個組合
    items = sorted(results_grid.items(), key=lambda x: x[1].get("sharpe", -99),
                   reverse=True)[:3]
    colors = [_ACC1, _ACC3, _ACC4]
    for color, (key, res) in zip(colors, items):
        pr = res.get("_port_rets")
        if pr is None or len(pr) == 0:
            continue
        label = f"{key.replace('h','H=').replace('_k','  K=')}  Sharpe={res['sharpe']:.2f}"
        ax.plot(np.cumprod(1 + pr), color=color, lw=2, label=label)

    ax.axhline(1.0, color=_FG, lw=0.5, ls=":")
    _ax(ax, "Top-3 組合淨值曲線 vs 等權基準", "交易日（驗證集）", "累積淨值")
    ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=8)
    plt.tight_layout()
    p = OUTPUT_DIR / "equity_curves_comparison.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_concentration_metrics(results_grid: dict):
    """HHI、Gini、N_eff、換手率 vs Top-K（取 h=5 截面）。"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), facecolor=_BG)
    axes = axes.flatten()
    metrics = ["hhi", "gini", "n_effective", "turnover"]
    titles  = ["HHI 集中度", "Gini 係數", "有效持股數", "換手率"]

    for ax_i, (m, title) in enumerate(zip(metrics, titles)):
        ax = axes[ax_i]
        for h in [1, 5, 20]:
            vals = []
            for k in TOP_K_LIST:
                key = f"h{h}_k{k}"
                vals.append(results_grid.get(key, {}).get(m, 0.0))
            color = {1: _ACC1, 5: _ACC3, 20: _ACC4}.get(h, _FG)
            ax.plot([f"Top{k}" for k in TOP_K_LIST], vals,
                    color=color, lw=1.5, marker="o", markersize=5,
                    label=f"h={h}d")
        _ax(ax, title, "Top-K", m)
        ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=7)

    plt.tight_layout()
    p = OUTPUT_DIR / "concentration_metrics.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_alpha_geometry_identification(
    run_id: str = "D",
    window: int = 2,
    period: str = DEFAULT_PERIOD,
) -> dict:
    print("\n" + "="*60)
    print("Alpha 幾何識別與策略空間重建 v1.0")
    print(f"Run={run_id}  Window={window}  Period={period}")
    print(f"Horizons={HORIZONS}  Top-K={TOP_K_LIST}  TrainRatio={TRAIN_RATIO}")
    print("="*60)

    data      = prepare_data(period)
    feat_dfs  = data["feat_dfs"]
    returns   = data["returns_dict"]
    feat_names = data["feat_names"]
    stock_ids = data["stock_ids"]
    dates     = data["dates"]
    bench_ret = data["bench_ret"]

    # ── 基準回測 ──────────────────────────────────────────────────────────────
    split_idx = int(len(dates) * TRAIN_RATIO)
    bench = benchmark_equal_weight(returns, stock_ids, dates, split_idx)
    print(f"\n基準（等權）：Sharpe={bench['sharpe']:.3f}"
          f"  AR={bench['annual_return']:.2%}"
          f"  MDD={bench['max_drawdown']:.2%}")

    # ── 全矩陣回測（每個 h × k 組合）────────────────────────────────────────
    results_grid = {}
    best_sharpe  = -999.0
    best_key     = None

    print("\n[回測矩陣]  （需一些時間）")
    for h in HORIZONS:
        model, scaler, real_split = train_linear_model(
            feat_dfs, returns, feat_names, stock_ids, dates, h, TRAIN_RATIO
        )
        if model is None:
            print(f"  h={h:>2}d：訓練樣本不足，跳過")
            continue

        for k in TOP_K_LIST:
            key = f"h{h}_k{k}"
            res = backtest_topk(
                model, scaler, feat_dfs, returns, stock_ids, dates, h, k, real_split
            )
            results_grid[key] = res
            if res["sharpe"] > best_sharpe:
                best_sharpe = res["sharpe"]
                best_key    = key

            print(f"  h={h:>2}d  k={k:>2}"
                  f"  Sharpe={res['sharpe']:+.3f}"
                  f"  AR={res['annual_return']:+.2%}"
                  f"  MDD={res['max_drawdown']:.2%}"
                  f"  turnover={res['turnover']:.4f}"
                  f"  continuity={res['top_k_continuity']:.2f}")

    # ── 穩定性診斷 ────────────────────────────────────────────────────────────
    print("\n[穩定性診斷]")
    rolling_df = rolling_ic_stability(feat_dfs, returns, feat_names,
                                      stock_ids, dates, h=5, window=60)
    decay      = ic_decay_curve(feat_dfs, returns, feat_names, stock_ids, dates)
    corr_mat   = rank_correlation_matrix(feat_dfs, returns, stock_ids, dates)

    # ── 判決 ──────────────────────────────────────────────────────────────────
    verdict = _final_verdict(best_sharpe, bench["sharpe"])
    print(f"\n最佳組合：{best_key}  Sharpe={best_sharpe:.3f}")
    print(f"等權基準：Sharpe={bench['sharpe']:.3f}")
    print(f"★ FINAL VERDICT：{verdict}")

    # ── 圖表 ──────────────────────────────────────────────────────────────────
    print("\n[圖表]")
    plot_rolling_ic(rolling_df)
    plot_ic_decay(decay)
    plot_rank_corr_matrix(corr_mat)
    plot_sharpe_heatmap(results_grid)
    bench_val_rets = bench_ret.reindex(dates[split_idx:]).fillna(0).values
    plot_equity_curves(results_grid, bench_val_rets)
    plot_concentration_metrics(results_grid)

    # ── 組裝 JSON ─────────────────────────────────────────────────────────────
    def _clean(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    clean_grid = {k: _clean(v) for k, v in results_grid.items()}

    report = {
        "config": {
            "horizons":    HORIZONS,
            "top_k_list":  TOP_K_LIST,
            "train_ratio": TRAIN_RATIO,
            "window":      window,
            "run_id":      run_id,
            "leakage_defense": "train_end = T_split - h",
            "rebalance_rule":  "freq = horizon_h",
        },
        "benchmark_equal_weight": _clean(bench),
        "results_grid":           clean_grid,
        "best_combination": {
            "key":           best_key,
            "sharpe":        round(best_sharpe, 4),
            "edge_vs_bench": round(best_sharpe - bench["sharpe"], 4),
        },
        "stability_diagnostics": {
            "ic_decay":       decay,
            "rank_corr_matrix": corr_mat.to_dict() if not corr_mat.empty else {},
            "rolling_ic_mean_global": round(
                float(rolling_df["ic_mean"].mean()), 6
            ) if len(rolling_df) > 0 else 0.0,
        },
        "final_verdict": verdict,
    }

    json_path = OUTPUT_DIR / "alpha_geometry_identification.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n  JSON 報告：{json_path}")
    print("="*60)
    return report


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alpha 幾何識別")
    parser.add_argument("--run_id", type=str, default="D")
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--period", type=str, default=DEFAULT_PERIOD)
    args = parser.parse_args()
    run_alpha_geometry_identification(
        run_id=args.run_id, window=args.window, period=args.period
    )