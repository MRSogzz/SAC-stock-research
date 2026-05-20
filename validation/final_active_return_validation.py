"""
diagnostics/final_active_return_validation.py
超額收益統計驗證
=====================================

目標：以嚴格的滾動窗口回測，驗證 Ridge 線性排序策略
      相對於等權基準能否產生統計上穩定的超額收益。

強制防禦：
  - 訓練集最後一天 = val_start - horizon（禁止未來資訊洩漏）
  - 再平衡頻率 = horizon = 60 日
  - 各窗口互不重疊（step = val_window = 125 日）

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.final_active_return_validation
    python -m diagnostics.final_active_return_validation --period 6y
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

# ── 策略參數 ──────────────────────────────────────────────────────────────────
HORIZON       = 60
TOP_K         = 5
TRAIN_WINDOW  = 500
VAL_WINDOW    = 125
STEP_SIZE     = 125
REBAL_FREQ    = 60   # = HORIZON（同步）

# 判決閾值
IR_THRESHOLD          = 0.3
POSITIVE_WIN_RATIO    = 0.6
REGIME_NONNEG         = 0.0   # 各市場狀態 excess_sharpe >= 此值

# 圖表風格
_BG = "#0d1117"; _FG = "#c9d1d9"
_A1 = "#58a6ff"; _A2 = "#f85149"; _A3 = "#3fb950"; _A4 = "#d29922"
_GR = "#21262d"


# ═══════════════════════════════════════════════════════════════════════════════
# 資料載入
# ═══════════════════════════════════════════════════════════════════════════════

def load_full_data(period: str = DEFAULT_PERIOD) -> dict:
    """
    載入完整歷史數據（非僅驗證集），確保滾動窗口有足夠長度。
    剔除 BENCHMARK_STOCK（0050 為 ETF），僅保留 TRADEABLE_STOCKS（9 檔）。
    """
    print("  [data] 載入完整歷史數據...")
    stocks = load_all_stocks(period)
    feat_dfs, prices_dict, _, feat_names, dates = align_features(stocks)
    dates = list(dates)

    # 確認 TRADEABLE_STOCKS 不含 BENCHMARK_STOCK
    stock_ids = [sid for sid in TRADEABLE_STOCKS if sid != BENCHMARK_STOCK]

    # 日報酬
    returns_dict = {}
    for sid in stock_ids:
        px = pd.Series(prices_dict[sid], index=dates)
        returns_dict[sid] = px.pct_change().fillna(0.0)

    # 大盤日報酬（用於 regime 判定，不含入策略）
    bench_px  = pd.Series(prices_dict[BENCHMARK_STOCK], index=dates)
    bench_ret = bench_px.pct_change().fillna(0.0)

    stock_mapping = {s["id"]: s["name"] for s in STOCK_POOL if s["id"] in stock_ids}

    print(f"  [data] {dates[0]} ~ {dates[-1]}"
          f"（共 {len(dates)} 日，{len(stock_ids)} 支股票，{len(feat_names)} 特徵）")
    print(f"  [data] 股票池：{[stock_mapping.get(s, s) for s in stock_ids]}")

    return {
        "feat_dfs":     {sid: feat_dfs[sid] for sid in stock_ids},
        "returns_dict": returns_dict,
        "feat_names":   feat_names,
        "dates":        dates,
        "stock_ids":    stock_ids,
        "bench_ret":    bench_ret,
        "stock_mapping": stock_mapping,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 工具函式
# ═══════════════════════════════════════════════════════════════════════════════

def _sharpe(rets: np.ndarray, ann: int = 252) -> float:
    if len(rets) < 2 or rets.std() < 1e-12:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(ann))


def _cum_return(rets: np.ndarray) -> float:
    return float((1 + rets).prod() - 1) if len(rets) > 0 else 0.0


def _tracking_error(excess: np.ndarray, ann: int = 252) -> float:
    return float(excess.std() * np.sqrt(ann)) if len(excess) > 1 else 0.0


def _information_ratio(excess: np.ndarray, ann: int = 252) -> float:
    te = _tracking_error(excess, ann)
    if te < 1e-12:
        return 0.0
    return float(excess.mean() * ann / te)


def _future_h_return(returns_dict: dict, stock_ids: list,
                     dates: list, start_idx: int, h: int) -> dict:
    """
    計算從 start_idx 日開始、未來 h 日的累積報酬。
    回傳 {stock_id: float}。
    """
    end_idx = start_idx + h
    result  = {}
    for sid in stock_ids:
        r = returns_dict[sid]
        window = [float(r.iloc[i]) if i < len(r) else 0.0
                  for i in range(start_idx + 1, min(end_idx + 1, len(r)))]
        result[sid] = float(np.prod([1 + x for x in window]) - 1) if window else 0.0
    return result


def _regime_masks(bench_ret: pd.Series, dates: list) -> dict[str, pd.Series]:
    """
    依照規格定義生成市場狀態掩碼：
    牛/熊：過去 60 日大盤報酬 > 0
    高波動/低波動：大盤 vol_20 的 60 日百分位 > 0.7 / < 0.3
    """
    b = bench_ret.reindex(dates).fillna(0.0)
    cum60    = b.rolling(60).sum()
    vol20    = b.rolling(20).std()
    vol_pct  = vol20.rolling(60).rank(pct=True)
    return {
        "bull":     (cum60 > 0),
        "bear":     (cum60 <= 0),
        "high_vol": (vol_pct > 0.7),
        "low_vol":  (vol_pct < 0.3),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 單一窗口回測
# ═══════════════════════════════════════════════════════════════════════════════

def _run_single_window(
    feat_dfs:     dict,
    returns_dict: dict,
    feat_names:   list,
    stock_ids:    list,
    dates:        list,
    train_start:  int,
    train_end:    int,   # 已含 Leakage 防禦的安全截止點（= val_start - HORIZON）
    val_start:    int,
    val_end:      int,
) -> dict:
    """
    在單一窗口內：
    1. 訓練 Ridge 模型
    2. 驗證集上每 REBAL_FREQ 日換倉一次（選 TOP_K 等權）
    3. 同時計算等權基準
    回傳本窗口的所有指標。
    """
    train_dates = dates[train_start:train_end]
    val_dates   = dates[val_start:val_end]

    if len(train_dates) < 30 or len(val_dates) < 5:
        return None

    # ── 建立訓練集 X/y ────────────────────────────────────────────────────────
    X_rows, y_rows = [], []
    for d_idx, d in enumerate(train_dates):
        fwd_end = train_start + d_idx + HORIZON
        if fwd_end >= val_start:   # 嚴格 Leakage 防禦：標籤不得延伸至驗證期
            break
        fwd = _future_h_return(returns_dict, stock_ids, dates,
                               train_start + d_idx, HORIZON)
        for sid in stock_ids:
            df = feat_dfs[sid]
            if d not in df.index:
                continue
            fval = df.loc[d].values.astype(float)
            if np.any(np.isnan(fval)) or np.any(np.isinf(fval)):
                continue
            X_rows.append(fval)
            y_rows.append(fwd[sid])

    if len(X_rows) < 20:
        return None

    scaler = StandardScaler()
    X_s    = scaler.fit_transform(np.array(X_rows, dtype=np.float32))
    model  = Ridge(alpha=1.0)
    model.fit(X_s, np.array(y_rows, dtype=np.float32))

    # ── 驗證集回測 ────────────────────────────────────────────────────────────
    strat_rets  = np.zeros(len(val_dates))
    bench_rets  = np.zeros(len(val_dates))
    curr_wts    = np.ones(len(stock_ids)) / len(stock_ids)   # 初始等權
    n_rebal     = 0
    turnover_sum = 0.0
    prev_wts    = curr_wts.copy()

    for t_idx, d in enumerate(val_dates):
        # 換倉日（每 REBAL_FREQ 日一次）
        if t_idx % REBAL_FREQ == 0:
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
                scores[sid] = float(model.predict(
                    scaler.transform(fval.reshape(1, -1))
                )[0])

            top_k = sorted(scores, key=lambda x: scores[x], reverse=True)[:TOP_K]
            new_wts = np.array([
                1.0 / TOP_K if sid in top_k else 0.0
                for sid in stock_ids
            ], dtype=np.float32)
            turnover_sum += float(np.abs(new_wts - prev_wts).sum())
            prev_wts  = new_wts.copy()
            curr_wts  = new_wts
            n_rebal  += 1

        # 日報酬
        day_rets = np.array([
            float(returns_dict[sid].get(d, 0.0)) for sid in stock_ids
        ])
        strat_rets[t_idx] = float(curr_wts @ day_rets)
        bench_rets[t_idx] = float(day_rets.mean())   # 等權基準

    excess = strat_rets - bench_rets
    avg_turnover = turnover_sum / max(n_rebal, 1)

    return {
        "train_start":      dates[train_start],
        "train_end":        dates[train_end - 1],
        "val_start":        val_dates[0],
        "val_end":          val_dates[-1],
        "strategy_sharpe":  round(_sharpe(strat_rets), 4),
        "benchmark_sharpe": round(_sharpe(bench_rets), 4),
        "excess_sharpe":    round(_sharpe(excess), 4),
        "strategy_return":  round(_cum_return(strat_rets), 4),
        "benchmark_return": round(_cum_return(bench_rets), 4),
        "excess_return":    round(_cum_return(excess), 4),
        "tracking_error":   round(_tracking_error(excess), 4),
        "num_rebalances":   n_rebal,
        "turnover":         round(avg_turnover, 4),
        # 供後續計算，不輸出 JSON
        "_strat_rets":  strat_rets,
        "_bench_rets":  bench_rets,
        "_excess_rets": excess,
        "_val_dates":   val_dates,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 滾動窗口主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_rolling_backtest(data: dict) -> list[dict]:
    dates     = data["dates"]
    T         = len(dates)
    feat_dfs  = data["feat_dfs"]
    returns   = data["returns_dict"]
    feat_names = data["feat_names"]
    stock_ids = data["stock_ids"]

    # 計算窗口數量
    first_val_start = TRAIN_WINDOW
    n_windows = max(0, (T - TRAIN_WINDOW - VAL_WINDOW) // STEP_SIZE + 1)
    print(f"\n  滾動窗口：共 {n_windows} 個"
          f"（訓練={TRAIN_WINDOW}日，驗證={VAL_WINDOW}日，步長={STEP_SIZE}日）")

    results = []
    for w in range(n_windows):
        val_start  = first_val_start + w * STEP_SIZE
        val_end    = min(val_start + VAL_WINDOW, T)
        train_start = val_start - TRAIN_WINDOW

        # Leakage 防禦：訓練集最後一天 = val_start - HORIZON
        train_end_safe = val_start - HORIZON
        if train_end_safe <= train_start + 20:
            print(f"  窗口 {w+1}：訓練集過短（train_end_safe={train_end_safe}），跳過")
            continue
        if val_end <= val_start:
            break

        res = _run_single_window(
            feat_dfs, returns, feat_names, stock_ids, dates,
            train_start, train_end_safe, val_start, val_end,
        )

        if res is None:
            print(f"  窗口 {w+1}：樣本不足，跳過")
            continue

        results.append(res)
        print(f"  窗口 {w+1:>2}  {res['val_start']} ~ {res['val_end']}"
              f"  strat_Sh={res['strategy_sharpe']:+.3f}"
              f"  bench_Sh={res['benchmark_sharpe']:+.3f}"
              f"  excess_Sh={res['excess_sharpe']:+.3f}"
              f"  rebal={res['num_rebalances']}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 彙總統計
# ═══════════════════════════════════════════════════════════════════════════════

def aggregate_results(windows: list[dict]) -> dict:
    if not windows:
        return {
            "strategy_sharpe": 0.0, "benchmark_sharpe": 0.0,
            "excess_sharpe": 0.0, "information_ratio": 0.0,
            "mean_excess_return": 0.0, "std_excess_return": 0.0,
            "num_windows": 0, "positive_excess_windows": 0,
        }

    # 串接所有窗口的日報酬
    all_strat  = np.concatenate([w["_strat_rets"]  for w in windows])
    all_bench  = np.concatenate([w["_bench_rets"]  for w in windows])
    all_excess = np.concatenate([w["_excess_rets"] for w in windows])

    pos_win = sum(1 for w in windows if w["excess_return"] > 0)

    return {
        "strategy_sharpe":       round(_sharpe(all_strat), 4),
        "benchmark_sharpe":      round(_sharpe(all_bench), 4),
        "excess_sharpe":         round(_sharpe(all_excess), 4),
        "information_ratio":     round(_information_ratio(all_excess), 4),
        "mean_excess_return":    round(float(all_excess.mean() * 252), 6),
        "std_excess_return":     round(float(all_excess.std() * np.sqrt(252)), 6),
        "num_windows":           len(windows),
        "positive_excess_windows": pos_win,
    }


def regime_analysis(windows: list[dict], bench_ret: pd.Series) -> dict:
    """
    將各窗口的日超額收益按市場狀態分組，計算超額 Sharpe 與日數。
    """
    if not windows:
        return {r: {"excess_sharpe": 0.0, "num_days": 0}
                for r in ["bull", "bear", "high_vol", "low_vol"]}

    # 合併所有窗口的 (日期, 超額收益) 序列
    date_excess = {}
    for w in windows:
        for d, e in zip(w["_val_dates"], w["_excess_rets"]):
            date_excess[d] = e

    all_dates  = sorted(date_excess.keys())
    excess_ser = pd.Series([date_excess[d] for d in all_dates], index=all_dates)
    masks      = _regime_masks(bench_ret, all_dates)

    result = {}
    for regime_name, mask in masks.items():
        mask_aligned = mask.reindex(all_dates).fillna(False)
        sub = excess_ser[mask_aligned]
        result[regime_name] = {
            "excess_sharpe": round(_sharpe(sub.values), 4) if len(sub) > 1 else 0.0,
            "num_days":      int(mask_aligned.sum()),
        }
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 判決
# ═══════════════════════════════════════════════════════════════════════════════

def final_verdict(agg: dict, regime: dict) -> str:
    ir_ok      = agg["information_ratio"] > IR_THRESHOLD
    win_ratio  = (agg["positive_excess_windows"] / max(agg["num_windows"], 1))
    win_ok     = win_ratio >= POSITIVE_WIN_RATIO
    regime_ok  = all(v["excess_sharpe"] >= REGIME_NONNEG for v in regime.values())

    if ir_ok and win_ok and regime_ok:
        return "ACTIVE_ALPHA_CONFIRMED"
    return "ACTIVE_ALPHA_NOT_CONFIRMED"


# ═══════════════════════════════════════════════════════════════════════════════
# 圖表
# ═══════════════════════════════════════════════════════════════════════════════

def _ax(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(_BG)
    ax.set_title(title, color=_FG, fontsize=10, fontweight="bold", pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=_FG, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=_FG, fontsize=8)
    ax.tick_params(colors=_FG, labelsize=7)
    for s in ax.spines.values(): s.set_color(_GR)
    ax.grid(True, color=_GR, lw=0.4, ls="--", alpha=0.6)


def plot_excess_cumulative(windows: list[dict]):
    """各窗口策略 vs 基準累計超額收益曲線。"""
    fig, axes = plt.subplots(
        max(1, (len(windows) + 2) // 3), 3,
        figsize=(15, max(4, ((len(windows) + 2) // 3) * 3.5)),
        facecolor=_BG
    )
    axes = np.array(axes).flatten()

    for i, w in enumerate(windows):
        ax = axes[i]
        strat_cum  = np.cumprod(1 + w["_strat_rets"])
        bench_cum  = np.cumprod(1 + w["_bench_rets"])
        excess_cum = strat_cum / bench_cum   # 超額累計淨值

        ax.plot(strat_cum,  color=_A1, lw=1.5, label=f"策略 Sh={w['strategy_sharpe']:+.2f}")
        ax.plot(bench_cum,  color=_FG, lw=1.2, ls="--", alpha=0.6,
                label=f"基準 Sh={w['benchmark_sharpe']:+.2f}")
        ax.fill_between(range(len(excess_cum)),
                        excess_cum, 1.0,
                        where=(excess_cum >= 1.0), color=_A3, alpha=0.15)
        ax.fill_between(range(len(excess_cum)),
                        excess_cum, 1.0,
                        where=(excess_cum < 1.0), color=_A2, alpha=0.15)
        ax.axhline(1.0, color=_FG, lw=0.5, ls=":")
        period = f"{w['val_start'][:7]}~{w['val_end'][:7]}"
        _ax(ax, f"窗口 {i+1}  [{period}]  exSh={w['excess_sharpe']:+.2f}", ylabel="累計淨值")
        ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=6, loc="upper left")

    # 隱藏多餘格
    for j in range(len(windows), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    p = OUTPUT_DIR / "final_active_return_excess_cumulative_curves.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_excess_sharpe_by_window(windows: list[dict], agg: dict):
    """各窗口超額 Sharpe 長條圖，標註 IR 閾值。"""
    fig, ax = plt.subplots(figsize=(max(8, len(windows) * 1.2), 4), facecolor=_BG)

    labels  = [f"W{i+1}\n{w['val_start'][:7]}" for i, w in enumerate(windows)]
    sharpes = [w["excess_sharpe"] for w in windows]
    colors  = [_A3 if s > 0 else _A2 for s in sharpes]

    bars = ax.bar(labels, sharpes, color=colors, alpha=0.85, width=0.6)
    ax.axhline(0, color=_FG, lw=0.8)
    ax.axhline(IR_THRESHOLD, color=_A4, lw=1.5, ls="--",
               label=f"IR 閾值={IR_THRESHOLD}")
    ax.axhline(-IR_THRESHOLD, color=_A4, lw=1.5, ls="--", alpha=0.5)

    # 標注全期 IR
    ir = agg["information_ratio"]
    ir_color = _A3 if ir > IR_THRESHOLD else _A2
    ax.text(0.98, 0.95, f"全期 IR={ir:.3f}", transform=ax.transAxes,
            ha="right", va="top", color=ir_color, fontsize=10, fontweight="bold")

    pos_ratio = agg["positive_excess_windows"] / max(agg["num_windows"], 1)
    ax.text(0.98, 0.82, f"正超額窗口比={pos_ratio:.1%}",
            transform=ax.transAxes, ha="right", va="top",
            color=_A3 if pos_ratio >= POSITIVE_WIN_RATIO else _A2, fontsize=9)

    _ax(ax, "各窗口超額 Sharpe", "驗證窗口", "超額 Sharpe")
    ax.legend(facecolor=_BG, labelcolor=_FG, fontsize=9)
    plt.tight_layout()
    p = OUTPUT_DIR / "final_active_return_excess_sharpe_by_window.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


def plot_excess_return_by_regime(windows: list[dict], bench_ret: pd.Series):
    """不同市場狀態下的超額收益分佈箱形圖。"""
    # 整理各 regime 的日超額收益
    date_excess = {}
    for w in windows:
        for d, e in zip(w["_val_dates"], w["_excess_rets"]):
            date_excess[d] = e

    all_dates  = sorted(date_excess.keys())
    excess_ser = pd.Series([date_excess[d] for d in all_dates], index=all_dates)
    masks      = _regime_masks(bench_ret, all_dates)

    regime_labels_cn = {"bull": "牛市", "bear": "熊市",
                        "high_vol": "高波動", "low_vol": "低波動"}

    data_groups = []
    labels_cn   = []
    means_      = []
    for regime_name, mask in masks.items():
        m = mask.reindex(all_dates).fillna(False)
        sub = excess_ser[m].values * 252   # 年化
        data_groups.append(sub if len(sub) > 0 else np.array([0.0]))
        labels_cn.append(regime_labels_cn[regime_name])
        means_.append(float(sub.mean()) if len(sub) > 0 else 0.0)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=_BG)
    bp = ax.boxplot(data_groups, patch_artist=True, widths=0.5,
                    medianprops={"color": _FG, "lw": 2},
                    whiskerprops={"color": _FG, "lw": 1},
                    capprops={"color": _FG, "lw": 1},
                    flierprops={"marker": ".", "markerfacecolor": _FG,
                                "markersize": 3, "alpha": 0.4})
    colors = [_A3 if m > 0 else _A2 for m in means_]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(0, color=_FG, lw=1.0)
    ax.set_xticklabels(labels_cn, color=_FG, fontsize=10)
    _ax(ax, "不同市場狀態下的年化超額收益分佈", "市場狀態", "年化超額收益")
    plt.tight_layout()
    p = OUTPUT_DIR / "final_active_return_excess_return_by_regime.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"  ✓ {p.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_final_active_return_validation(period: str = DEFAULT_PERIOD) -> dict:
    print("\n" + "="*60)
    print("超額收益統計驗證 v1.0")
    print(f"Period={period}  Horizon={HORIZON}d  TopK={TOP_K}"
          f"  Train={TRAIN_WINDOW}  Val={VAL_WINDOW}  Step={STEP_SIZE}")
    print("="*60)

    data = load_full_data(period)

    # 滾動回測
    windows = run_rolling_backtest(data)

    if not windows:
        print("  ⚠ 無有效窗口，請確認數據長度")
        return {}

    # 彙總
    agg    = aggregate_results(windows)
    regime = regime_analysis(windows, data["bench_ret"])
    verd   = final_verdict(agg, regime)

    print(f"\n全期彙總：")
    print(f"  Strategy Sharpe  = {agg['strategy_sharpe']:+.4f}")
    print(f"  Benchmark Sharpe = {agg['benchmark_sharpe']:+.4f}")
    print(f"  Excess Sharpe    = {agg['excess_sharpe']:+.4f}")
    print(f"  Information Ratio= {agg['information_ratio']:+.4f}  "
          f"（閾值 {IR_THRESHOLD}）")
    print(f"  正超額窗口比例   = "
          f"{agg['positive_excess_windows']}/{agg['num_windows']}="
          f"{agg['positive_excess_windows']/max(agg['num_windows'],1):.1%}"
          f"  （閾值 {POSITIVE_WIN_RATIO:.0%}）")
    for regime_name, v in regime.items():
        flag = "✓" if v["excess_sharpe"] >= REGIME_NONNEG else "✗"
        print(f"  {flag} {regime_name:<10}"
              f" exSh={v['excess_sharpe']:+.3f}  n={v['num_days']}日")
    print(f"\n  ★ FINAL VERDICT：{verd}")

    # 圖表
    print("\n[圖表]")
    plot_excess_cumulative(windows)
    plot_excess_sharpe_by_window(windows, agg)
    plot_excess_return_by_regime(windows, data["bench_ret"])

    # 組裝 JSON
    def _clean(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    report = {
        "config": {
            "model":         "Ridge",
            "horizon":       HORIZON,
            "top_k":         TOP_K,
            "benchmark":     "equal_weight_9_stocks",
            "train_window":  TRAIN_WINDOW,
            "val_window":    VAL_WINDOW,
            "step_size":     STEP_SIZE,
            "leakage_defense": "train_end = val_start - horizon",
            "rebalance_freq": REBAL_FREQ,
            "period":        period,
        },
        "windows":                [_clean(w) for w in windows],
        "full_period_aggregated": agg,
        "by_regime":              regime,
        "final_verdict":          verd,
    }

    json_path = OUTPUT_DIR / "final_active_return_validation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  JSON 報告：{json_path}")
    print("="*60)

    return report


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="超額收益統計驗證")
    parser.add_argument("--period", type=str, default=DEFAULT_PERIOD,
                        help="數據期間，例如 6y")
    args = parser.parse_args()
    run_final_active_return_validation(period=args.period)