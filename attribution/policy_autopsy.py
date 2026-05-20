"""
diagnostics/policy_autopsy.py
================================
Policy Autopsy — 策略決策空間解剖工具

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.policy_autopsy
    python -m diagnostics.policy_autopsy --model storage/models/portfolio_w2_runD.pkl
    python -m diagnostics.policy_autopsy --window 2 --run D

輸出至 diagnostics/output/
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

# ── 路徑設定 ──────────────────────────────────────────────────────────────────
BACKEND_DIR  = Path(__file__).resolve().parent.parent
OUTPUT_DIR   = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 資料載入
# ═══════════════════════════════════════════════════════════════════════════════

def load_model_and_data(model_path: str, window: int = 2, run_id: str = "D"):
    """
    載入模型與驗證集資料。
    驗證集直接從 AlphaValidator 的 _load_market_data 流程取得，
    並根據模型 checkpoint 中記錄的 val_start/val_end 切片。
    """
    import torch
    from configs.base_config    import DEVICE
    from configs.trading_config import TRADEABLE_STOCKS, OBSERVABLE_STOCKS, N_FEATURES
    from src.data.loader        import load_all_stocks
    from src.data.processor     import align_features

    print(f"[Autopsy] 載入模型：{model_path}")
    with open(model_path, "rb") as f:
        ckpt = pickle.load(f)

    # 讀取模型中記錄的驗證區間
    summary   = ckpt.get("summary", {})
    val_start = summary.get("val_start", "2024-04-01")
    val_end   = summary.get("val_end",   "2025-04-01")
    period    = ckpt.get("period", "6y")
    print(f"[Autopsy] 驗證區間：{val_start} ~ {val_end}，資料期間：{period}")

    # 載入市場資料
    print("[Autopsy] 載入市場資料...")
    stocks = load_all_stocks(period)
    feat_dfs, prices_dict, volumes_dict, feat_names, dates = align_features(stocks)

    tradeable_ids  = TRADEABLE_STOCKS
    observable_ids = OBSERVABLE_STOCKS
    dates_arr      = np.array(dates)
    mask           = (dates_arr >= val_start) & (dates_arr <= val_end)
    val_idx        = np.where(mask)[0]

    print(f"[Autopsy] 驗證集：{len(val_idx)} 天 ({dates[val_idx[0]]} ~ {dates[val_idx[-1]]})")

    # 載入 Actor
    try:
        from src.models.architectures import PortfolioActorLogitDelta, N_ACTIONS
    except ImportError as e:
        raise RuntimeError(f"無法載入模型架構：{e}")

    actor = PortfolioActorLogitDelta(ckpt["state_dim"], ckpt["n_stocks"])
    actor.load_state_dict(ckpt["actor_state"])
    actor.to(DEVICE)
    actor.eval()

    return {
        "actor":          actor,
        "feat_dfs":       feat_dfs,
        "prices_dict":    prices_dict,
        "dates":          dates,
        "val_idx":        val_idx,
        "tradeable_ids":  tradeable_ids,
        "observable_ids": observable_ids,
        "n_feat":         N_FEATURES,
        "device":         DEVICE,
        "n_actions":      N_ACTIONS,
        "val_start":      val_start,
        "val_end":        val_end,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Actor 推理 — 收集每日動作向量
# ═══════════════════════════════════════════════════════════════════════════════

def collect_actions(data: dict) -> np.ndarray:
    """
    對驗證集每一天餵入 Actor，收集 n_stocks 維權重向量。
    Returns:
        actions: shape (n_val_days, n_stocks)
    """
    import torch
    from configs.trading_config import LOT_SIZE

    actor          = data["actor"]
    feat_dfs       = data["feat_dfs"]
    prices_dict    = data["prices_dict"]
    val_idx        = data["val_idx"]
    tradeable_ids  = data["tradeable_ids"]
    observable_ids = data["observable_ids"]
    n_feat         = data["n_feat"]
    device         = data["device"]
    n_actions      = data["n_actions"]
    n_stocks       = len(tradeable_ids)

    actions     = []
    logit_state = torch.zeros(1, n_actions, dtype=torch.float32, device=device)
    lots_held   = np.zeros(n_stocks, dtype=np.int64)

    print(f"[Autopsy] 推理 {len(val_idx)} 步...")
    actor.eval()
    with torch.no_grad():
        for t in val_idx:
            raw_vecs = [feat_dfs[sid].iloc[t].values for sid in observable_ids]
            raw_vecs = [v[:n_feat] for v in raw_vecs]
            feat_vec = np.concatenate(raw_vecs).astype(np.float32)
            feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=10.0, neginf=-10.0)

            prices_T = np.array([prices_dict[sid][t] for sid in tradeable_ids], dtype=np.float64)
            lot_val  = lots_held * LOT_SIZE * prices_T
            total    = lot_val.sum() + 1_000_000   # 用固定資本近似

            obs = np.concatenate([
                feat_vec,
                lot_val / (total + 1e-8),
                np.zeros(n_stocks),    # odd_held 近似為 0
                [1_000_000 / (total + 1e-8)],
            ]).astype(np.float32)

            s = torch.FloatTensor(obs).unsqueeze(0).to(device)
            w, logit_state, _ = actor.sample(s, logit_state=logit_state)
            weights = w.squeeze(0).cpu().numpy()[:n_stocks]
            actions.append(weights)

    actions = np.array(actions, dtype=np.float64)   # (n_days, n_stocks)
    print(f"[Autopsy] 動作矩陣：{actions.shape}")
    return actions


# ═══════════════════════════════════════════════════════════════════════════════
# 3. 市場狀態標籤
# ═══════════════════════════════════════════════════════════════════════════════

def compute_regime_labels(data: dict) -> list[str]:
    """
    以 0050 的 vol_20 的 60 日百分位定義五種市場狀態：
      Low Vol / Mid Vol / High Vol / Expansion / Contraction
    """
    from configs.trading_config import BENCHMARK_STOCK

    prices   = data["prices_dict"][BENCHMARK_STOCK]
    val_idx  = data["val_idx"]
    dates    = data["dates"]
    dates_arr = np.array(dates)

    labels = []
    vol_vals = []

    # 計算每日 vol_20
    for t in val_idx:
        start = max(0, int(t) - 20)
        rets  = np.diff(np.log(prices[start:int(t) + 1] + 1e-8))
        vol   = float(np.std(rets)) if len(rets) > 1 else 0.0
        vol_vals.append(vol)

    vol_arr = np.array(vol_vals)

    # 用滾動 60 日百分位計算 vol 分位
    pctile_labels = []
    for k in range(len(val_idx)):
        start = max(0, k - 60)
        window_vols = vol_arr[start:k + 1]
        if len(window_vols) < 5:
            pctile = 50.0
        else:
            pctile = float(np.sum(window_vols <= vol_arr[k]) / len(window_vols) * 100)
        pctile_labels.append(pctile)

    pctile_arr = np.array(pctile_labels)

    # 分類
    # 同時計算 10 日報酬判斷 Expansion / Contraction
    for k, t in enumerate(val_idx):
        p = pctile_arr[k]
        # 10 日報酬
        start10 = max(0, int(t) - 10)
        ret10   = float(prices[int(t)] / (prices[start10] + 1e-8) - 1) if int(t) > 0 else 0.0

        if p >= 80:
            if ret10 < -0.03:
                labels.append("contraction")
            else:
                labels.append("high_vol")
        elif p >= 60:
            if ret10 > 0.03:
                labels.append("expansion")
            else:
                labels.append("mid_vol")
        else:
            labels.append("low_vol")

    return labels


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 指標計算
# ═══════════════════════════════════════════════════════════════════════════════

REGIME_NAMES = ["low_vol", "mid_vol", "high_vol", "expansion", "contraction"]


def compute_entropy(actions: np.ndarray) -> np.ndarray:
    """H = -sum(p_i * log(p_i + 1e-10))，逐日計算。"""
    p     = np.clip(actions, 1e-10, 1.0)
    p_sum = p.sum(axis=1, keepdims=True)
    p     = p / (p_sum + 1e-10)
    return -np.sum(p * np.log(p + 1e-10), axis=1)


def compute_mobility(actions: np.ndarray) -> np.ndarray:
    """||a_t - a_{t-1}||_2，第一天設為 0。"""
    diff = np.diff(actions, axis=0)
    mob  = np.linalg.norm(diff, axis=1)
    return np.concatenate([[0.0], mob])


def compute_action_occupancy(actions: np.ndarray, n_bins: int = 10) -> float:
    """
    動作空間佔比：把每維權重分成 n_bins 格，計算被佔用的格子比例。
    用來衡量策略多樣性，越小代表越集中。
    """
    n_stocks = actions.shape[1]
    occupied = set()
    for row in actions:
        bucket = tuple(int(w * n_bins) for w in row)
        occupied.add(bucket)
    total_possible = n_bins ** n_stocks
    return len(occupied) / total_possible


def compute_regime_separation(actions: np.ndarray, labels: list[str]) -> float:
    """
    不同市場狀態動作分佈的平均 KL 散度。
    用各狀態的平均動作向量（視為離散分佈）計算交叉 KL。
    """
    regime_means = {}
    for r in REGIME_NAMES:
        idx = [i for i, l in enumerate(labels) if l == r]
        if len(idx) >= 3:
            regime_means[r] = actions[idx].mean(axis=0)

    if len(regime_means) < 2:
        return 0.0

    def kl(p, q):
        p = np.clip(p / (p.sum() + 1e-10), 1e-10, 1.0)
        q = np.clip(q / (q.sum() + 1e-10), 1e-10, 1.0)
        return float(np.sum(p * np.log(p / q)))

    kl_vals = []
    regimes = list(regime_means.keys())
    for i in range(len(regimes)):
        for j in range(i + 1, len(regimes)):
            kl_vals.append(kl(regime_means[regimes[i]], regime_means[regimes[j]]))

    return float(np.mean(kl_vals)) if kl_vals else 0.0


def compute_transition_lag(actions: np.ndarray, labels: list[str],
                           window: int = 10) -> tuple[int, float]:
    """
    市場狀態切換後，觀察 window 天內動作變化是否顯著。
    Returns: (lag_days, magnitude_mean)
    """
    mobility = compute_mobility(actions)
    n        = len(labels)
    event_responses = []   # 每個切換事件後各天的 mobility

    for k in range(1, n):
        if labels[k] != labels[k - 1]:   # 狀態切換點
            after = mobility[k:min(k + window, n)]
            event_responses.append(after)

    if not event_responses:
        return 0, 0.0

    max_len   = min(window, max(len(r) for r in event_responses))
    avg_curve = np.zeros(max_len)
    counts    = np.zeros(max_len)
    for resp in event_responses:
        for d, v in enumerate(resp[:max_len]):
            avg_curve[d] += v
            counts[d] += 1
    counts  = np.maximum(counts, 1)
    avg_curve /= counts

    # 找到第一個顯著超過基準的天數
    baseline = float(mobility.mean())
    lag_days = max_len   # 預設：無法在 window 內偵測到反應
    for d, val in enumerate(avg_curve):
        if val > baseline * 1.5:
            lag_days = d + 1
            break

    magnitude = float(avg_curve.mean()) if len(avg_curve) > 0 else 0.0
    return lag_days, magnitude


def compute_entropy_recovery(entropy: np.ndarray, labels: list[str],
                             threshold: float = 0.5) -> int | None:
    """
    若熵在高波動期間塌縮（< threshold），
    計算塌縮後多少天才恢復到正常水準（> threshold * 1.2）。
    Returns None 若熵未恢復。
    """
    in_collapse = False
    collapse_day = None

    for k, (h, l) in enumerate(zip(entropy, labels)):
        if l in ("high_vol", "contraction") and h < threshold:
            if not in_collapse:
                in_collapse  = True
                collapse_day = k
        elif in_collapse and h > threshold * 1.2:
            return k - collapse_day

    return None   # 熵未恢復


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PCA
# ═══════════════════════════════════════════════════════════════════════════════

def run_pca(actions: np.ndarray) -> np.ndarray:
    """PCA 降至 2 維，手動實作（不依賴 sklearn）。"""
    X   = actions - actions.mean(axis=0)
    cov = (X.T @ X) / (len(X) - 1)
    # 用 numpy eigenvectors（取前 2 個最大特徵值）
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    pc    = vecs[:, order[:2]]
    return X @ pc   # (n_days, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 圖表輸出
# ═══════════════════════════════════════════════════════════════════════════════

REGIME_COLORS = {
    "low_vol":     "#1D9E75",
    "mid_vol":     "#378ADD",
    "high_vol":    "#E24B4A",
    "expansion":   "#E6A817",
    "contraction": "#9B59B6",
}
REGIME_LABELS_CN = {
    "low_vol":     "低波動",
    "mid_vol":     "中波動",
    "high_vol":    "高波動",
    "expansion":   "擴張",
    "contraction": "收縮",
}


def plot_pca_regime(pca_coords: np.ndarray, labels: list[str], dates: list[str],
                    val_idx: np.ndarray, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    for regime in REGIME_NAMES:
        idx = [i for i, l in enumerate(labels) if l == regime]
        if not idx:
            continue
        ax.scatter(pca_coords[idx, 0], pca_coords[idx, 1],
                   c=REGIME_COLORS[regime], label=REGIME_LABELS_CN[regime],
                   alpha=0.5, s=20, edgecolors="none")

    ax.set_xlabel("PC1", fontsize=11)
    ax.set_ylabel("PC2", fontsize=11)
    ax.set_title("動作空間 PCA（以市場狀態著色）", fontsize=13)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_dir / "action_pca_regime.png", dpi=150)
    plt.close()
    print("[Autopsy] 已儲存 action_pca_regime.png")


def plot_boxplot(values_by_regime: dict, title: str, ylabel: str,
                 filename: str, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    data    = []
    xlabels = []
    colors  = []
    for r in REGIME_NAMES:
        vals = values_by_regime.get(r, [])
        if vals:
            data.append(vals)
            xlabels.append(REGIME_LABELS_CN[r])
            colors.append(REGIME_COLORS[r])

    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticklabels(xlabels, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()
    print(f"[Autopsy] 已儲存 {filename}")


def plot_timeseries(values: np.ndarray, labels: list[str], dates_val: list[str],
                    title: str, ylabel: str, filename: str, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(range(len(values)), values, color="#378ADD", linewidth=1.2, alpha=0.8)

    # 標註高波動/收縮區間
    for r, color in [("high_vol", "#E24B4A"), ("contraction", "#9B59B6")]:
        in_zone = False
        start   = 0
        for k, l in enumerate(labels):
            if l == r and not in_zone:
                in_zone = True; start = k
            elif l != r and in_zone:
                ax.axvspan(start, k, color=color, alpha=0.12)
                in_zone = False
        if in_zone:
            ax.axvspan(start, len(labels), color=color, alpha=0.12)

    # X 軸日期標記
    tick_step = max(1, len(dates_val) // 8)
    ticks     = list(range(0, len(dates_val), tick_step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([dates_val[i] for i in ticks], rotation=30, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()
    print(f"[Autopsy] 已儲存 {filename}")


def plot_transition_response(actions: np.ndarray, labels: list[str],
                             window: int = 20, output_dir: Path = OUTPUT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mobility = compute_mobility(actions)
    n        = len(labels)
    # 收集切換前後各 window 天的 mobility
    before_curves = []
    after_curves  = []

    for k in range(window, n - window):
        if labels[k] != labels[k - 1]:
            before_curves.append(mobility[k - window:k])
            after_curves.append(mobility[k:k + window])

    if not before_curves:
        print("[Autopsy] 無狀態切換事件，跳過 transition_response.png")
        return

    avg_before = np.array(before_curves).mean(axis=0)
    avg_after  = np.array(after_curves).mean(axis=0)
    x_before   = np.arange(-window, 0)
    x_after    = np.arange(0, window)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_before, avg_before, color="#378ADD", linewidth=1.5, label="切換前")
    ax.plot(x_after,  avg_after,  color="#E24B4A", linewidth=1.5, label="切換後")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.axhline(mobility.mean(), color="gray", linestyle=":", linewidth=0.8,
               alpha=0.5, label="全期均值")
    ax.set_xlabel("相對切換點天數", fontsize=11)
    ax.set_ylabel("動作遷移率", fontsize=11)
    ax.set_title(f"狀態切換前後 {window} 天動作均值變化（N={len(before_curves)} 次）", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_dir / "transition_response.png", dpi=150)
    plt.close()
    print("[Autopsy] 已儲存 transition_response.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_autopsy(model_path: str) -> dict:
    # ① 載入
    data    = load_model_and_data(model_path)
    dates   = data["dates"]
    val_idx = data["val_idx"]
    dates_val = [dates[t] for t in val_idx]

    # ② 收集動作
    actions = collect_actions(data)

    # ③ 市場狀態
    print("[Autopsy] 計算市場狀態標籤...")
    labels = compute_regime_labels(data)

    # ④ 指標計算
    print("[Autopsy] 計算熵、遷移率、佔比...")
    entropy  = compute_entropy(actions)
    mobility = compute_mobility(actions)

    occupancy  = compute_action_occupancy(actions)
    separation = compute_regime_separation(actions, labels)

    # 分組統計
    entropy_by_regime  = {}
    mobility_by_regime = {}
    for r in REGIME_NAMES:
        idx = [i for i, l in enumerate(labels) if l == r]
        entropy_by_regime[r]  = float(np.mean(entropy[idx]))  if idx else None
        mobility_by_regime[r] = float(np.mean(mobility[idx])) if idx else None

    lag_days, trans_magnitude = compute_transition_lag(actions, labels)
    recovery_days = compute_entropy_recovery(entropy, labels)

    # ⑤ PCA
    print("[Autopsy] PCA 降維...")
    pca_coords = run_pca(actions)

    # ⑥ 圖表
    print("[Autopsy] 輸出圖表...")
    plot_pca_regime(pca_coords, labels, dates, val_idx, OUTPUT_DIR)

    entropy_vals  = {r: [entropy[i]  for i, l in enumerate(labels) if l == r] for r in REGIME_NAMES}
    mobility_vals = {r: [mobility[i] for i, l in enumerate(labels) if l == r] for r in REGIME_NAMES}
    plot_boxplot(entropy_vals,  "不同市場狀態下的熵值分佈",  "Entropy H",         "entropy_by_regime.png",  OUTPUT_DIR)
    plot_boxplot(mobility_vals, "不同市場狀態下的動作遷移率", "Mobility ||Δa||₂",  "mobility_by_regime.png", OUTPUT_DIR)

    plot_timeseries(entropy,  labels, dates_val, "熵值時序（紅/紫區為高波動/收縮）", "Entropy H",        "entropy_timeseries.png",  OUTPUT_DIR)
    plot_timeseries(mobility, labels, dates_val, "遷移率時序",                       "Mobility ||Δa||₂", "mobility_timeseries.png", OUTPUT_DIR)
    plot_transition_response(actions, labels, window=20, output_dir=OUTPUT_DIR)

    # ⑦ 判決邏輯
    high_vol_entropy = entropy_by_regime.get("high_vol") or 0.0
    cond1 = occupancy < 0.2
    cond2 = high_vol_entropy < 0.5
    cond3 = recovery_days is None
    cond4 = lag_days > 5

    n_cond = sum([cond1, cond2, cond3, cond4])
    if n_cond == 4:
        verdict = "POLICY_REGIME_LOCK_CONFIRMED"
    elif n_cond >= 2:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "HYPOTHESIS_REJECTED"

    # ⑧ 摘要 JSON
    summary = {
        "model_path":               model_path,
        "val_start":                data["val_start"],
        "val_end":                  data["val_end"],
        "n_val_days":               len(val_idx),
        "n_stocks":                 actions.shape[1],

        "action_occupancy_volume":  round(occupancy,  4),
        "regime_separation_index":  round(separation, 4),

        "entropy_by_regime": {
            r: round(v, 4) if v is not None else None
            for r, v in entropy_by_regime.items()
        },
        "mobility_by_regime": {
            r: round(v, 6) if v is not None else None
            for r, v in mobility_by_regime.items()
        },

        "transition_lag_days":       lag_days,
        "transition_magnitude_mean": round(trans_magnitude, 6),
        "entropy_recovery_days":     recovery_days,

        "diagnosis": {
            "occupancy_below_0.2":        cond1,
            "high_vol_entropy_below_0.5": cond2,
            "entropy_unreovered":         cond3,
            "lag_days_above_5":           cond4,
            "conditions_triggered":       n_cond,
        },

        "verdict": verdict,
    }

    out_path = OUTPUT_DIR / "autopsy_summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Autopsy] 完成！摘要已儲存：{out_path}")
    print(f"  判決：{verdict}")
    print(f"  action_occupancy_volume  = {occupancy:.4f}  （< 0.2 → {cond1}）")
    print(f"  entropy[high_vol]        = {high_vol_entropy:.4f}  （< 0.5 → {cond2}）")
    print(f"  entropy_recovery_days    = {recovery_days}  （None → {cond3}）")
    print(f"  transition_lag_days      = {lag_days}  （> 5 → {cond4}）")

    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Policy Autopsy")
    parser.add_argument("--model", type=str,
                        default="storage/models/portfolio_w2_runD.pkl",
                        help="模型 .pkl 路徑")
    parser.add_argument("--window", type=int, default=2,
                        help="Walk-forward 窗口編號（僅用於日誌）")
    parser.add_argument("--run",    type=str, default="D",
                        help="Run ID（僅用於日誌）")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Policy Autopsy — Window {args.window} Run {args.run}")
    print(f"  模型：{args.model}")
    print(f"{'='*60}\n")

    summary = run_autopsy(args.model)

    print(f"\n{'='*60}")
    print(f"  最終判決：{summary['verdict']}")
    print(f"{'='*60}")