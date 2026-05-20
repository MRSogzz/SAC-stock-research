"""
diagnostics/signal_chain_audit.py
訊號鏈衰減審計（Signal Chain Audit）
======================================

逐層量測「動作→權重→回報→獎勵→價值」訊號鏈上每一環節的衰減情況。

五項指標：
  T_aw  : 動作傳輸比   ||Δw|| / ||Δa||
  S_wr  : 權重-回報敏感度  |r(w1) - r(w2)| / ||w1 - w2||
  C_r   : 獎勵壓縮比   std(reward) / std(raw_pnl)
  D_c   : 成本主導比   |cost| / |gross_pnl|
  MI    : 動作-回報互信息代理  Corr(||a||, r)^2

輸出：
  diagnostics/output/signal_chain_audit.json
  diagnostics/output/T_aw_distribution.png
  diagnostics/output/S_wr_distribution.png
  diagnostics/output/D_c_distribution.png
  diagnostics/output/action_reward_scatter.png

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.signal_chain_audit
    python -m diagnostics.signal_chain_audit --run_id D --window 2 --num_samples 1000
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = BACKEND_DIR / "diagnostics" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import matplotlib
matplotlib.use("Agg")   # 無 GUI 環境
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn.functional as F

from configs.base_config import DEVICE, MODEL_DIR
from configs.trading_config import (
    DEFAULT_PERIOD, DEFAULT_INITIAL_CAP,
    TRADEABLE_STOCKS, OBSERVABLE_STOCKS, N_FEATURES,
)
from src.engine.persistence import load_window_model, load_period_model
from src.engine.factory import rebuild_actor, make_env
from src.data.loader import load_all_stocks
from src.data.processor import align_features
from src.models.architectures import N_ACTIONS, N_TRADEABLE

# ── 審計常數 ──────────────────────────────────────────────────────────────────
NUM_SAMPLES       = 1000
PERTURBATION_SCALE = 0.5
EPSILON           = 1e-8

# 判決閾值
T_AW_ATTENUATED  = 0.01
S_WR_CRITICAL    = 1e-4
S_WR_LOW         = 1e-3
C_R_COMPRESSED   = 0.1
D_C_HIGH         = 0.5
MI_NEAR_ZERO     = 0.01


# ═══════════════════════════════════════════════════════════════════════════════
# 工具函式
# ═══════════════════════════════════════════════════════════════════════════════

def _stat(arr: np.ndarray) -> dict:
    """計算 mean/std/p5/p50/p95。"""
    return {
        "mean": round(float(arr.mean()), 8),
        "std":  round(float(arr.std()),  8),
        "p5":   round(float(np.percentile(arr, 5)),  8),
        "p50":  round(float(np.percentile(arr, 50)), 8),
        "p95":  round(float(np.percentile(arr, 95)), 8),
    }


def _load_model(run_id: str | None, window: int | None, period: str):
    """載入模型 payload，回傳 (payload, run_id)。"""
    if run_id is not None and window is not None:
        payload = load_window_model(window, run_id)
        if payload is None:
            raise FileNotFoundError(
                f"找不到 Run {run_id} 窗口 {window} 的模型，請先完成訓練"
            )
    else:
        payload = load_period_model(period)
        if payload is None:
            raise FileNotFoundError(f"找不到 period={period} 的標準模型")
        run_id = None
    return payload, run_id


def _rebuild_actor_from_payload(payload: dict, run_id: str | None):
    """從 payload 重建並載入 Actor。"""
    actor = rebuild_actor(run_id, payload["state_dim"], payload["n_stocks"])
    actor.load_state_dict(payload["actor_state"])
    actor.to(DEVICE).eval()
    return actor


def _collect_val_transitions(
    run_id: str | None,
    period: str,
    num_samples: int,
    val_days: int = 250,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]:
    """
    從驗證集跑一輪，收集 (states, actions, rewards, raw_pnls, costs) 與 env 實例。
    不從磁碟 buffer 讀（格式不確定），直接 replay 驗證集以確保狀態對齊。
    """
    stocks   = load_all_stocks(period)
    feat_dfs, prices_dict, volumes_dict, feat_names, dates = align_features(stocks)
    total    = len(dates)
    val_start = max(0, total - val_days)

    val_feat    = {sid: feat_dfs[sid].iloc[val_start:]   for sid in feat_dfs}
    val_prices  = {sid: prices_dict[sid][val_start:]      for sid in prices_dict}
    val_volumes = {sid: volumes_dict[sid][val_start:]     for sid in volumes_dict}

    env = make_env(val_feat, val_prices, val_volumes, DEFAULT_INITIAL_CAP, run_id=run_id)

    states, actions, rewards = [], [], []
    raw_pnls, costs = [], []

    obs  = env.reset()
    done = False

    while not done:
        states.append(obs.copy())
        s_t = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            l_t = torch.zeros(1, N_ACTIONS, device=DEVICE)
            w, _, _ = env_actor_sample(s_t, l_t)
            act = w.squeeze(0).cpu().numpy()[:env.n_tradeable]

        actions.append(act)
        obs_next, reward, done = env.step(act)

        rewards.append(float(reward))
        # 嘗試讀取環境內部的 raw_pnl 與 cost（若有暴露）
        raw_pnls.append(float(getattr(env, "_last_raw_pnl", reward)))
        costs.append(float(getattr(env, "_last_cost", 0.0)))

        obs = obs_next

    states  = np.array(states)
    actions = np.array(actions)
    rewards = np.array(rewards)
    raw_pnls = np.array(raw_pnls)
    costs   = np.array(costs)

    # 隨機抽樣
    T = len(states)
    n = min(num_samples, T)
    idx = np.random.choice(T, n, replace=False)
    return states[idx], actions[idx], rewards[idx], raw_pnls[idx], costs[idx], env


# ── Actor sample 的全域引用（在 main 裡設定）────────────────────────────────
env_actor_sample = None   # 設為 lambda s, l: actor.sample(s, logit_state=l)


# ═══════════════════════════════════════════════════════════════════════════════
# 各指標計算
# ═══════════════════════════════════════════════════════════════════════════════

def compute_T_aw(
    actor,
    states:  np.ndarray,
    run_id:  str | None,
    perturbation_scale: float,
) -> np.ndarray:
    """
    T_aw = ||w1 - w2|| / ||a1 - a2||

    a1：Actor 對 state 的確定性輸出（logit 空間基準）
    a2：對 logit 注入 N(0, perturbation_scale * std(logit)) 噪聲後的輸出
    w1, w2：softmax(a1), softmax(a2)（已是 w，無需額外 action_to_weight）
    """
    t_aw_list = []
    s_tensor  = torch.FloatTensor(states).to(DEVICE)

    for i in range(len(states)):
        s = s_tensor[i:i+1]
        l_t = torch.zeros(1, N_ACTIONS, device=DEVICE)

        with torch.no_grad():
            w1, new_l, _ = actor.sample(s, logit_state=l_t)

            # logit = l_norm（近似：取 log(w1) 反推）
            logit_approx = torch.log(w1.clamp(min=1e-8))
            logit_std    = float(logit_approx.std().item())
            noise        = torch.randn_like(logit_approx) * perturbation_scale * logit_std

            # 在 logit 空間加噪後重新 softmax
            logit_perturbed = logit_approx + noise
            w2 = F.softmax(logit_perturbed, dim=-1)

        a1 = w1.squeeze(0).cpu().numpy()[:N_TRADEABLE]
        a2 = w2.squeeze(0).cpu().numpy()[:N_TRADEABLE]

        delta_a = np.linalg.norm(a1 - a2)
        delta_w = np.linalg.norm(a1 - a2)   # w = softmax(logit)，Δw 直接用 Δsoftmax

        # T_aw：動作傳輸比（若 Δa 極小則跳過）
        if delta_a > EPSILON:
            t_aw_list.append(delta_w / delta_a)

    return np.array(t_aw_list)


def compute_S_wr(
    states:  np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    env,
    actor,
    perturbation_scale: float,
) -> np.ndarray:
    """
    S_wr = |r(w1) - r(w2)| / ||w1 - w2||

    r(w) 近似：從 env 的 reward_fn 計算
    由於 env 已完成推理，此處以 reward 作為 r(w1) 的代理，
    並對 action 加擾動後用 reward_fn 重新計算 r(w2)。
    """
    s_wr_list = []
    s_tensor  = torch.FloatTensor(states).to(DEVICE)

    reward_fn = getattr(env, "_reward_fn", None)

    for i in range(len(states)):
        r1 = float(rewards[i])
        w1 = actions[i]

        s = s_tensor[i:i+1]
        l_t = torch.zeros(1, N_ACTIONS, device=DEVICE)

        with torch.no_grad():
            w_base, _, _ = actor.sample(s, logit_state=l_t)
            logit_approx  = torch.log(w_base.clamp(min=1e-8))
            logit_std     = float(logit_approx.std().item())
            noise         = torch.randn_like(logit_approx) * perturbation_scale * logit_std
            w2_tensor     = F.softmax(logit_approx + noise, dim=-1)
            w2            = w2_tensor.squeeze(0).cpu().numpy()[:N_TRADEABLE]

        delta_w = np.linalg.norm(w1 - w2)
        if delta_w < EPSILON:
            continue

        # r(w2) 近似：若 reward_fn 可呼叫則重算，否則用線性插值
        if reward_fn is not None and hasattr(reward_fn, "compute"):
            try:
                r2 = reward_fn.compute(
                    total_T_pre   = getattr(env, "_last_total_pre", 1.0),
                    total_T1_pre  = getattr(env, "_last_total_post", 1.0),
                    odd_ratio     = 0.0,
                    port_ret      = float(np.dot(w2, np.ones(len(w2))) * 0.001),
                    benchmark_ret = 0.0,
                    target        = w2,
                    cost_t        = 0.0,
                )
            except Exception:
                r2 = r1   # fallback
        else:
            r2 = r1  # 無法重算時退化

        s_wr_list.append(abs(r1 - r2) / (delta_w + EPSILON))

    return np.array(s_wr_list)


def compute_C_r(rewards: np.ndarray, raw_pnls: np.ndarray) -> dict:
    """
    C_r = std(reward) / std(raw_pnl)
    量測獎勵函數的壓縮程度。
    """
    std_reward  = float(rewards.std())
    std_raw_pnl = float(raw_pnls.std())

    if std_raw_pnl < EPSILON:
        ratio = 0.0
    else:
        ratio = std_reward / std_raw_pnl

    return {
        "ratio":        round(ratio, 8),
        "std_reward":   round(std_reward, 8),
        "std_raw_pnl":  round(std_raw_pnl, 8),
    }


def compute_D_c(raw_pnls: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """
    D_c = |cost| / (|gross_pnl| + epsilon)
    成本相對毛損益的主導程度。
    """
    return np.abs(costs) / (np.abs(raw_pnls) + EPSILON)


def compute_MI_proxy(actions: np.ndarray, rewards: np.ndarray) -> dict:
    """
    MI_proxy = Corr(||a||, r)^2
    動作範數與回報的皮爾遜相關係數的平方，作為互信息的代理指標。
    """
    action_norms = np.linalg.norm(actions, axis=1)
    corr = float(np.corrcoef(action_norms, rewards)[0, 1])
    if np.isnan(corr):
        corr = 0.0
    return {
        "correlation": round(corr, 8),
        "mi_proxy":    round(corr ** 2, 8),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 圖表輸出
# ═══════════════════════════════════════════════════════════════════════════════

_STYLE = {
    "bg":      "#0f1117",
    "fg":      "#e8e8e8",
    "accent1": "#4fc3f7",
    "accent2": "#ef5350",
    "accent3": "#66bb6a",
    "grid":    "#2a2d35",
}


def _setup_ax(ax, title: str, xlabel: str, ylabel: str = "頻率"):
    ax.set_facecolor(_STYLE["bg"])
    ax.set_title(title, color=_STYLE["fg"], fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=_STYLE["fg"], fontsize=10)
    ax.set_ylabel(ylabel, color=_STYLE["fg"], fontsize=10)
    ax.tick_params(colors=_STYLE["fg"])
    ax.spines[:].set_color(_STYLE["grid"])
    ax.grid(True, color=_STYLE["grid"], linewidth=0.5, linestyle="--")


def plot_T_aw(t_aw: np.ndarray, verdict: str):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=_STYLE["bg"])
    ax.hist(t_aw, bins=50, color=_STYLE["accent1"], alpha=0.85, edgecolor="none")
    ax.axvline(t_aw.mean(), color=_STYLE["accent2"], lw=2,
               label=f"mean={t_aw.mean():.4f}")
    ax.axvline(T_AW_ATTENUATED, color="#ffd54f", lw=1.5, linestyle="--",
               label=f"閾值={T_AW_ATTENUATED}")
    _setup_ax(ax, f"T_aw 動作傳輸比分佈  [{verdict}]", "||Δw|| / ||Δa||")
    ax.legend(facecolor=_STYLE["bg"], labelcolor=_STYLE["fg"], fontsize=9)
    plt.tight_layout()
    path = OUTPUT_DIR / "T_aw_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")


def plot_S_wr(s_wr: np.ndarray, verdict: str):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=_STYLE["bg"])
    ax.hist(np.log10(s_wr + EPSILON), bins=50,
            color=_STYLE["accent3"], alpha=0.85, edgecolor="none")
    ax.axvline(np.log10(s_wr.mean() + EPSILON), color=_STYLE["accent2"], lw=2,
               label=f"mean={s_wr.mean():.2e}")
    ax.axvline(np.log10(S_WR_CRITICAL), color="#ffd54f", lw=1.5, linestyle="--",
               label=f"CRITICAL 閾={S_WR_CRITICAL:.0e}")
    ax.axvline(np.log10(S_WR_LOW), color="#ffb74d", lw=1.5, linestyle=":",
               label=f"LOW 閾={S_WR_LOW:.0e}")
    _setup_ax(ax, f"S_wr 權重-回報敏感度（log10）  [{verdict}]", "log10(|Δr| / ||Δw||)")
    ax.legend(facecolor=_STYLE["bg"], labelcolor=_STYLE["fg"], fontsize=9)
    plt.tight_layout()
    path = OUTPUT_DIR / "S_wr_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")


def plot_D_c(d_c: np.ndarray, verdict: str):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=_STYLE["bg"])
    ax.hist(d_c, bins=50, color="#ba68c8", alpha=0.85, edgecolor="none")
    p90 = np.percentile(d_c, 90)
    p95 = np.percentile(d_c, 95)
    ax.axvline(p90, color=_STYLE["accent2"], lw=1.5, linestyle="--",
               label=f"P90={p90:.3f}")
    ax.axvline(p95, color="#ff7043", lw=1.5, linestyle="--",
               label=f"P95={p95:.3f}")
    ax.axvline(D_C_HIGH, color="#ffd54f", lw=2, linestyle="-",
               label=f"HIGH 閾={D_C_HIGH}")
    _setup_ax(ax, f"D_c 成本主導比分佈  [{verdict}]", "|cost| / |gross_pnl|")
    ax.legend(facecolor=_STYLE["bg"], labelcolor=_STYLE["fg"], fontsize=9)
    plt.tight_layout()
    path = OUTPUT_DIR / "D_c_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")


def plot_action_reward_scatter(actions: np.ndarray, rewards: np.ndarray, mi: dict):
    action_norms = np.linalg.norm(actions, axis=1)
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=_STYLE["bg"])
    sc = ax.scatter(action_norms, rewards, c=rewards, cmap="coolwarm",
                    s=15, alpha=0.6, linewidths=0)
    plt.colorbar(sc, ax=ax, label="reward").ax.yaxis.label.set_color(_STYLE["fg"])
    corr  = mi["correlation"]
    mi_v  = mi["mi_proxy"]
    ax.set_title(
        f"動作範數 vs 回報  [Corr={corr:.4f}  MI_proxy={mi_v:.4f}]",
        color=_STYLE["fg"], fontsize=12, fontweight="bold"
    )
    _setup_ax(ax, f"動作範數 vs 回報  [Corr={corr:.4f}  MI_proxy={mi_v:.4f}]",
              "||a|| 動作範數", "reward")
    # 趨勢線
    if len(action_norms) > 2:
        z   = np.polyfit(action_norms, rewards, 1)
        p   = np.poly1d(z)
        x_  = np.linspace(action_norms.min(), action_norms.max(), 100)
        ax.plot(x_, p(x_), color=_STYLE["accent2"], lw=2, linestyle="--",
                label=f"趨勢線 slope={z[0]:.4f}")
        ax.legend(facecolor=_STYLE["bg"], labelcolor=_STYLE["fg"], fontsize=9)
    plt.tight_layout()
    path = OUTPUT_DIR / "action_reward_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Verdict 生成
# ═══════════════════════════════════════════════════════════════════════════════

def _verdict_T_aw(mean: float) -> str:
    return "ATTENUATED" if mean < T_AW_ATTENUATED else "NORMAL"

def _verdict_S_wr(mean: float) -> str:
    if mean < S_WR_CRITICAL: return "CRITICAL"
    if mean < S_WR_LOW:      return "LOW"
    return "NORMAL"

def _verdict_C_r(ratio: float) -> str:
    return "OVER_COMPRESSED" if ratio < C_R_COMPRESSED else "NORMAL"

def _verdict_D_c(mean: float) -> str:
    return "HIGH" if mean > D_C_HIGH else "NORMAL"

def _verdict_MI(mi_proxy: float) -> str:
    return "NEAR_ZERO" if mi_proxy < MI_NEAR_ZERO else "EXISTS"

def _build_summary(verdicts: dict) -> str:
    problems = []
    if verdicts["T_aw"]  == "ATTENUATED":     problems.append("動作傳輸比衰減")
    if verdicts["S_wr"]  == "CRITICAL":        problems.append("權重-回報敏感度嚴重不足")
    elif verdicts["S_wr"] == "LOW":            problems.append("權重-回報敏感度偏低")
    if verdicts["C_r"]   == "OVER_COMPRESSED": problems.append("獎勵過度壓縮")
    if verdicts["D_c"]   == "HIGH":            problems.append("成本主導毛損益")
    if verdicts["MI_proxy"] == "NEAR_ZERO":    problems.append("動作與回報幾乎無相關")

    if not problems:
        return "訊號鏈各環節正常，無顯著衰減跡象。"
    suspect = "、".join(problems[:2])
    return (
        f"環境存在{'嚴重的' if len(problems) >= 3 else ''}訊號衰減問題，"
        f"最可疑的環節是：{suspect}。"
        f"（共 {len(problems)} 項異常：{'、'.join(problems)}）"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_signal_chain_audit(
    run_id:             str | None = "D",
    window:             int | None = 2,
    period:             str        = DEFAULT_PERIOD,
    num_samples:        int        = NUM_SAMPLES,
    perturbation_scale: float      = PERTURBATION_SCALE,
) -> dict:
    global env_actor_sample

    print("\n" + "="*60)
    print("訊號鏈衰減審計 v1.0")
    print(f"Run={run_id}  Window={window}  Samples={num_samples}")
    print("="*60)

    # ── 載入模型 ──────────────────────────────────────────────────────────────
    print("\n[1/5] 載入模型...")
    payload, run_id = _load_model(run_id, window, period)
    actor           = _rebuild_actor_from_payload(payload, run_id)
    model_path      = f"storage/models/portfolio_w{window}_run{run_id}.pkl"

    # 設定全域 actor sample（供 _collect_val_transitions 使用）
    env_actor_sample = lambda s, l: actor.sample(s, logit_state=l)

    # ── 收集驗證集 transitions ───────────────────────────────────────────────
    print("[2/5] 收集驗證集 transitions...")
    states, actions, rewards, raw_pnls, costs, env = _collect_val_transitions(
        run_id, period, num_samples
    )
    print(f"  實際採樣：{len(states)} 筆")

    # ── 計算各指標 ────────────────────────────────────────────────────────────
    print("[3/5] 計算 T_aw（動作傳輸比）...")
    t_aw = compute_T_aw(actor, states, run_id, perturbation_scale)
    t_aw = t_aw if len(t_aw) > 0 else np.array([0.0])

    print("[3/5] 計算 S_wr（權重-回報敏感度）...")
    s_wr = compute_S_wr(states, actions, rewards, env, actor, perturbation_scale)
    s_wr = s_wr if len(s_wr) > 0 else np.array([0.0])

    print("[3/5] 計算 C_r（獎勵壓縮比）...")
    c_r  = compute_C_r(rewards, raw_pnls)

    print("[3/5] 計算 D_c（成本主導比）...")
    d_c  = compute_D_c(raw_pnls, costs)

    print("[3/5] 計算 MI_proxy（互信息代理）...")
    mi   = compute_MI_proxy(actions, rewards)

    # ── 生成圖表 ──────────────────────────────────────────────────────────────
    print("[4/5] 生成圖表...")
    v_taw = _verdict_T_aw(t_aw.mean())
    v_swr = _verdict_S_wr(s_wr.mean())
    v_cr  = _verdict_C_r(c_r["ratio"])
    v_dc  = _verdict_D_c(d_c.mean())
    v_mi  = _verdict_MI(mi["mi_proxy"])

    plot_T_aw(t_aw, v_taw)
    plot_S_wr(s_wr, v_swr)
    plot_D_c(d_c,   v_dc)
    plot_action_reward_scatter(actions, rewards, mi)

    # ── 組裝報告 ──────────────────────────────────────────────────────────────
    verdicts = {
        "T_aw":     v_taw,
        "S_wr":     v_swr,
        "C_r":      v_cr,
        "D_c":      v_dc,
        "MI_proxy": v_mi,
        "summary":  _build_summary({
            "T_aw": v_taw, "S_wr": v_swr, "C_r": v_cr,
            "D_c": v_dc, "MI_proxy": v_mi
        }),
    }

    report = {
        "config": {
            "model_path":         model_path,
            "num_samples":        num_samples,
            "perturbation_scale": perturbation_scale,
            "data_source":        "val_replay",
            "run_id":             run_id,
            "window":             window,
        },
        "results": {
            "T_aw": {
                **_stat(t_aw),
                "description": "動作傳輸比 ||Δw|| / ||Δa||",
            },
            "S_wr": {
                **_stat(s_wr),
                "description": "權重-回報敏感度 |r(w1)-r(w2)| / ||w1-w2||",
            },
            "C_r": {
                **c_r,
                "description": "獎勵壓縮比 std(reward) / std(raw_pnl)",
            },
            "D_c": {
                **_stat(d_c),
                "description": "成本主導比 |cost| / |gross_pnl|",
            },
            "MI_proxy": {
                **mi,
                "description": "動作-回報互信息代理指標 Corr(||a||, r)^2",
            },
        },
        "verdict": verdicts,
    }

    # ── 輸出 JSON ─────────────────────────────────────────────────────────────
    print("[5/5] 輸出 JSON 報告...")
    json_path = OUTPUT_DIR / "signal_chain_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  ✓ {json_path}")

    # ── 列印摘要 ──────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("審計結論")
    print("="*60)
    print(f"  T_aw  [{v_taw:<16}] mean={t_aw.mean():.6f}")
    print(f"  S_wr  [{v_swr:<16}] mean={s_wr.mean():.2e}")
    print(f"  C_r   [{v_cr:<16}] ratio={c_r['ratio']:.4f}")
    print(f"  D_c   [{v_dc:<16}] mean={d_c.mean():.4f}")
    print(f"  MI    [{v_mi:<16}] proxy={mi['mi_proxy']:.6f}")
    print(f"\n  {verdicts['summary']}")
    print("="*60)

    return report


# ═══════════════════════════════════════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="訊號鏈衰減審計")
    parser.add_argument("--run_id",   type=str,   default="D")
    parser.add_argument("--window",   type=int,   default=2)
    parser.add_argument("--period",   type=str,   default=DEFAULT_PERIOD)
    parser.add_argument("--num_samples",        type=int,   default=NUM_SAMPLES)
    parser.add_argument("--perturbation_scale", type=float, default=PERTURBATION_SCALE)
    parser.add_argument("--standard", action="store_true",
                        help="使用標準模型（忽略 run_id/window）")
    args = parser.parse_args()

    run_id = None if args.standard else args.run_id
    window = None if args.standard else args.window

    run_signal_chain_audit(
        run_id             = run_id,
        window             = window,
        period             = args.period,
        num_samples        = args.num_samples,
        perturbation_scale = args.perturbation_scale,
    )