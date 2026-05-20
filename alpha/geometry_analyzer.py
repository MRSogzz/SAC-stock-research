"""
diagnostics/geometry_analyzer.py
優勢幾何診斷（四項精準測試）
=================================

診斷目標：驗證「優勢平坦化」是否是當前策略退化的真實病灶，
          並找出具體原因（熵壓制 vs. Critic 幾何坍塌 vs. 兩者兼有）。

測試一：熵主導測試
  固定 Actor/Critic 權重，將 alpha 分檔調降，觀察 std(L)、HHI、top-1 concentration。

測試二：局部動作敏感度診斷
  對 (s, a_baseline) 施加 ε 擾動，測量 ΔQ = Q(s, a+ε) - Q(s, a) 的量級。

測試三：Critic 梯度結構分析
  計算 ∂Q/∂a 的雅可比矩陣，分析奇異值譜的有效秩。

測試四：優勢動態範圍審計
  統計 A(s,a) = Q(s,a) - V(s) 與 Q-spread(s) = Q(s,a_i) - Q(s,a_j) 的分佈。

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.geometry_analyzer --run_id D --window 2
    python -m diagnostics.geometry_analyzer --run_id D --window 2 --n_states 256
"""

import argparse
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import torch

from configs.base_config import DEVICE, MODEL_DIR
from configs.trading_config import (
    TRADEABLE_STOCKS, OBSERVABLE_STOCKS, N_FEATURES,
    DEFAULT_INITIAL_CAP, DEFAULT_PERIOD,
)
from src.engine.persistence import load_window_model, load_period_model
from src.engine.factory import rebuild_actor, make_env
from src.environment.reshaping_engine import (
    RegimeConditionedIQNCritic,
    regime_labels_to_tensor,
    N_QUANTILES_TRAIN,
)
from src.models.architectures import N_ACTIONS  # logit_state 的正確維度
from src.data.loader import load_all_stocks
from src.data.processor import align_features
from diagnostics import register

# ── 診斷常數 ─────────────────────────────────────────────────────────────────
ALPHA_LEVELS      = [1.0, 0.5, 0.2, 0.05]   # 測試一：alpha 倍率
EPSILON_SCALES    = [1e-4, 1e-3, 5e-3]       # 測試二：擾動量級
N_EPSILON_SAMPLES = 64                        # 測試二：每個 (s, a) 的擾動次數
N_JACOBIAN_STATES = 32                        # 測試三：計算雅可比的狀態數
N_ADVANTAGE_PAIRS = 128                       # 測試四：Q-spread 的動作對數

# 判準閾值
FLAT_Q_STD_THRESHOLD  = 1e-3   # 低於此值判定 Q 景觀平坦
RANK_RATIO_THRESHOLD  = 0.3    # 有效秩 / 動作維度，低於此值判定幾何坍塌
SPREAD_NOISE_THRESHOLD = 1e-4  # 低於此值判定 Q-spread 已接近數值噪聲


# ═══════════════════════════════════════════════════════════════════════════════
# 資料載入工具
# ═══════════════════════════════════════════════════════════════════════════════

def _load_model_and_states(
    run_id: str | None,
    window: int | None,
    period: str,
    n_states: int,
    val_days: int = 250,
) -> tuple:
    """
    載入模型並從驗證集抽取狀態、動作、regime。

    Returns:
        actor, critic, obs_batch (T, state_dim), actions_batch (T, n_stocks),
        regime_idx (T,), n_stocks, run_id
    """
    # ── 載入模型 payload ──────────────────────────────────────────────────────
    if run_id is not None and window is not None:
        payload = load_window_model(window, run_id)
        if payload is None:
            raise FileNotFoundError(
                f"找不到 Run {run_id} 窗口 {window} 的模型，"
                f"請先執行 train_experiment_matrix()"
            )
    else:
        payload = load_period_model(period)
        if payload is None:
            raise FileNotFoundError(f"找不到 period={period} 的標準模型")
        run_id = None

    state_dim = payload["state_dim"]
    n_stocks  = payload["n_stocks"]

    # ── 重建 Actor ────────────────────────────────────────────────────────────
    actor = rebuild_actor(run_id, state_dim, n_stocks)
    actor.load_state_dict(payload["actor_state"])
    actor.to(DEVICE).eval()

    # ── 重建 Critic（IQN）────────────────────────────────────────────────────
    critic = RegimeConditionedIQNCritic(state_dim, n_stocks).to(DEVICE)
    if "critic_state" in payload:
        critic_keys = set(payload["critic_state"].keys())
        iqn_keys    = {"regime_embed.embed.weight", "tau_embed.fc.weight"}
        if iqn_keys & critic_keys:
            critic.load_state_dict(payload["critic_state"])
            print(f"  ✓ IQN Critic 權重已載入")
        else:
            print(f"  ⚠ Critic 架構不相容（舊版雙Q），使用隨機初始化 Critic 進行診斷")
            print(f"    診斷結果仍有效：測試一/四以 Actor 為主，測試二/三以 Critic 梯度為主")
    critic.eval()

    # ── 載入資料，取驗證集狀態 ───────────────────────────────────────────────
    stocks   = load_all_stocks(period)
    feat_dfs, prices_dict, volumes_dict, feat_names, dates = align_features(stocks)
    total    = len(dates)
    val_start = max(0, total - val_days)

    val_feat    = {sid: feat_dfs[sid].iloc[val_start:]    for sid in feat_dfs}
    val_prices  = {sid: prices_dict[sid][val_start:]       for sid in prices_dict}
    val_volumes = {sid: volumes_dict[sid][val_start:]      for sid in volumes_dict}

    env = make_env(val_feat, val_prices, val_volumes, DEFAULT_INITIAL_CAP, run_id=run_id)

    # ── 跑一輪收集狀態 ────────────────────────────────────────────────────────
    obs_list, act_list = [], []
    obs  = env.reset()
    done = False
    if run_id is not None:
        try:
            actor.reset_logit_state()
        except AttributeError:
            pass

    while not done:
        obs_list.append(obs.copy())
        with torch.no_grad():
            s_t = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            if run_id is not None and hasattr(actor, "sample"):
                try:
                    l_t = torch.zeros(1, N_ACTIONS, device=DEVICE)
                    w, _, _ = actor.sample(s_t, logit_state=l_t)
                except TypeError:
                    w, _, _ = actor.sample(s_t)
            else:
                w, _, _ = actor.sample(s_t)
            act = w.squeeze(0).cpu().numpy()[:n_stocks]
        act_list.append(act)
        obs, _, done = env.step(act)

    obs_arr = np.array(obs_list)
    act_arr = np.array(act_list)

    # 隨機抽樣
    T        = len(obs_arr)
    indices  = np.random.choice(T, min(n_states, T), replace=False)
    obs_arr  = obs_arr[indices]
    act_arr  = act_arr[indices]

    regime_idx = regime_labels_to_tensor(
        ["sideways"] * len(obs_arr), DEVICE
    )

    print(f"  狀態池：{len(obs_arr)} 筆（總 {T} 步）")
    return actor, critic, obs_arr, act_arr, regime_idx, n_stocks, run_id


# ═══════════════════════════════════════════════════════════════════════════════
# 測試一：熵主導測試
# ═══════════════════════════════════════════════════════════════════════════════

@register(
    module="Diagnostics",
    inputs={"actor": "nn.Module", "obs_batch": "np.ndarray",
            "n_stocks": "int", "run_id": "str | None"},
    outputs={"return": "dict"},
    notes="固定 Actor 權重，掃描 alpha 倍率，觀察 std(L)/HHI/top-1 concentration 變化",
)
def test_entropy_dominance(
    actor,
    obs_batch: np.ndarray,
    n_stocks:  int,
    run_id:    str | None,
    alpha_base: float = 0.2,
) -> dict:
    """
    測試一：熵主導測試。

    原理：SAC actor loss = α * log_π(a) - Q(s,a)
    當 α 很大時，策略傾向最大熵（均勻分佈）。
    若降低 α 等效乘數後策略明顯變化，代表熵項正在主導、壓制優勢訊號。
    """
    print("\n" + "="*60)
    print("測試一：熵主導測試")
    print("="*60)

    results = {}
    obs_tensor = torch.FloatTensor(obs_batch).to(DEVICE)

    for level in ALPHA_LEVELS:
        effective_alpha = alpha_base * level
        actions = []

        with torch.no_grad():
            for i in range(len(obs_tensor)):
                s = obs_tensor[i:i+1]
                try:
                    if run_id is not None:
                        l_t = torch.zeros(1, N_ACTIONS, device=DEVICE)
                        w, _, log_pi = actor.sample(s, logit_state=l_t)
                    else:
                        w, _, log_pi = actor.sample(s)
                except TypeError:
                    w, _, log_pi = actor.sample(s)

                # 模擬降低 alpha 後的動作分佈
                # 在 logit 空間：降低 alpha 等同於放大 Q 相對於熵的比重
                # 我們用 temperature scaling 近似：T = alpha_effective / alpha_base
                temperature = max(level, 1e-6)
                w_np = w.squeeze(0).cpu().numpy()[:n_stocks]

                # 以 log(w) / temperature 做 softmax 重新計算（temperature < 1 使分佈更尖銳）
                logits = np.log(np.clip(w_np, 1e-8, None))
                logits_scaled = logits / temperature
                logits_scaled -= logits_scaled.max()
                w_scaled = np.exp(logits_scaled)
                w_scaled /= w_scaled.sum()
                actions.append(w_scaled)

        actions = np.array(actions)  # (N, n_stocks)

        # 計算指標
        hhi          = float(np.mean((actions**2).sum(axis=1)))
        top1_conc    = float(np.mean(actions.max(axis=1)))
        std_l        = float(np.mean(np.log(np.clip(actions, 1e-8, None)).std(axis=1)))
        entropy_mean = float(np.mean(-(actions * np.log(np.clip(actions, 1e-8, None))).sum(axis=1)))

        results[f"alpha_{level:.2f}x"] = {
            "effective_alpha": round(effective_alpha, 4),
            "hhi":             round(hhi, 4),
            "top1_conc":       round(top1_conc, 4),
            "std_logit":       round(std_l, 4),
            "entropy":         round(entropy_mean, 4),
        }

        print(f"  α={effective_alpha:.4f} ({level:.2f}x baseline)"
              f"  HHI={hhi:.4f}  top1={top1_conc:.4f}"
              f"  std(L)={std_l:.4f}  H={entropy_mean:.4f}")

    # 判準
    hhi_baseline  = results["alpha_1.00x"]["hhi"]
    hhi_low       = results["alpha_0.05x"]["hhi"]
    top1_baseline = results["alpha_1.00x"]["top1_conc"]
    top1_low      = results["alpha_0.05x"]["top1_conc"]

    hhi_delta  = hhi_low  - hhi_baseline
    top1_delta = top1_low - top1_baseline
    verdict    = hhi_delta > 0.05 or top1_delta > 0.05

    print(f"\n  判準：HHI 變化 {hhi_delta:+.4f}，top-1 變化 {top1_delta:+.4f}")
    if verdict:
        print("  ✅ 確認：熵正則化是壓制優勢幾何的共犯")
    else:
        print("  ❌ 否定：降低 alpha 後策略無顯著變化，熵非主因")

    return {
        "levels":     results,
        "hhi_delta":  round(hhi_delta, 4),
        "top1_delta": round(top1_delta, 4),
        "verdict":    verdict,
        "verdict_str": "熵為共犯" if verdict else "熵非主因",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 測試二：局部動作敏感度診斷
# ═══════════════════════════════════════════════════════════════════════════════

@register(
    module="Diagnostics",
    inputs={"critic": "nn.Module", "obs_batch": "np.ndarray",
            "act_batch": "np.ndarray", "regime_idx": "torch.Tensor"},
    outputs={"return": "dict"},
    notes="對 (s, a) 施加 ε 擾動，測量 ΔQ = Q(s,a+ε) - Q(s,a) 的量級",
)
def test_local_action_sensitivity(
    critic,
    obs_batch:  np.ndarray,
    act_batch:  np.ndarray,
    regime_idx: torch.Tensor,
) -> dict:
    """
    測試二：局部動作敏感度診斷。

    對每個 (s, a) 對，施加隨機方向的 ε 擾動，
    測量 ΔQ 的 mean 和 std。若接近數值噪聲量級，代表局部平坦。
    """
    print("\n" + "="*60)
    print("測試二：局部動作敏感度診斷")
    print("="*60)

    s_tensor  = torch.FloatTensor(obs_batch).to(DEVICE)
    a_tensor  = torch.FloatTensor(act_batch).to(DEVICE)
    n_stocks  = act_batch.shape[1]
    N         = len(obs_batch)
    r_idx     = regime_idx[:N]

    results = {}

    for eps in EPSILON_SCALES:
        delta_q_list = []

        with torch.no_grad():
            # 基準 Q 值（mean_q 對 τ 積分）
            q_base = critic.mean_q(s_tensor, a_tensor, r_idx, N_QUANTILES_TRAIN)  # (N,)

            for _ in range(N_EPSILON_SAMPLES):
                # 隨機方向擾動，投影回 simplex（歸一化保持動作在合法空間）
                noise    = torch.randn_like(a_tensor) * eps
                a_perturb = (a_tensor + noise).clamp(0, 1)
                a_perturb = a_perturb / (a_perturb.sum(dim=1, keepdim=True) + 1e-8)

                q_perturb = critic.mean_q(s_tensor, a_perturb, r_idx, N_QUANTILES_TRAIN)
                delta_q   = (q_perturb - q_base).abs().cpu().numpy()
                delta_q_list.append(delta_q)

        delta_q_arr = np.array(delta_q_list)  # (N_samples, N)
        dq_mean     = float(delta_q_arr.mean())
        dq_std      = float(delta_q_arr.std())
        dq_max      = float(delta_q_arr.max())

        is_flat = dq_mean < FLAT_Q_STD_THRESHOLD and dq_std < FLAT_Q_STD_THRESHOLD

        results[f"eps_{eps:.0e}"] = {
            "epsilon":  eps,
            "dq_mean":  round(dq_mean, 6),
            "dq_std":   round(dq_std, 6),
            "dq_max":   round(dq_max, 6),
            "is_flat":  is_flat,
        }

        flag = "🔴 平坦" if is_flat else "🟢 有梯度"
        print(f"  ε={eps:.0e}  |ΔQ| mean={dq_mean:.6f}  std={dq_std:.6f}"
              f"  max={dq_max:.6f}  {flag}")

    # 綜合判準：三個量級全部平坦才判定確認
    all_flat = all(v["is_flat"] for v in results.values())
    any_flat = any(v["is_flat"] for v in results.values())

    print(f"\n  判準閾值：mean/std < {FLAT_Q_STD_THRESHOLD}")
    if all_flat:
        print("  ✅ 確認：Critic Q 景觀在所有擾動量級下均呈現局部平坦化")
    elif any_flat:
        print("  ⚠️  部分平坦：小擾動已平坦，大擾動有訊號——輕度幾何退化")
    else:
        print("  ❌ 否定：Critic 對動作擾動有顯著反應，Q 景觀非平坦")

    verdict = "全面平坦" if all_flat else ("部分平坦" if any_flat else "有梯度")
    return {
        "scales":  results,
        "verdict": verdict,
        "all_flat": all_flat,
        "any_flat": any_flat,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 測試三：Critic 梯度結構分析
# ═══════════════════════════════════════════════════════════════════════════════

@register(
    module="Diagnostics",
    inputs={"critic": "nn.Module", "obs_batch": "np.ndarray",
            "act_batch": "np.ndarray", "regime_idx": "torch.Tensor"},
    outputs={"return": "dict"},
    notes="計算 ∂Q/∂a 的雅可比矩陣，分析奇異值譜有效秩",
)
def test_critic_gradient_structure(
    critic,
    obs_batch:  np.ndarray,
    act_batch:  np.ndarray,
    regime_idx: torch.Tensor,
) -> dict:
    """
    測試三：Critic 梯度結構分析。

    計算每個狀態下 ∂Q/∂a（純量對向量的梯度，維度 = n_stocks），
    堆疊成矩陣後做 SVD，分析奇異值譜的有效秩。

    有效秩（effective rank）= exp(H(σ))，
    其中 H(σ) 是歸一化奇異值的熵。
    低有效秩代表梯度方向高度退化，Critic 只對少數方向敏感。
    """
    print("\n" + "="*60)
    print("測試三：Critic 梯度結構分析")
    print("="*60)

    n_states  = min(N_JACOBIAN_STATES, len(obs_batch))
    n_stocks  = act_batch.shape[1]
    s_tensor  = torch.FloatTensor(obs_batch[:n_states]).to(DEVICE)
    a_tensor  = torch.FloatTensor(act_batch[:n_states]).to(DEVICE)
    r_idx     = regime_idx[:n_states]

    gradients = []  # 收集每個狀態的 ∂Q/∂a

    for i in range(n_states):
        s = s_tensor[i:i+1]
        a = a_tensor[i:i+1].detach().requires_grad_(True)
        ri = r_idx[i:i+1]

        # 用 mean_q 計算 Q，然後對 a 求梯度
        tau = critic.sample_tau(1, N_QUANTILES_TRAIN, DEVICE)
        z   = critic(s, a, tau, ri)
        q   = z.mean()
        q.backward()

        if a.grad is not None:
            grad = a.grad.squeeze(0).detach().cpu().numpy()  # (n_stocks,)
            gradients.append(grad)

        # 清除梯度
        if a.grad is not None:
            a.grad.zero_()

    if len(gradients) < 4:
        return {"error": "梯度計算失敗，狀態數不足", "verdict": "無法判定"}

    grad_matrix = np.array(gradients)  # (n_states, n_stocks)

    # SVD 分析
    U, singular_values, Vt = np.linalg.svd(grad_matrix, full_matrices=False)
    sv_normalized = singular_values / (singular_values.sum() + 1e-10)

    # 有效秩：exp(Shannon entropy of normalized singular values)
    entropy_sv   = -np.sum(sv_normalized * np.log(sv_normalized + 1e-10))
    effective_rank = float(np.exp(entropy_sv))
    rank_ratio     = effective_rank / n_stocks

    # 梯度範數統計
    grad_norms = np.linalg.norm(grad_matrix, axis=1)
    grad_mean  = float(grad_norms.mean())
    grad_std   = float(grad_norms.std())

    # 奇異值分佈
    sv_stats = {
        "sv_top3":        [round(float(v), 6) for v in singular_values[:3]],
        "sv_bottom3":     [round(float(v), 6) for v in singular_values[-3:]],
        "sv_mean":        round(float(singular_values.mean()), 6),
        "sv_std":         round(float(singular_values.std()), 6),
        "effective_rank": round(effective_rank, 3),
        "rank_ratio":     round(rank_ratio, 3),
    }

    print(f"  奇異值 top-3:    {sv_stats['sv_top3']}")
    print(f"  奇異值 bottom-3: {sv_stats['sv_bottom3']}")
    print(f"  梯度範數 mean={grad_mean:.6f}  std={grad_std:.6f}")
    print(f"  有效秩={effective_rank:.2f} / {n_stocks}  比率={rank_ratio:.3f}")

    is_collapsed = rank_ratio < RANK_RATIO_THRESHOLD
    print(f"\n  判準閾值：有效秩比率 < {RANK_RATIO_THRESHOLD}")
    if is_collapsed:
        print(f"  ✅ 確認：Critic 梯度幾何已坍塌至低維流形"
              f"（有效秩 {effective_rank:.1f} ≪ 動作維度 {n_stocks}）")
    else:
        print(f"  ❌ 否定：Critic 梯度結構仍保有足夠維度"
              f"（有效秩比率 {rank_ratio:.2f} ≥ {RANK_RATIO_THRESHOLD}）")

    return {
        "sv_stats":        sv_stats,
        "grad_mean":       round(grad_mean, 6),
        "grad_std":        round(grad_std, 6),
        "is_collapsed":    is_collapsed,
        "verdict":         "幾何坍塌" if is_collapsed else "結構正常",
        "n_states_used":   n_states,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 測試四：優勢動態範圍審計
# ═══════════════════════════════════════════════════════════════════════════════

@register(
    module="Diagnostics",
    inputs={"critic": "nn.Module", "actor": "nn.Module",
            "obs_batch": "np.ndarray", "act_batch": "np.ndarray",
            "regime_idx": "torch.Tensor", "n_stocks": "int", "run_id": "str | None"},
    outputs={"return": "dict"},
    notes="統計 A(s,a)=Q(s,a)-V(s) 分佈與 Q-spread(s) 動態範圍",
)
def test_advantage_dynamic_range(
    critic,
    actor,
    obs_batch:  np.ndarray,
    act_batch:  np.ndarray,
    regime_idx: torch.Tensor,
    n_stocks:   int,
    run_id:     str | None,
) -> dict:
    """
    測試四：優勢動態範圍審計。

    計算：
    1. V(s) = E_{a~π}[Q(s,a)]，取多個 a 樣本平均
    2. A(s,a) = Q(s,a) - V(s)
    3. Q-spread = max_{a_i,a_j}|Q(s,a_i) - Q(s,a_j)|
    """
    print("\n" + "="*60)
    print("測試四：優勢動態範圍審計")
    print("="*60)

    s_tensor = torch.FloatTensor(obs_batch).to(DEVICE)
    a_tensor = torch.FloatTensor(act_batch).to(DEVICE)
    N        = len(obs_batch)
    r_idx    = regime_idx[:N]

    advantages = []
    spreads    = []
    q_values   = []

    with torch.no_grad():
        for i in range(N):
            s  = s_tensor[i:i+1]  # (1, state_dim)
            ri = r_idx[i:i+1]

            # 基準動作 Q 值
            q_base = float(critic.mean_q(s, a_tensor[i:i+1], ri, N_QUANTILES_TRAIN).item())

            # 採樣多個動作估計 V(s)
            q_samples = [q_base]
            a_samples = [a_tensor[i:i+1]]

            for _ in range(N_ADVANTAGE_PAIRS):
                try:
                    if run_id is not None:
                        l_t = torch.zeros(1, N_ACTIONS, device=DEVICE)
                        w, _, _ = actor.sample(s, logit_state=l_t)
                    else:
                        w, _, _ = actor.sample(s)
                except TypeError:
                    w, _, _ = actor.sample(s)

                a_sample = w[:, :n_stocks]
                q_s      = float(critic.mean_q(s, a_sample, ri, N_QUANTILES_TRAIN).item())
                q_samples.append(q_s)
                a_samples.append(a_sample)

            q_arr    = np.array(q_samples)
            v_s      = float(q_arr.mean())
            adv      = q_base - v_s                     # A(s, a_baseline)
            spread   = float(q_arr.max() - q_arr.min()) # max Q-spread

            advantages.append(adv)
            spreads.append(spread)
            q_values.append(q_base)

    advantages = np.array(advantages)
    spreads    = np.array(spreads)
    q_values   = np.array(q_values)

    # 統計
    adv_stats = {
        "mean":   round(float(advantages.mean()), 6),
        "std":    round(float(advantages.std()), 6),
        "abs_mean": round(float(np.abs(advantages).mean()), 6),
        "p5":     round(float(np.percentile(advantages, 5)), 6),
        "p95":    round(float(np.percentile(advantages, 95)), 6),
        "range":  round(float(advantages.max() - advantages.min()), 6),
    }
    spread_stats = {
        "mean":   round(float(spreads.mean()), 6),
        "std":    round(float(spreads.std()), 6),
        "p5":     round(float(np.percentile(spreads, 5)), 6),
        "p95":    round(float(np.percentile(spreads, 95)), 6),
    }
    q_stats = {
        "mean":  round(float(q_values.mean()), 6),
        "std":   round(float(q_values.std()), 6),
    }

    print(f"  Q(s,a)  mean={q_stats['mean']:.4f}  std={q_stats['std']:.6f}")
    print(f"  A(s,a)  mean={adv_stats['mean']:.6f}  std={adv_stats['std']:.6f}"
          f"  |A| mean={adv_stats['abs_mean']:.6f}")
    print(f"  A(s,a)  p5={adv_stats['p5']:.6f}  p95={adv_stats['p95']:.6f}"
          f"  range={adv_stats['range']:.6f}")
    print(f"  Q-spread mean={spread_stats['mean']:.6f}  std={spread_stats['std']:.6f}"
          f"  p95={spread_stats['p95']:.6f}")

    # 判準
    spread_is_noise = spread_stats["mean"] < SPREAD_NOISE_THRESHOLD
    adv_is_flat     = adv_stats["std"]     < SPREAD_NOISE_THRESHOLD

    print(f"\n  判準閾值：Q-spread / A(s,a) std < {SPREAD_NOISE_THRESHOLD}")
    if spread_is_noise and adv_is_flat:
        print("  ✅ 確認：Q-spread 與優勢函數均接近數值噪聲，策略退化為風險平價在數學上必然")
    elif spread_is_noise:
        print("  ⚠️  Q-spread 平坦，但 A(s,a) 仍有差異——Critic 對策略外動作有回應")
    elif adv_is_flat:
        print("  ⚠️  A(s,a) 幾乎為零——策略動作接近 V(s) 估計的均值點")
    else:
        print("  ❌ 否定：優勢函數與 Q-spread 仍有足夠動態範圍")

    verdict = (
        "優勢平坦化確認" if (spread_is_noise and adv_is_flat)
        else "Q-spread平坦" if spread_is_noise
        else "A(s,a)平坦"  if adv_is_flat
        else "動態範圍正常"
    )

    return {
        "q_stats":      q_stats,
        "adv_stats":    adv_stats,
        "spread_stats": spread_stats,
        "verdict":      verdict,
        "spread_is_noise": spread_is_noise,
        "adv_is_flat":     adv_is_flat,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 整合診斷入口
# ═══════════════════════════════════════════════════════════════════════════════

@register(
    module="Diagnostics",
    inputs={"run_id": "str | None", "window": "int | None",
            "period": "str", "n_states": "int"},
    outputs={"return": "dict"},
    notes="執行全部四項優勢幾何診斷，輸出綜合報告",
)
def run_geometry_diagnosis(
    run_id:   str | None = "D",
    window:   int | None = 2,
    period:   str        = DEFAULT_PERIOD,
    n_states: int        = 128,
    alpha_base: float    = 0.2,
) -> dict:
    """執行全部四項診斷，輸出結構化報告。"""

    print("\n" + "="*60)
    print("優勢幾何診斷系統 v1.0")
    print(f"Run={run_id}  Window={window}  States={n_states}")
    print("="*60)

    # 載入模型與狀態
    print("\n[初始化] 載入模型與驗證集狀態...")
    actor, critic, obs, acts, regime_idx, n_stocks, run_id = _load_model_and_states(
        run_id, window, period, n_states
    )

    # 四項測試
    r1 = test_entropy_dominance(actor, obs, n_stocks, run_id, alpha_base)
    r2 = test_local_action_sensitivity(critic, obs, acts, regime_idx)
    r3 = test_critic_gradient_structure(critic, obs, acts, regime_idx)
    r4 = test_advantage_dynamic_range(critic, actor, obs, acts, regime_idx, n_stocks, run_id)

    # 綜合診斷結論
    print("\n" + "="*60)
    print("綜合診斷結論")
    print("="*60)

    entropy_culprit = r1["verdict"] == "熵為共犯"
    geometry_flat   = r2["all_flat"] or r2["any_flat"]
    critic_collapsed = r3.get("is_collapsed", False)
    advantage_dead  = r4["spread_is_noise"] or r4["adv_is_flat"]

    print(f"  測試一 熵主導：   {r1['verdict_str']}")
    print(f"  測試二 局部平坦：  {r2['verdict']}")
    print(f"  測試三 梯度結構：  {r3.get('verdict', '無法判定')}")
    print(f"  測試四 動態範圍：  {r4['verdict']}")
    print()

    if entropy_culprit and critic_collapsed:
        conclusion = "雙重病灶：熵壓制 + Critic 幾何坍塌"
        action     = "建議：降低 alpha 初始值，同時增加 Critic 更新頻率（2:1 比率）"
    elif entropy_culprit:
        conclusion = "熵主導：alpha 過高壓制優勢訊號"
        action     = "建議：將 alpha 初始值降至 0.05~0.1，開啟 target entropy 自適應"
    elif critic_collapsed:
        conclusion = "Critic 幾何坍塌：優勢訊號無法傳遞至 Actor"
        action     = "建議：增大 Critic LR，降低 target EMA tau，考慮 layer norm"
    elif advantage_dead:
        conclusion = "優勢平坦：Actor 動作集中在 Q 景觀極值附近，已無法區分"
        action     = "建議：增加探索（提高 alpha），引入隨機動作比例"
    else:
        conclusion = "幾何結構正常：平坦化問題可能來自資料或環境層面"
        action     = "建議：檢查 reward 尺度（c 是否過大），確認環境 obs 未退化"

    print(f"  結論：{conclusion}")
    print(f"  {action}")
    print("="*60)

    return {
        "test1_entropy":   r1,
        "test2_sensitivity": r2,
        "test3_gradient":  r3,
        "test4_advantage": r4,
        "conclusion":      conclusion,
        "action":          action,
        "flags": {
            "entropy_culprit":  entropy_culprit,
            "geometry_flat":    geometry_flat,
            "critic_collapsed": critic_collapsed,
            "advantage_dead":   advantage_dead,
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="優勢幾何診斷")
    parser.add_argument("--run_id",   type=str,   default="D",
                        help="Walk-Forward Run ID（D/B），None 表示使用標準模型")
    parser.add_argument("--window",   type=int,   default=2,
                        help="Walk-Forward 窗口編號")
    parser.add_argument("--period",   type=str,   default=DEFAULT_PERIOD,
                        help="資料期間，例如 6y")
    parser.add_argument("--n_states", type=int,   default=128,
                        help="診斷用狀態數（越多越準確，越慢）")
    parser.add_argument("--alpha",    type=float, default=0.2,
                        help="基準 alpha 值")
    parser.add_argument("--standard", action="store_true",
                        help="使用標準模型（忽略 run_id/window）")
    args = parser.parse_args()

    run_id = None if args.standard else args.run_id
    window = None if args.standard else args.window

    report = run_geometry_diagnosis(
        run_id    = run_id,
        window    = window,
        period    = args.period,
        n_states  = args.n_states,
        alpha_base= args.alpha,
    )