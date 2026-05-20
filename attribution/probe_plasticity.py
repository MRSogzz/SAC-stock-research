"""
training/probe_plasticity.py
==============================
可塑性探針實驗（三組對照）

Probe A：ACTION_SMOOTH_LAMBDA = 0（移除平滑懲罰）
Probe B：維持原 LAMBDA，在 Actor logits 注入 N(0,0.01) 噪聲
Probe C：控制組，所有參數維持原值

共同設定：
  - 基礎權重：portfolio_w2_runD.pkl
  - 每組 20 episodes
  - Actor LR 降至原 20%
  - LOT_SIZE=1000、正常交易成本、γ=0.995
  - 固定隨機種子（所有組相同）

執行方式（在 backend/ 目錄下）：
    python -m training.probe_plasticity
    python -m training.probe_plasticity --episodes 20 --seed 42
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = BACKEND_DIR / "diagnostics" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))

from configs.base_config    import DEVICE, MODEL_DIR
from configs.trading_config import (
    DEFAULT_INITIAL_CAP, STATE_DIM,
    ACTION_SMOOTH_LAMBDA as ORIG_SMOOTH_LAMBDA,
    TC_MULTIPLIER        as ORIG_TC_MULTIPLIER,
)
from src.data.loader     import load_all_stocks
from src.data.processor  import align_features
from src.environment.portfolio import PortfolioEnv
from src.agents.sac_agent     import SACAgentLogitDelta
from src.models.architectures import (
    PortfolioActorLogitDelta, N_ACTIONS, LEAKY_GAMMA,
)
from diagnostics.policy_autopsy import (
    load_model_and_data,
    compute_regime_labels,
    compute_mobility,
    compute_action_occupancy,
    compute_transition_lag,
    collect_actions,
)

# ── 實驗參數 ──────────────────────────────────────────────────────────────────
SEED              = 42
PROBE_EPISODES    = 20
LR_SCALE          = 0.20      # Actor LR 降至原 20%
NOISE_STD         = 0.01      # Probe B 噪聲標準差
NOISE_CLIP        = 3.0       # Probe B logits clip 上界（L）
BASELINE_MODEL    = os.path.join(MODEL_DIR, "portfolio_w2_runD.pkl")
RUN_ID            = "D"       # 使用 LinearDownside reward（Run D）


# ═══════════════════════════════════════════════════════════════════════════════
# 0. Regime labels（預先計算並固化，A/B/C 共用）
# ═══════════════════════════════════════════════════════════════════════════════

def get_or_compute_regime_labels(data: dict) -> list[str]:
    cache_path = OUTPUT_DIR / "regime_labels.json"
    if cache_path.exists():
        labels = json.loads(cache_path.read_text(encoding="utf-8"))["labels"]
        print(f"[Probe] 載入固化 regime_labels（{len(labels)} 天）")
        return labels
    labels = compute_regime_labels(data)
    cache_path.write_text(
        json.dumps({"labels": labels}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Probe] 計算並固化 regime_labels（{len(labels)} 天）")
    return labels


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 載入基礎模型 + 資料
# ═══════════════════════════════════════════════════════════════════════════════

def load_base(model_path: str) -> dict:
    import pickle
    with open(model_path, "rb") as f:
        ckpt = pickle.load(f)

    summary    = ckpt.get("summary", {})
    val_start  = summary.get("val_start",  "2025-10-02")
    val_end    = summary.get("val_end",    "2026-05-08")
    period     = ckpt.get("period", "6y")

    stocks = load_all_stocks(period)
    feat_dfs, prices_dict, volumes_dict, feat_names, dates = align_features(stocks)

    dates_arr = np.array(dates)
    mask      = (dates_arr >= val_start) & (dates_arr <= val_end)
    val_idx   = np.where(mask)[0]

    # 訓練期：val 之前的全部資料
    train_end_idx = int(val_idx[0])
    train_start_idx = max(0, train_end_idx - 750)   # 最多取 750 天

    return {
        "ckpt":             ckpt,
        "feat_dfs":         feat_dfs,
        "prices_dict":      prices_dict,
        "volumes_dict":     volumes_dict,
        "dates":            dates,
        "val_idx":          val_idx,
        "val_start":        val_start,
        "val_end":          val_end,
        "train_start_idx":  train_start_idx,
        "train_end_idx":    train_end_idx,
        "tradeable_ids":    list(prices_dict.keys())[:9],
        "observable_ids":   list(prices_dict.keys()),
        "n_feat":           len(feat_names),
    }


def make_agent_from_ckpt(ckpt: dict, lr_scale: float = 1.0) -> SACAgentLogitDelta:
    """從 checkpoint 還原 agent，並調整 Actor LR。"""
    agent = SACAgentLogitDelta(ckpt["state_dim"], ckpt["n_stocks"])
    agent.actor.load_state_dict(ckpt["actor_state"])
    agent.critic.load_state_dict(ckpt["critic_state"] if "critic_state" in ckpt else ckpt.get("critic_target_state", {}))
    agent.actor.to(DEVICE)
    agent.critic.to(DEVICE)
    agent.critic_target.to(DEVICE)

    # 調降 Actor LR
    for pg in agent.actor_opt.param_groups:
        pg["lr"] = pg["lr"] * lr_scale

    if "logit_state" in ckpt:
        agent._logit_state = np.array(ckpt["logit_state"], dtype=np.float32)

    with torch.no_grad():
        agent.log_alpha.fill_(np.log(max(ckpt.get("alpha", 1.0), agent.alpha_min)))
    agent.alpha = agent.log_alpha.exp().item()

    return agent


def make_train_env(base: dict) -> PortfolioEnv:
    s, e = base["train_start_idx"], base["train_end_idx"]
    feat   = {sid: base["feat_dfs"][sid].iloc[s:e]   for sid in base["feat_dfs"]}
    prices = {sid: base["prices_dict"][sid][s:e]      for sid in base["prices_dict"]}
    vols   = {sid: base["volumes_dict"][sid][s:e]     for sid in base["volumes_dict"]}
    return PortfolioEnv(feat, prices, vols,
                        initial_capital=DEFAULT_INITIAL_CAP,
                        reward_mode="linear")   # Run D 用 LinearDownside


# ═══════════════════════════════════════════════════════════════════════════════
# 2. 梯度範數記錄
# ═══════════════════════════════════════════════════════════════════════════════

def get_last_layer_grad_norm(agent: SACAgentLogitDelta) -> float:
    """取 Actor 最後一個線性層的梯度 L2 範數。"""
    last_layer = None
    for module in agent.actor.modules():
        if isinstance(module, torch.nn.Linear):
            last_layer = module
    if last_layer is None or last_layer.weight.grad is None:
        return 0.0
    return float(last_layer.weight.grad.norm(p=2).item())


# ═══════════════════════════════════════════════════════════════════════════════
# 3. 單 episode 訓練（含指標收集）
# ═══════════════════════════════════════════════════════════════════════════════

def train_one_episode(
    agent:      SACAgentLogitDelta,
    env:        PortfolioEnv,
    probe_mode: str,           # "A" | "B" | "C"
    smooth_lambda: float,
    rng:        np.random.Generator,
) -> dict:
    """
    執行一個完整 episode，回傳統計數據。

    probe_mode A：smooth_lambda = 0，reward 函數懲罰歸零
    probe_mode B：在 agent.actor 的 logit 輸出加噪聲
    probe_mode C：原始，不做任何修改
    """
    obs   = env.reset()
    agent.reset_logit_state()
    done  = False

    step_actions   = []
    step_turnovers = []
    step_tc        = []
    step_rewards   = []
    grad_norms     = []

    prev_action = None

    # Probe B：monkey-patch Actor.sample 加噪聲
    original_sample = None
    if probe_mode == "B":
        original_sample = agent.actor.sample

        def noisy_sample(obs_t, logit_state=None):
            # sample() 回傳 (w, new_logit, log_prob)
            # 第三個值是 log_prob (B,1)，不是 logits，不能拿來加噪聲
            w, new_logit, log_prob = original_sample(obs_t, logit_state=logit_state)
            # 在 w 的 logit 空間（log w）加噪聲後重新 softmax
            w_logits = torch.log(w.clamp(min=1e-8))          # (B, N_ACTIONS)
            noise    = torch.randn_like(w_logits) * NOISE_STD
            w_logits = torch.clamp(w_logits + noise, -NOISE_CLIP, NOISE_CLIP)
            w_noisy  = torch.softmax(w_logits, dim=-1)        # (B, N_ACTIONS)
            return w_noisy, new_logit, log_prob
        agent.actor.sample = noisy_sample

    # Probe A：暫時覆寫 env reward 函數的 smooth_lambda
    if probe_mode == "A" and hasattr(env._reward_fn, "smooth_lambda"):
        orig_smooth = env._reward_fn.smooth_lambda
        env._reward_fn.smooth_lambda = 0.0
    elif probe_mode == "A" and hasattr(env._reward_fn, "action_smooth_lambda"):
        orig_smooth = env._reward_fn.action_smooth_lambda
        env._reward_fn.action_smooth_lambda = 0.0
    else:
        orig_smooth = None

    step_count = 0
    while not done:
        action = agent.act(obs)

        if np.isnan(action).any():
            action = np.ones(env.n_tradeable) / env.n_tradeable

        next_obs, reward, done = env.step(action)
        if np.isnan(reward) or np.isinf(reward):
            reward = 0.0

        # Probe A：若 reward fn 不支援直接覆寫，從 reward 減去估計的 smooth 懲罰
        if probe_mode == "A" and orig_smooth is None and prev_action is not None:
            delta_a = action - prev_action
            smooth_pen = smooth_lambda * float(np.dot(delta_a, delta_a))
            reward += smooth_pen   # 加回被扣掉的懲罰（讓 Agent 學到「換倉不被懲罰」）

        step_rewards.append(reward)
        step_actions.append(action.copy())

        if prev_action is not None:
            mob = float(np.linalg.norm(action - prev_action))
            step_turnovers.append(mob)

        prev_action = action.copy()

        agent.push_transition(obs, action, reward, next_obs, float(done))
        step_count += 1

        if step_count % 2 == 0:
            loss_info = agent.update()
            if loss_info:
                gn = get_last_layer_grad_norm(agent)
                grad_norms.append(gn)

        obs = next_obs

    # 結尾多更新幾步
    for _ in range(4):
        loss_info = agent.update()
        if loss_info:
            grad_norms.append(get_last_layer_grad_norm(agent))

    # 還原 Probe B 的 monkey-patch
    if probe_mode == "B" and original_sample is not None:
        agent.actor.sample = original_sample

    # 還原 Probe A 的 smooth_lambda
    if probe_mode == "A" and orig_smooth is not None:
        if hasattr(env._reward_fn, "smooth_lambda"):
            env._reward_fn.smooth_lambda = orig_smooth
        elif hasattr(env._reward_fn, "action_smooth_lambda"):
            env._reward_fn.action_smooth_lambda = orig_smooth

    # 計算實際換手率（持倉變化 / 總資產）
    actions_arr = np.array(step_actions)
    mobility    = float(np.mean(np.linalg.norm(np.diff(actions_arr, axis=0), axis=1))) \
                  if len(actions_arr) > 1 else 0.0
    mob_95pct   = float(np.percentile(
        np.linalg.norm(np.diff(actions_arr, axis=0), axis=1), 95
    )) if len(actions_arr) > 1 else 0.0
    mob_series  = np.linalg.norm(np.diff(actions_arr, axis=0), axis=1) \
                  if len(actions_arr) > 1 else np.array([0.0])

    return {
        "portfolio_value":  float(env.portfolio_value()),
        "mobility_mean":    mobility,
        "mobility_tail":    float((mob_series > np.percentile(mob_series, 95)).mean())
                            if len(mob_series) > 0 else 0.0,
        "mob_95pct":        mob_95pct,
        "turnover":         float(np.mean(step_turnovers)) if step_turnovers else 0.0,
        "reward_mean":      float(np.mean(step_rewards)),
        "grad_norm_mean":   float(np.mean(grad_norms)) if grad_norms else 0.0,
        "step_count":       step_count,
        "actions":          actions_arr,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 驗證集回測（確定性推理）
# ═══════════════════════════════════════════════════════════════════════════════

def val_backtest(agent: SACAgentLogitDelta, base: dict) -> dict:
    """用訓練後的 agent 在驗證集做一次確定性回測。"""
    import math
    from configs.trading_config import LOT_SIZE, BROKER_FEE, SECURITY_TAX, MIN_FEE_LOT

    def _fee(a): return float(max(math.ceil(a * BROKER_FEE), MIN_FEE_LOT))
    def _tax(a): return float(math.ceil(a * SECURITY_TAX))

    prices_dict   = base["prices_dict"]
    feat_dfs      = base["feat_dfs"]
    val_idx       = base["val_idx"]
    tradeable_ids = base["tradeable_ids"]
    observable_ids= base["observable_ids"]
    n_feat        = base["n_feat"]
    n_stocks      = len(tradeable_ids)

    logit_state = torch.zeros(1, N_ACTIONS, dtype=torch.float32, device=DEVICE)
    capital     = float(DEFAULT_INITIAL_CAP)
    lots        = np.zeros(n_stocks, dtype=np.int64)
    curve       = [capital]
    tc_total    = 0.0

    agent.actor.eval()
    with torch.no_grad():
        for t in val_idx:
            raw = [feat_dfs[sid].iloc[t].values for sid in observable_ids]
            raw = [v[:n_feat] for v in raw]
            feat_vec = np.nan_to_num(np.concatenate(raw), nan=0.0).astype(np.float32)

            prices_T = np.array([prices_dict[sid][t] for sid in tradeable_ids])
            lot_val  = lots * LOT_SIZE * prices_T
            total    = capital + lot_val.sum()

            obs = np.concatenate([feat_vec, lot_val/(total+1e-8),
                                  np.zeros(n_stocks), [capital/(total+1e-8)]]).astype(np.float32)
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            w, logit_state, _ = agent.actor.sample(s, logit_state=logit_state)
            weights = w.squeeze(0).cpu().numpy()[:n_stocks]

            target = (total * weights / (prices_T + 1e-8) // LOT_SIZE).astype(np.int64)
            for j in range(n_stocks):
                sell = max(0, int(lots[j]) - int(target[j]))
                if sell > 0:
                    gross = sell * LOT_SIZE * float(prices_T[j])
                    capital += gross - _fee(gross) - _tax(gross)
                    tc_total += _fee(gross) + _tax(gross)
                    lots[j] -= sell
            for j in range(n_stocks):
                buy = max(0, int(target[j]) - int(lots[j]))
                if buy > 0:
                    price  = float(prices_T[j])
                    afford = int(capital // (LOT_SIZE * price + _fee(LOT_SIZE * price)))
                    buy    = min(buy, afford)
                    if buy > 0:
                        gross    = buy * LOT_SIZE * price
                        capital -= gross + _fee(gross)
                        tc_total += _fee(gross)
                        lots[j] += buy

            t_next = int(t) + 1
            if t_next < len(prices_dict[tradeable_ids[0]]):
                p1 = np.array([prices_dict[sid][t_next] for sid in tradeable_ids])
            else:
                p1 = prices_T
            curve.append(capital + (lots * LOT_SIZE * p1).sum())

    arr          = np.array(curve)
    daily_ret    = np.diff(arr) / (arr[:-1] + 1e-8)
    sharpe       = float(np.mean(daily_ret) / (np.std(daily_ret) + 1e-8) * np.sqrt(252))
    total_return = float(arr[-1] / arr[0] - 1)
    peak         = np.maximum.accumulate(arr)
    mdd          = float(((arr - peak) / (peak + 1e-8)).min())

    return {
        "sharpe":       round(sharpe,       4),
        "total_return": round(total_return, 4),
        "max_drawdown": round(mdd,          4),
        "tc_total":     round(tc_total,     2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. 狀態依賴性指標 Var(mean_action | regime)
# ═══════════════════════════════════════════════════════════════════════════════

def regime_action_variance(all_actions: np.ndarray, labels: list[str]) -> float:
    """
    計算各市場狀態下動作均值的跨狀態方差（狀態依賴性）。
    數值越大代表策略對市場狀態越敏感。
    """
    regime_means = {}
    unique = set(labels[:len(all_actions)])
    for r in unique:
        idx = [i for i, l in enumerate(labels[:len(all_actions)]) if l == r]
        if idx:
            regime_means[r] = all_actions[idx].mean(axis=0)

    if len(regime_means) < 2:
        return 0.0

    mean_vecs = np.array(list(regime_means.values()))
    return float(mean_vecs.var(axis=0).mean())


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 主實驗流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_probe(probe: str, base: dict, labels: list[str],
              episodes: int, seed: int) -> dict:
    print(f"\n{'='*60}")
    print(f"  Probe {probe} 開始（{episodes} episodes, seed={seed}）")
    smooth_lambda = 0.0 if probe == "A" else ORIG_SMOOTH_LAMBDA
    print(f"  ACTION_SMOOTH_LAMBDA = {smooth_lambda}"
          f"{'（歸零）' if probe == 'A' else ''}")
    if probe == "B":
        print(f"  Logit 噪聲 N(0,{NOISE_STD})，clip ±{NOISE_CLIP}")
    print(f"{'='*60}")

    # 固定種子
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # 每個 probe 從相同的 ckpt 起點出發
    agent = make_agent_from_ckpt(base["ckpt"], lr_scale=LR_SCALE)
    env   = make_train_env(base)

    episode_records = []
    all_actions     = []
    grad_norms_all  = []
    t0 = time.time()

    for ep in range(episodes):
        rec = train_one_episode(agent, env, probe, smooth_lambda, rng)
        episode_records.append({
            "ep":             ep + 1,
            "portfolio_value":rec["portfolio_value"],
            "mobility_mean":  round(rec["mobility_mean"], 6),
            "mobility_tail":  round(rec["mobility_tail"], 4),
            "turnover":       round(rec["turnover"],       6),
            "reward_mean":    round(rec["reward_mean"],    6),
            "grad_norm_mean": round(rec["grad_norm_mean"], 6),
        })
        all_actions.extend(rec["actions"].tolist())
        grad_norms_all.append(rec["grad_norm_mean"])

        if (ep + 1) % 5 == 0:
            print(f"  [{probe}] ep={ep+1}/{episodes}"
                  f"  pv={rec['portfolio_value']:.4f}"
                  f"  mob={rec['mobility_mean']:.6f}"
                  f"  to={rec['turnover']:.6f}"
                  f"  grad={rec['grad_norm_mean']:.4f}")

    elapsed = time.time() - t0
    all_actions_arr = np.array(all_actions)

    # 驗證集回測
    print(f"  [{probe}] 驗證集回測...")
    val_metrics = val_backtest(agent, base)

    # 匯總指標
    mob_vals  = [r["mobility_mean"] for r in episode_records]
    to_vals   = [r["turnover"]      for r in episode_records]
    tail_vals = [r["mobility_tail"] for r in episode_records]

    # 動作佔比和狀態依賴性
    occupancy     = compute_action_occupancy(all_actions_arr) if len(all_actions_arr) > 0 else 0.0
    regime_var    = regime_action_variance(all_actions_arr, labels)

    # PCA 方差比（前 3 維）
    pca_var = _pca_variance_ratio(all_actions_arr, n_components=3)

    summary = {
        "probe":          probe,
        "episodes":       episodes,
        "elapsed_sec":    round(elapsed, 1),
        "smooth_lambda":  smooth_lambda,
        "episode_series": episode_records,
        "metrics": {
            "mobility_mean":         round(float(np.mean(mob_vals)),  6),
            "mobility_tail":         round(float(np.mean(tail_vals)), 4),
            "turnover_mean":         round(float(np.mean(to_vals)),   6),
            "action_occupancy":      round(occupancy,                  6),
            "pca_variance_ratio_3d": [round(v, 4) for v in pca_var],
            "regime_action_variance":round(regime_var,                 6),
            "grad_norm_mean":        round(float(np.mean(grad_norms_all)), 6),
        },
        "val_metrics": val_metrics,
    }
    print(f"  [{probe}] 完成  mob={summary['metrics']['mobility_mean']:.6f}"
          f"  occupancy={occupancy:.6f}"
          f"  sharpe={val_metrics['sharpe']:.4f}"
          f"  mdd={val_metrics['max_drawdown']:.4f}")
    return summary


def _pca_variance_ratio(actions: np.ndarray, n_components: int = 3) -> list[float]:
    if len(actions) < n_components + 1:
        return [0.0] * n_components
    X   = actions - actions.mean(axis=0)
    cov = (X.T @ X) / max(len(X) - 1, 1)
    vals, _ = np.linalg.eigh(cov)
    vals    = np.sort(vals)[::-1]
    total   = vals.sum() + 1e-10
    return [float(v / total) for v in vals[:n_components]]


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 判決
# ═══════════════════════════════════════════════════════════════════════════════

def judge(a: dict, c: dict, b: dict) -> dict:
    """
    以 A vs C 為核心，B 為輔助診斷。
    採用相對變化量而非絕對門檻值。
    """
    am = a["metrics"]
    cm = c["metrics"]
    bm = b["metrics"]
    av = a["val_metrics"]
    cv = c["val_metrics"]

    def ratio(new, old): return new / (old + 1e-10)

    delta_mob  = ratio(am["mobility_mean"],    cm["mobility_mean"])
    delta_to   = ratio(am["turnover_mean"],    cm["turnover_mean"])
    delta_sharpe = av["sharpe"] - cv["sharpe"]
    delta_mdd    = av["max_drawdown"] - cv["max_drawdown"]

    # 狀態依賴性變化
    regime_var_change = (am["regime_action_variance"] - cm["regime_action_variance"]) \
                        / (cm["regime_action_variance"] + 1e-10)

    # 梯度範數比值（A vs C）
    grad_ratio = am["grad_norm_mean"] / (cm["grad_norm_mean"] + 1e-10)

    # Probe B 分析（探索注入是否改善 mobility）
    b_mob_ratio = ratio(bm["mobility_mean"], cm["mobility_mean"])

    # 判決條件
    cond_plastic_mob  = delta_mob >= 1.5 and delta_to >= 1.3
    cond_plastic_lag  = True   # lag 在 probe 中未直接測量，保守設 True
    cond_plastic_perf = delta_sharpe >= 0 and delta_mdd <= 0.0
    cond_plastic_regime = regime_var_change >= 0.20

    cond_churn_mob  = delta_mob >= 2.0 and delta_to >= 1.8
    cond_churn_perf = delta_sharpe < 0 or delta_mdd > 0.01

    cond_rigid_mob = delta_mob <= 1.2 and delta_to <= 1.1

    if cond_plastic_mob and cond_plastic_perf and cond_plastic_regime:
        verdict = "PLASTIC"
        verdict_label = "可塑性存在（Plastic）"
    elif cond_churn_mob and cond_churn_perf:
        verdict = "CHURN"
        verdict_label = "只是失控（Churn）"
    elif cond_rigid_mob:
        verdict = "RIGID_ATTRACTOR"
        verdict_label = "仍然靜止（Rigid Attractor）"
    else:
        verdict = "INCONCLUSIVE"
        verdict_label = "結果不明確（Inconclusive）"

    return {
        "verdict":       verdict,
        "verdict_label": verdict_label,
        "A_vs_C": {
            "delta_mobility_ratio":      round(delta_mob,           4),
            "delta_turnover_ratio":      round(delta_to,            4),
            "delta_sharpe":              round(delta_sharpe,        4),
            "delta_max_drawdown":        round(delta_mdd,           4),
            "regime_var_change_pct":     round(regime_var_change * 100, 2),
            "grad_norm_ratio":           round(grad_ratio,          4),
            "conditions": {
                "plastic_mobility":  cond_plastic_mob,
                "plastic_perf":      cond_plastic_perf,
                "plastic_regime":    cond_plastic_regime,
                "churn_mobility":    cond_churn_mob,
                "churn_perf":        cond_churn_perf,
                "rigid_attractor":   cond_rigid_mob,
            },
        },
        "B_auxiliary": {
            "b_mob_ratio_vs_c":    round(b_mob_ratio, 4),
            "b_noise_injected":    True,
            "interpretation": (
                "探索注入有效提升 mobility（策略可被外力激活）" if b_mob_ratio > 1.3
                else "探索注入無效（策略凍結非缺乏探索導致）"
            ),
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 8. 主函數
# ═══════════════════════════════════════════════════════════════════════════════

def run_all(model_path: str, episodes: int, seed: int) -> dict:
    print(f"\n{'='*60}")
    print(f"  可塑性探針實驗（三組對照）")
    print(f"  模型：{model_path}")
    print(f"  Episodes：{episodes}  Seed：{seed}  LR Scale：{LR_SCALE}")
    print(f"{'='*60}\n")

    base   = load_base(model_path)
    data   = load_model_and_data(model_path)
    labels = get_or_compute_regime_labels(data)

    print(f"\n[Probe] 原始 ACTION_SMOOTH_LAMBDA = {ORIG_SMOOTH_LAMBDA}")
    print(f"[Probe] 原始 TC_MULTIPLIER        = {ORIG_TC_MULTIPLIER}")
    print(f"[Probe] LEAKY_GAMMA               = {LEAKY_GAMMA}")

    # 三組按 C → A → B 順序執行（先跑控制組建立基準）
    result_c = run_probe("C", base, labels, episodes, seed)
    result_a = run_probe("A", base, labels, episodes, seed)
    result_b = run_probe("B", base, labels, episodes, seed)

    comparison = judge(result_a, result_c, result_b)

    report = {
        "config": {
            "model_path":          model_path,
            "episodes_per_probe":  episodes,
            "seed":                seed,
            "lr_scale":            LR_SCALE,
            "orig_smooth_lambda":  ORIG_SMOOTH_LAMBDA,
            "orig_tc_multiplier":  ORIG_TC_MULTIPLIER,
            "leaky_gamma":         float(LEAKY_GAMMA),
            "noise_std":           NOISE_STD,
            "noise_clip":          NOISE_CLIP,
        },
        "probe_A": result_a,
        "probe_B": result_b,
        "probe_C": result_c,
        "comparisons": comparison,
        "verdict": comparison["verdict"],
    }

    out_path = OUTPUT_DIR / "probe_plasticity_summary.json"
    # 移除大型 numpy 陣列後序列化
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items() if k != "actions"}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        return obj

    out_path.write_text(
        json.dumps(_clean(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n{'='*60}")
    print(f"  實驗完成！報告：{out_path}")
    print(f"  最終判決：{comparison['verdict_label']}")
    print(f"{'='*60}")
    print(f"\n  A vs C 關鍵數據：")
    avc = comparison["A_vs_C"]
    print(f"    ΔMobility ratio  = {avc['delta_mobility_ratio']:.4f}  （需 ≥ 1.5）")
    print(f"    ΔTurnover ratio  = {avc['delta_turnover_ratio']:.4f}  （需 ≥ 1.3）")
    print(f"    ΔSharpe          = {avc['delta_sharpe']:+.4f}  （需 ≥ 0）")
    print(f"    ΔMaxDD           = {avc['delta_max_drawdown']:+.4f}  （需 ≤ 0）")
    print(f"    Regime var Δ     = {avc['regime_var_change_pct']:+.2f}%  （需 ≥ +20%）")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probe Plasticity — 三組對照實驗")
    parser.add_argument("--model",    type=str, default=BASELINE_MODEL)
    parser.add_argument("--episodes", type=int, default=PROBE_EPISODES)
    parser.add_argument("--seed",     type=int, default=SEED)
    args = parser.parse_args()

    report = run_all(args.model, args.episodes, args.seed)
    avc    = report["comparisons"]["A_vs_C"]
    print(f"\n  提交段落（comparisons.A_vs_C）：")
    print(json.dumps(avc, indent=4, ensure_ascii=False))