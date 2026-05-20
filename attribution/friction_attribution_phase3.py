"""
diagnostics/friction_attribution_phase3.py
===========================================
Phase 3 沙盒測試：LEAKY_GAMMA = 0.95（原值 0.995）

驗證「內部記憶慣性（洩漏積分器衰減係數）是否為策略僵化的放大器」。
LOT_SIZE 恢復原值 1000，交易成本恢復原值。

核心干預：
    原始 logit_state 更新：logit_state = gamma * logit_state + (1 - gamma) * new_logit
    沙盒干預：強制將 gamma 從 0.995 覆寫為 0.95，使記憶更快衰減。

    由於 PortfolioActorLogitDelta.sample() 在內部更新 logit_state，
    我們通過 Monkey-patch 方式攔截並修改更新邏輯。

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.friction_attribution_phase3
    python -m diagnostics.friction_attribution_phase3 --model storage/models/portfolio_w2_runD.pkl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))

from diagnostics.policy_autopsy import (
    load_model_and_data,
    compute_regime_labels,
    compute_mobility,
    compute_action_occupancy,
    compute_transition_lag,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 沙盒參數
# ═══════════════════════════════════════════════════════════════════════════════

SANDBOX_GAMMA    = 0.95    # 覆寫值（原值 0.995）
SANDBOX_LOT_SIZE = 1000    # 恢復原值


# ═══════════════════════════════════════════════════════════════════════════════
# 核心：找到並覆寫 Actor 內的 gamma
# ═══════════════════════════════════════════════════════════════════════════════

def _patch_actor_gamma(actor, new_gamma: float) -> dict:
    """
    嘗試多種方式定位並覆寫 Actor 的 gamma 參數。

    PortfolioActorLogitDelta 使用 logit_state 做洩漏積分：
        logit_state = gamma * logit_state + (1 - gamma) * delta
    gamma 可能存在於：
        1. actor.gamma（直接屬性）
        2. actor.logit_gamma（另一個常見命名）
        3. 內部某個子模組的屬性
        4. 被 hardcode 在 forward/sample 方法中（最麻煩的情況）

    Returns:
        {"found": bool, "location": str, "original_value": float}
    """
    result = {"found": False, "location": "not_found", "original_value": None}

    # 策略 1：直接屬性
    for attr in ["gamma", "logit_gamma", "leaky_gamma", "memory_gamma", "alpha_gamma"]:
        if hasattr(actor, attr):
            orig = getattr(actor, attr)
            orig_val = float(orig) if not isinstance(orig, torch.Tensor) else float(orig.item())
            setattr(actor, attr, new_gamma)
            result = {"found": True, "location": f"actor.{attr}", "original_value": orig_val}
            print(f"[Phase3] 覆寫 actor.{attr}: {orig_val} → {new_gamma}")
            return result

    # 策略 2：子模組屬性
    for name, module in actor.named_modules():
        for attr in ["gamma", "logit_gamma", "leaky_gamma"]:
            if hasattr(module, attr):
                orig = getattr(module, attr)
                orig_val = float(orig) if not isinstance(orig, torch.Tensor) else float(orig.item())
                setattr(module, attr, new_gamma)
                result = {"found": True, "location": f"{name}.{attr}", "original_value": orig_val}
                print(f"[Phase3] 覆寫 {name}.{attr}: {orig_val} → {new_gamma}")
                return result

    # 策略 3：PyTorch buffer（non-trainable tensor）
    for name, buf in actor.named_buffers():
        if "gamma" in name.lower():
            orig_val = float(buf.item())
            buf.fill_(new_gamma)
            result = {"found": True, "location": f"buffer:{name}", "original_value": orig_val}
            print(f"[Phase3] 覆寫 buffer {name}: {orig_val} → {new_gamma}")
            return result

    print(f"[Phase3] ⚠ 未找到 gamma 屬性，將採用手動 logit_state 衰減覆寫策略")
    return result


def collect_actions_gamma_patched(data: dict, sandbox_gamma: float) -> tuple[np.ndarray, dict]:
    """
    推理循環，但手動控制 logit_state 更新，強制使用 sandbox_gamma。

    當 Actor 的 gamma 無法直接覆寫時（hardcoded），
    我們在每一步推理後，將 logit_state 重新計算：
        logit_state_corrected = sandbox_gamma / original_gamma * (logit_state - new_input) + new_input
    
    但由於我們無法取得 original_gamma，採用更直接的策略：
        在每步推理前，先衰減 logit_state：
        logit_state = logit_state * (sandbox_gamma / 0.995)
    這等效於將有效 gamma 從 0.995 調整為 sandbox_gamma。
    """
    from configs.trading_config import LOT_SIZE
    from src.models.architectures import N_ACTIONS

    actor          = data["actor"]
    feat_dfs       = data["feat_dfs"]
    prices_dict    = data["prices_dict"]
    val_idx        = data["val_idx"]
    tradeable_ids  = data["tradeable_ids"]
    observable_ids = data["observable_ids"]
    n_feat         = data["n_feat"]
    device         = data["device"]
    n_stocks       = len(tradeable_ids)

    # 嘗試直接覆寫 gamma
    patch_result = _patch_actor_gamma(actor, sandbox_gamma)

    # 如果找不到 gamma，用手動縮放策略
    use_manual_scale = not patch_result["found"]
    # 手動縮放比例：每步推理前，將 logit_state 乘以此係數
    # 原始更新：ls_new = 0.995 * ls_old + (1-0.995) * delta
    # 目標更新：ls_new = 0.95  * ls_old + (1-0.95)  * delta
    # 近似策略：在餵入 Actor 前，對 ls_old 乘以 (0.95/0.995) 的補償因子
    scale_factor = sandbox_gamma / 0.995 if use_manual_scale else 1.0
    if use_manual_scale:
        print(f"[Phase3] 採用手動 logit_state 縮放策略（scale={scale_factor:.4f}）")

    actions     = []
    logit_state = torch.zeros(1, N_ACTIONS, dtype=torch.float32, device=device)
    lots_held   = np.zeros(n_stocks, dtype=np.int64)

    print(f"[Phase3] 沙盒推理（gamma={sandbox_gamma}），共 {len(val_idx)} 步...")
    actor.eval()
    with torch.no_grad():
        for t in val_idx:
            raw_vecs = [feat_dfs[sid].iloc[t].values for sid in observable_ids]
            raw_vecs = [v[:n_feat] for v in raw_vecs]
            feat_vec = np.concatenate(raw_vecs).astype(np.float32)
            feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=10.0, neginf=-10.0)

            prices_T = np.array([prices_dict[sid][t] for sid in tradeable_ids], dtype=np.float64)
            lot_val  = lots_held * LOT_SIZE * prices_T
            total    = lot_val.sum() + 1_000_000

            obs = np.concatenate([
                feat_vec,
                lot_val / (total + 1e-8),
                np.zeros(n_stocks),
                [1_000_000 / (total + 1e-8)],
            ]).astype(np.float32)

            # 手動縮放 logit_state（僅在無法直接覆寫 gamma 時啟用）
            if use_manual_scale:
                logit_state = logit_state * scale_factor

            s = torch.FloatTensor(obs).unsqueeze(0).to(device)
            w, logit_state, _ = actor.sample(s, logit_state=logit_state)
            weights = w.squeeze(0).cpu().numpy()[:n_stocks]
            actions.append(weights.copy())

            # 持倉更新
            target_lots = (total * weights / (prices_T + 1e-8) // LOT_SIZE).astype(np.int64)
            lots_held   = np.clip(target_lots, 0, None)

    actions = np.array(actions, dtype=np.float64)
    print(f"[Phase3] 沙盒動作矩陣：{actions.shape}")
    return actions, patch_result


# ═══════════════════════════════════════════════════════════════════════════════
# 沙盒回測（恢復原始交易成本）
# ═══════════════════════════════════════════════════════════════════════════════

def sandbox_backtest(data: dict, actions: np.ndarray) -> tuple[float, float]:
    """恢復原始交易成本（與 autopsy 相同）。"""
    import math
    from configs.trading_config import LOT_SIZE, BROKER_FEE, SECURITY_TAX, MIN_FEE_LOT

    def _fee(a): return float(max(math.ceil(a * BROKER_FEE), MIN_FEE_LOT))
    def _tax(a): return float(math.ceil(a * SECURITY_TAX))

    prices_dict   = data["prices_dict"]
    tradeable_ids = data["tradeable_ids"]
    val_idx       = data["val_idx"]
    n_stocks      = len(tradeable_ids)

    capital  = 1_000_000.0
    lots     = np.zeros(n_stocks, dtype=np.int64)
    curve    = [capital]

    for k, t in enumerate(val_idx):
        weights  = actions[k]
        prices_T = np.array([prices_dict[sid][t] for sid in tradeable_ids], dtype=np.float64)
        total    = capital + (lots * LOT_SIZE * prices_T).sum()
        target   = (total * weights / (prices_T + 1e-8) // LOT_SIZE).astype(np.int64)

        for j in range(n_stocks):
            sell = max(0, int(lots[j]) - int(target[j]))
            if sell > 0:
                gross    = sell * LOT_SIZE * float(prices_T[j])
                capital += gross - _fee(gross) - _tax(gross)
                lots[j] -= sell

        for j in range(n_stocks):
            buy = max(0, int(target[j]) - int(lots[j]))
            if buy > 0:
                price  = float(prices_T[j])
                afford = int(capital // (LOT_SIZE * price + _fee(LOT_SIZE * price)))
                buy    = min(buy, afford)
                if buy > 0:
                    capital -= buy * LOT_SIZE * price + _fee(buy * LOT_SIZE * price)
                    lots[j] += buy

        if int(t) + 1 < len(prices_dict[tradeable_ids[0]]):
            p1 = np.array([prices_dict[sid][int(t) + 1] for sid in tradeable_ids])
        else:
            p1 = prices_T
        curve.append(round(capital + (lots * LOT_SIZE * p1).sum(), 0))

    arr          = np.array(curve, dtype=np.float64)
    total_return = float(arr[-1] / arr[0] - 1)
    daily_ret    = np.diff(arr) / (arr[:-1] + 1e-8)
    sharpe       = float(np.mean(daily_ret) / (np.std(daily_ret) + 1e-8) * np.sqrt(252))
    return sharpe, total_return


def load_baseline_metrics() -> dict:
    path = OUTPUT_DIR / "autopsy_summary.json"
    if not path.exists():
        return {"occupancy": 0.0, "lag_days": 10, "mobility": 0.0}
    d = json.loads(path.read_text(encoding="utf-8"))
    mob_vals = [v for v in (d.get("mobility_by_regime") or {}).values() if v is not None]
    return {
        "occupancy": d.get("action_occupancy_volume", 0.0),
        "lag_days":  d.get("transition_lag_days", 10),
        "mobility":  float(np.mean(mob_vals)) if mob_vals else 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase3(model_path: str) -> dict:
    data = load_model_and_data(model_path)

    actions, patch_result = collect_actions_gamma_patched(data, SANDBOX_GAMMA)

    print("[Phase3] 計算指標...")
    labels        = compute_regime_labels(data)
    mobility      = compute_mobility(actions)
    occupancy     = compute_action_occupancy(actions)
    lag_days, _   = compute_transition_lag(actions, labels)
    mean_mobility = float(mobility.mean())

    print("[Phase3] 沙盒回測（原始交易成本）...")
    sharpe, total_return = sandbox_backtest(data, actions)

    baseline     = load_baseline_metrics()
    occ_improved = occupancy > 0.02
    lag_improved = lag_days < 5
    verdict      = "GAMMA_CONFIRMED_PRIMARY" if (occ_improved and lag_improved) else "GAMMA_NOT_PRIMARY"

    report = {
        "config": {
            "LEAKY_GAMMA":        SANDBOX_GAMMA,
            "original_gamma":     0.995,
            "LOT_SIZE":           SANDBOX_LOT_SIZE,
            "TC_RATE":            "unchanged",
            "TAX_RATE":           "unchanged",
            "patch_method":       patch_result["location"],
            "patch_found_direct": patch_result["found"],
            "patch_original_val": patch_result["original_value"],
            "note": (
                f"gamma 覆寫方式：{patch_result['location']}。"
                "若為 manual_scale，採用 logit_state 縮放近似策略。"
            ),
        },
        "metrics": {
            "action_occupancy_volume": round(occupancy,     6),
            "transition_lag_days":     lag_days,
            "mean_mobility":           round(mean_mobility, 6),
            "sharpe":                  round(sharpe,        4),
            "total_return":            round(total_return,  4),
        },
        "baseline_comparison": {
            "baseline_occupancy_volume": round(baseline["occupancy"], 6),
            "baseline_transition_lag":   baseline["lag_days"],
            "baseline_mean_mobility":    round(baseline["mobility"],  6),
            "occupancy_volume_change":   f"{(occupancy - baseline['occupancy']) * 100:+.4f}%",
            "occupancy_improved":        occ_improved,
            "lag_reduction":             f"{baseline['lag_days'] - lag_days} days",
            "lag_improved":              lag_improved,
        },
        "verdict_conditions": {
            "occupancy_above_0.02": occ_improved,
            "lag_below_5_days":     lag_improved,
            "both_required":        True,
        },
        "verdict": verdict,
        "interpretation": (
            "GAMMA_CONFIRMED_PRIMARY: 記憶慣性是主因，降低 gamma 可解除策略僵化。建議重新訓練並調低 gamma。"
            if verdict == "GAMMA_CONFIRMED_PRIMARY"
            else (
                "GAMMA_NOT_PRIMARY: 策略慣性已深度固化於訓練期的 reward 動力學中，"
                "不是推理時的記憶機制問題。"
                "執行層診斷結束。根因指向 ACTION_SMOOTH_LAMBDA 與 TC_MULTIPLIER 的訓練激勵設計。"
                "建議進行 Phase 4：reward shaping 審查。"
            )
        ),
    }

    out_path = OUTPUT_DIR / "phase3_gamma_reduced.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[Phase3] 完成！報告已儲存：{out_path}")
    print(f"  occupancy  = {occupancy:.6f}  （基準 {baseline['occupancy']:.6f}，需 > 0.02 → {occ_improved}）")
    print(f"  lag_days   = {lag_days}  （基準 {baseline['lag_days']}，需 < 5 → {lag_improved}）")
    print(f"  mobility   = {mean_mobility:.6f}  （基準 {baseline['mobility']:.6f}）")
    print(f"  Sharpe     = {sharpe:.4f}  Return = {total_return:.4f}")
    print(f"\n  判決：{verdict}")
    print(f"  {report['interpretation']}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Friction Attribution Phase 3 — Gamma Sandbox")
    parser.add_argument("--model", type=str,
                        default="storage/models/portfolio_w2_runD.pkl")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Friction Attribution — Phase 3")
    print(f"  沙盒參數：LEAKY_GAMMA={SANDBOX_GAMMA}（原值 0.995），LOT_SIZE={SANDBOX_LOT_SIZE}")
    print(f"  模型：{args.model}")
    print(f"{'='*60}\n")

    report = run_phase3(args.model)

    print(f"\n{'='*60}")
    print(f"  Phase 3 最終判決：{report['verdict']}")
    print(f"{'='*60}")