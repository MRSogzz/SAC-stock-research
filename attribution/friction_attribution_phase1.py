"""
diagnostics/friction_attribution_phase1.py
===========================================
Phase 1 沙盒測試：LOT_SIZE = 1（完全開放零股）

驗證「離散交易約束是否為策略慣性的主犯」。
除 LOT_SIZE 外，所有參數（TC_MULTIPLIER、gamma、reward）完全鎖定不變。

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.friction_attribution_phase1
    python -m diagnostics.friction_attribution_phase1 --model storage/models/portfolio_w2_runD.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))

# autopsy 工具函數直接複用，不重複實作
from diagnostics.policy_autopsy import (
    load_model_and_data,
    compute_regime_labels,
    compute_entropy,
    compute_mobility,
    compute_action_occupancy,
    compute_transition_lag,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 沙盒推理：LOT_SIZE = 1
# ═══════════════════════════════════════════════════════════════════════════════

SANDBOX_LOT_SIZE = 1   # 唯一被修改的參數


def collect_actions_sandbox(data: dict) -> np.ndarray:
    """
    與 policy_autopsy.collect_actions 完全相同的推理邏輯，
    唯一差異：LOT_SIZE 強制為 1（沙盒參數）。

    注意：Actor 本身輸出的是連續權重向量（0~1），
    LOT_SIZE 影響的是「觀測空間」中 lot_val 的計算方式。
    沙盒中 lot_val 以股數（而非張數）為單位，
    讓持倉向量能更精細地反映 Actor 意圖。
    """
    import torch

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

    # 沙盒：LOT_SIZE = 1（覆蓋 trading_config，僅在此函數作用域內生效）
    LOT_SIZE = SANDBOX_LOT_SIZE

    actions     = []
    logit_state = torch.zeros(1, n_actions, dtype=torch.float32, device=device)
    lots_held   = np.zeros(n_stocks, dtype=np.int64)   # 此時「lots」= 股數

    print(f"[Phase1] 沙盒推理（LOT_SIZE={LOT_SIZE}），共 {len(val_idx)} 步...")
    actor.eval()
    with torch.no_grad():
        for t in val_idx:
            raw_vecs = [feat_dfs[sid].iloc[t].values for sid in observable_ids]
            raw_vecs = [v[:n_feat] for v in raw_vecs]
            feat_vec = np.concatenate(raw_vecs).astype(np.float32)
            feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=10.0, neginf=-10.0)

            prices_T = np.array([prices_dict[sid][t] for sid in tradeable_ids], dtype=np.float64)

            # 沙盒：lot_val = 股數 × 單價（不乘以 1000）
            lot_val = lots_held * LOT_SIZE * prices_T
            total   = lot_val.sum() + 1_000_000

            obs = np.concatenate([
                feat_vec,
                lot_val / (total + 1e-8),
                np.zeros(n_stocks),
                [1_000_000 / (total + 1e-8)],
            ]).astype(np.float32)

            import torch as _torch
            s = _torch.FloatTensor(obs).unsqueeze(0).to(device)
            w, logit_state, _ = actor.sample(s, logit_state=logit_state)
            weights = w.squeeze(0).cpu().numpy()[:n_stocks]
            actions.append(weights.copy())

            # 沙盒持倉更新：target = 資金 × 權重 / 單價（任意股數，不取整到千股）
            target_shares = (total * weights / (prices_T + 1e-8)).astype(np.int64)
            lots_held     = target_shares   # LOT_SIZE=1 時直接等於股數

    actions = np.array(actions, dtype=np.float64)
    print(f"[Phase1] 沙盒動作矩陣：{actions.shape}")
    return actions


# ═══════════════════════════════════════════════════════════════════════════════
# 載入基準結果（從 autopsy_summary.json 讀取，不重新跑）
# ═══════════════════════════════════════════════════════════════════════════════

def load_baseline_metrics() -> dict | None:
    path = OUTPUT_DIR / "autopsy_summary.json"
    if not path.exists():
        print("[Phase1] 未找到 autopsy_summary.json，將重新計算基準指標...")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "occupancy":   data.get("action_occupancy_volume", 0.0),
        "lag_days":    data.get("transition_lag_days", 10),
        "mobility":    sum(
            v for v in (data.get("mobility_by_regime") or {}).values() if v is not None
        ) / max(len([v for v in (data.get("mobility_by_regime") or {}).values() if v is not None]), 1),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase1(model_path: str) -> dict:
    # 載入資料（與 autopsy 完全相同流程）
    data    = load_model_and_data(model_path)
    val_idx = data["val_idx"]
    dates   = data["dates"]

    # 沙盒推理
    actions_sandbox = collect_actions_sandbox(data)

    # 計算指標（與 autopsy 完全相同方法）
    print("[Phase1] 計算沙盒指標...")
    labels    = compute_regime_labels(data)
    mobility  = compute_mobility(actions_sandbox)
    occupancy = compute_action_occupancy(actions_sandbox)
    lag_days, _ = compute_transition_lag(actions_sandbox, labels)
    mean_mobility = float(mobility.mean())

    # 回測（沙盒，LOT_SIZE=1）
    print("[Phase1] 沙盒回測（LOT_SIZE=1）...")
    sharpe, total_return = _sandbox_backtest(data, actions_sandbox)

    # 讀取基準值
    baseline = load_baseline_metrics()
    if baseline is None:
        # fallback：用 autopsy 的已知結果（從先前的執行）
        baseline = {"occupancy": 0.0, "lag_days": 10, "mobility": 0.0}

    # 判決邏輯
    occ_improved = occupancy > 0.02
    lag_improved = lag_days < 5

    if occ_improved and lag_improved:
        verdict = "LOT_SIZE_CONFIRMED_PRIMARY"
    else:
        verdict = "LOT_SIZE_NOT_PRIMARY"

    # 組裝報告
    report = {
        "config": {
            "LOT_SIZE":        SANDBOX_LOT_SIZE,
            "TC_MULTIPLIER":   "unchanged",
            "gamma":           "unchanged",
            "reward":          "unchanged",
            "note":            "除 LOT_SIZE 外所有參數與黃金基準完全一致",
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
    }

    out_path = OUTPUT_DIR / "phase1_lot_unlock.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[Phase1] 完成！報告已儲存：{out_path}")
    print(f"  沙盒 occupancy  = {occupancy:.6f}  （基準 {baseline['occupancy']:.6f}，需 > 0.02 → {occ_improved}）")
    print(f"  沙盒 lag_days   = {lag_days}  （基準 {baseline['lag_days']}，需 < 5 → {lag_improved}）")
    print(f"  沙盒 mobility   = {mean_mobility:.6f}  （基準 {baseline['mobility']:.6f}）")
    print(f"  沙盒 Sharpe     = {sharpe:.4f}")
    print(f"  沙盒 Return     = {total_return:.4f}")
    print(f"\n  判決：{verdict}")

    return report


def _sandbox_backtest(data: dict, actions: np.ndarray) -> tuple[float, float]:
    """
    簡易沙盒回測（LOT_SIZE=1），計算 Sharpe 和總報酬。
    交易成本保持與原始設定相同（BROKER_FEE / SECURITY_TAX）。
    """
    import math
    from configs.trading_config import BROKER_FEE, SECURITY_TAX, MIN_FEE_LOT

    LOT_SIZE  = SANDBOX_LOT_SIZE
    prices_dict   = data["prices_dict"]
    tradeable_ids = data["tradeable_ids"]
    val_idx       = data["val_idx"]
    n_stocks      = len(tradeable_ids)

    def _fee(a): return float(max(math.ceil(a * BROKER_FEE), MIN_FEE_LOT))
    def _tax(a): return float(math.ceil(a * SECURITY_TAX))

    capital   = 1_000_000.0
    shares    = np.zeros(n_stocks, dtype=np.int64)   # 股數（LOT_SIZE=1）
    curve     = [capital]

    for k, t in enumerate(val_idx):
        weights  = actions[k]
        prices_T = np.array([prices_dict[sid][t] for sid in tradeable_ids], dtype=np.float64)
        total    = capital + (shares * LOT_SIZE * prices_T).sum()
        target   = (total * weights / (prices_T + 1e-8) // LOT_SIZE).astype(np.int64)

        # 賣出
        for j in range(n_stocks):
            sell = max(0, int(shares[j]) - int(target[j]))
            if sell > 0:
                gross    = sell * LOT_SIZE * float(prices_T[j])
                capital += gross - _fee(gross) - _tax(gross)
                shares[j] -= sell

        # 買入
        for j in range(n_stocks):
            buy = max(0, int(target[j]) - int(shares[j]))
            if buy > 0:
                price  = float(prices_T[j])
                afford = int(capital // (LOT_SIZE * price + _fee(LOT_SIZE * price)))
                buy    = min(buy, afford)
                if buy > 0:
                    gross    = buy * LOT_SIZE * price
                    capital -= gross + _fee(gross)
                    shares[j] += buy

        if int(t) + 1 < len(prices_dict[tradeable_ids[0]]):
            p1 = np.array([prices_dict[sid][int(t) + 1] for sid in tradeable_ids])
        else:
            p1 = prices_T
        curve.append(round(capital + (shares * LOT_SIZE * p1).sum(), 0))

    arr          = np.array(curve, dtype=np.float64)
    total_return = float(arr[-1] / arr[0] - 1)
    daily_ret    = np.diff(arr) / (arr[:-1] + 1e-8)
    sharpe       = float(np.mean(daily_ret) / (np.std(daily_ret) + 1e-8) * np.sqrt(252))

    return sharpe, total_return


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Friction Attribution Phase 1 — LOT_SIZE Sandbox")
    parser.add_argument("--model", type=str,
                        default="storage/models/portfolio_w2_runD.pkl",
                        help="模型 .pkl 路徑")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Friction Attribution — Phase 1")
    print(f"  沙盒參數：LOT_SIZE = {SANDBOX_LOT_SIZE}（原值 1000）")
    print(f"  模型：{args.model}")
    print(f"{'='*60}\n")

    report = run_phase1(args.model)

    print(f"\n{'='*60}")
    print(f"  Phase 1 最終判決：{report['verdict']}")
    if report["verdict"] == "LOT_SIZE_CONFIRMED_PRIMARY":
        print("  → LOT_SIZE 是策略慣性的主犯，建議進入 Phase 2")
    else:
        print("  → LOT_SIZE 不是主因，慣性源於其他機制（換倉懲罰 / reward 設計）")
    print(f"{'='*60}")