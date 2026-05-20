"""
diagnostics/friction_attribution_phase2.py
===========================================
Phase 2 沙盒測試：交易成本歸零（TC_RATE = 0, TAX_RATE = 0）

驗證「交易摩擦成本是否為策略慣性的主犯或放大器」。
LOT_SIZE 恢復原值 1000，其他參數全部鎖定不變。

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.friction_attribution_phase2
    python -m diagnostics.friction_attribution_phase2 --model storage/models/portfolio_w2_runD.pkl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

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
    collect_actions,          # Actor 推理邏輯完全相同，無需修改
)


# ═══════════════════════════════════════════════════════════════════════════════
# 沙盒參數（唯一被修改的部分）
# ═══════════════════════════════════════════════════════════════════════════════

SANDBOX_TC_RATE  = 0.0   # 手續費歸零（原值 0.001425）
SANDBOX_TAX_RATE = 0.0   # 證券交易稅歸零（原值 0.003）
SANDBOX_LOT_SIZE = 1000  # 恢復原值


# ═══════════════════════════════════════════════════════════════════════════════
# 說明：為什麼 Actor 推理不需要修改？
# ═══════════════════════════════════════════════════════════════════════════════
#
# Phase 2 的關鍵洞察：
#   Actor 的輸出（連續權重向量）本身不受交易成本影響，
#   因為推理時不執行實際交易，只是前向傳播計算權重。
#
#   交易成本影響的是「訓練期間的 reward 訊號」，
#   而不是推理期間的 observation 建構。
#
#   因此，collect_actions 完全複用 autopsy 的實作。
#   沙盒的差異只體現在「回測計算」時手續費 = 0。
#
#   這也意味著：若 Phase 2 的 occupancy 和 lag 與 Phase 1 完全相同，
#   可以確認策略慣性是在「訓練期間學會的行為」，
#   而非「推理期間被成本壓制的行為」。
#   → 問題根源在 reward 設計，而非環境約束。
#
# ═══════════════════════════════════════════════════════════════════════════════


def sandbox_backtest_no_tc(data: dict, actions: np.ndarray) -> tuple[float, float]:
    """
    沙盒回測：手續費 = 0，稅金 = 0，LOT_SIZE = 1000（原值）。
    """
    import math

    LOT_SIZE      = SANDBOX_LOT_SIZE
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

        # 賣出（手續費 = 0，稅金 = 0）
        for j in range(n_stocks):
            sell = max(0, int(lots[j]) - int(target[j]))
            if sell > 0:
                capital += sell * LOT_SIZE * float(prices_T[j])   # 無成本
                lots[j] -= sell

        # 買入（手續費 = 0）
        for j in range(n_stocks):
            buy = max(0, int(target[j]) - int(lots[j]))
            if buy > 0:
                price  = float(prices_T[j])
                afford = int(capital // (LOT_SIZE * price))        # 無成本，直接整除
                buy    = min(buy, afford)
                if buy > 0:
                    capital -= buy * LOT_SIZE * price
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
        print("[Phase2] 未找到 autopsy_summary.json，使用 Phase 1 已知結果作為基準")
        return {"occupancy": 0.0, "lag_days": 10, "mobility": 0.0}

    d = json.loads(path.read_text(encoding="utf-8"))
    mob_vals = [v for v in (d.get("mobility_by_regime") or {}).values() if v is not None]
    return {
        "occupancy": d.get("action_occupancy_volume", 0.0),
        "lag_days":  d.get("transition_lag_days", 10),
        "mobility":  float(np.mean(mob_vals)) if mob_vals else 0.0,
    }


def run_phase2(model_path: str) -> dict:
    # 載入資料（與 Phase 1 / autopsy 完全相同）
    data = load_model_and_data(model_path)

    # Actor 推理：完全複用 autopsy 的 collect_actions（不修改）
    print("[Phase2] Actor 推理（推理邏輯與基準完全相同）...")
    actions = collect_actions(data)

    # 計算指標（與 autopsy 完全相同方法）
    print("[Phase2] 計算指標...")
    labels        = compute_regime_labels(data)
    mobility      = compute_mobility(actions)
    occupancy     = compute_action_occupancy(actions)
    lag_days, _   = compute_transition_lag(actions, labels)
    mean_mobility = float(mobility.mean())

    # 沙盒回測（TC = 0）
    print("[Phase2] 沙盒回測（手續費=0，稅金=0）...")
    sharpe, total_return = sandbox_backtest_no_tc(data, actions)

    # 基準
    baseline = load_baseline_metrics()

    # 判決
    occ_improved = occupancy > 0.02
    lag_improved = lag_days < 5
    verdict = "TC_CONFIRMED_PRIMARY" if (occ_improved and lag_improved) else "TC_NOT_PRIMARY"

    report = {
        "config": {
            "LOT_SIZE":      SANDBOX_LOT_SIZE,
            "TC_RATE":       SANDBOX_TC_RATE,
            "TAX_RATE":      SANDBOX_TAX_RATE,
            "gamma":         "unchanged",
            "note": (
                "Actor 推理邏輯與基準完全相同（交易成本不影響 Actor 前向傳播）。"
                "TC=0 只影響回測結算，不影響 occupancy/lag 計算。"
                "若兩指標仍與基準相同，確認慣性源於訓練期 reward 設計。"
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
            "TC_CONFIRMED_PRIMARY: 交易成本是主因，降低成本可解除慣性。" if verdict == "TC_CONFIRMED_PRIMARY"
            else (
                "TC_NOT_PRIMARY: 慣性在訓練期間已固化進策略權重，"
                "不是推理時的環境約束問題。"
                "建議進入 Phase 3：檢查 reward 設計（ACTION_SMOOTH_LAMBDA / TC_MULTIPLIER）。"
            )
        ),
    }

    out_path = OUTPUT_DIR / "phase2_tc_zero.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[Phase2] 完成！報告已儲存：{out_path}")
    print(f"  occupancy  = {occupancy:.6f}  （基準 {baseline['occupancy']:.6f}，需 > 0.02 → {occ_improved}）")
    print(f"  lag_days   = {lag_days}  （基準 {baseline['lag_days']}，需 < 5 → {lag_improved}）")
    print(f"  mobility   = {mean_mobility:.6f}  （基準 {baseline['mobility']:.6f}）")
    print(f"  Sharpe(TC=0) = {sharpe:.4f}  Return(TC=0) = {total_return:.4f}")
    print(f"\n  判決：{verdict}")
    print(f"  {report['interpretation']}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Friction Attribution Phase 2 — TC=0 Sandbox")
    parser.add_argument("--model", type=str,
                        default="storage/models/portfolio_w2_runD.pkl")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Friction Attribution — Phase 2")
    print(f"  沙盒參數：TC_RATE=0, TAX_RATE=0, LOT_SIZE={SANDBOX_LOT_SIZE}（原值）")
    print(f"  模型：{args.model}")
    print(f"{'='*60}\n")

    report = run_phase2(args.model)

    print(f"\n{'='*60}")
    print(f"  Phase 2 最終判決：{report['verdict']}")
    print(f"{'='*60}")