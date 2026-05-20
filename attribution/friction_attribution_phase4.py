"""
diagnostics/friction_attribution_phase4.py
===========================================
Phase 4：獎勵函數歸因分析

驗證 ACTION_SMOOTH_LAMBDA 與 TC_MULTIPLIER 是否為策略慣性的根源。
這是靜態分析（不需要推理），直接量化懲罰項對獎勵的影響量級。

執行方式（在 backend/ 目錄下）：
    python -m diagnostics.friction_attribution_phase4
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR  = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BACKEND_DIR))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 讀取配置
# ═══════════════════════════════════════════════════════════════════════════════

def load_config() -> dict:
    from configs.trading_config import (
        ACTION_SMOOTH_LAMBDA, TC_MULTIPLIER,
        BROKER_FEE, SECURITY_TAX, LOT_SIZE,
        RISK_FREE_DAILY, SAC_GAMMA,
    )
    return {
        "ACTION_SMOOTH_LAMBDA": ACTION_SMOOTH_LAMBDA,
        "TC_MULTIPLIER":        TC_MULTIPLIER,
        "BROKER_FEE":           BROKER_FEE,
        "SECURITY_TAX":         SECURITY_TAX,
        "LOT_SIZE":             LOT_SIZE,
        "RISK_FREE_DAILY":      RISK_FREE_DAILY,
        "SAC_GAMMA":            SAC_GAMMA,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. 載入驗證集資料（計算真實市場報酬量級）
# ═══════════════════════════════════════════════════════════════════════════════

def load_market_stats() -> dict:
    """
    從驗證集實際價格序列，計算：
    - 日報酬均值與標準差（代表市場給出的自然獎勵量級）
    - 單張交易成本佔資金比例
    """
    from diagnostics.policy_autopsy import load_model_and_data
    from configs.trading_config import TRADEABLE_STOCKS, LOT_SIZE

    print("[Phase4] 載入市場資料，計算獎勵量級...")
    data = load_model_and_data("storage/models/portfolio_w2_runD.pkl")

    prices_dict   = data["prices_dict"]
    val_idx       = data["val_idx"]
    tradeable_ids = data["tradeable_ids"]

    # 計算每日截面報酬統計（等權重）
    daily_rets = []
    for k in range(len(val_idx) - 1):
        t  = int(val_idx[k])
        t1 = int(val_idx[k + 1])
        ret = np.mean([
            prices_dict[sid][t1] / (prices_dict[sid][t] + 1e-8) - 1
            for sid in tradeable_ids
            if t < len(prices_dict[sid]) and t1 < len(prices_dict[sid])
        ])
        daily_rets.append(ret)

    daily_rets = np.array(daily_rets)

    # 單張買賣成本（以台積電為例，價格約 800 元）
    sample_price = 800.0
    from configs.trading_config import BROKER_FEE, SECURITY_TAX, MIN_FEE_LOT
    import math
    buy_cost  = max(math.ceil(sample_price * LOT_SIZE * BROKER_FEE), MIN_FEE_LOT)
    sell_cost = max(math.ceil(sample_price * LOT_SIZE * BROKER_FEE), MIN_FEE_LOT) \
              + math.ceil(sample_price * LOT_SIZE * SECURITY_TAX)
    round_trip_cost = buy_cost + sell_cost
    capital_ref     = 1_000_000.0
    tc_ratio        = round_trip_cost / capital_ref

    return {
        "daily_ret_mean":    float(np.mean(daily_rets)),
        "daily_ret_std":     float(np.std(daily_rets)),
        "daily_ret_abs_mean":float(np.mean(np.abs(daily_rets))),
        "n_val_days":        len(val_idx),
        "sample_price":      sample_price,
        "round_trip_cost":   round_trip_cost,
        "tc_ratio_per_trade":tc_ratio,
        "capital_ref":       capital_ref,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. 核心分析：量化各懲罰項的量級
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_reward_components(cfg: dict, mkt: dict) -> dict:
    """
    計算每一步獎勵的各組成部分量級，並比較相對大小。

    獎勵函數結構（推測）：
        r = port_ret - risk_free - TC_MULTIPLIER * transaction_cost
            - ACTION_SMOOTH_LAMBDA * ||a_t - a_{t-1}||²

    量級比較：
        A. 市場報酬項：E[|port_ret - risk_free|] ≈ daily_ret_abs_mean
        B. 交易成本項：TC_MULTIPLIER × tc_ratio（每次換倉觸發）
        C. 動作平滑項：ACTION_SMOOTH_LAMBDA × E[||Δa||²]
    """
    lam  = cfg["ACTION_SMOOTH_LAMBDA"]
    tcm  = cfg["TC_MULTIPLIER"]
    rfd  = cfg["RISK_FREE_DAILY"]

    # A. 市場報酬量級（扣除無風險利率後）
    market_signal = mkt["daily_ret_abs_mean"]
    excess_signal = abs(mkt["daily_ret_mean"] - rfd)

    # B. 交易成本懲罰量級
    #    假設每次換倉約 20% 的資金移動（moderate rebalance）
    ASSUMED_TURNOVER = 0.20
    tc_cost_per_step = tcm * mkt["tc_ratio_per_trade"] * ASSUMED_TURNOVER
    #    若完全不動（turnover=0），tc 懲罰 = 0
    tc_cost_zero_action = 0.0

    # C. 動作平滑懲罰量級
    #    ||Δa||² 的期望值：
    #    - 若策略從隨機初始化開始，典型 ||Δa|| ≈ 0.1~0.3（9支股票等權下）
    #    - 但在均衡持倉下 ||Δa|| ≈ 0.01~0.05
    ASSUMED_DELTA_A_NORM_HIGH = 0.20   # 主動換倉時
    ASSUMED_DELTA_A_NORM_LOW  = 0.02   # 微幅調整時
    ASSUMED_DELTA_A_NORM_ZERO = 0.0    # 完全不動時

    smooth_penalty_high = lam * (ASSUMED_DELTA_A_NORM_HIGH ** 2)
    smooth_penalty_low  = lam * (ASSUMED_DELTA_A_NORM_LOW  ** 2)
    smooth_penalty_zero = lam * (ASSUMED_DELTA_A_NORM_ZERO ** 2)

    # D. 比率分析（懲罰 / 市場信號）
    ratio_tc_to_signal     = tc_cost_per_step / (market_signal + 1e-10)
    ratio_smooth_high_to_signal = smooth_penalty_high / (market_signal + 1e-10)
    ratio_smooth_low_to_signal  = smooth_penalty_low  / (market_signal + 1e-10)

    # E. 「不動」的獎勵優勢
    #    不動時：tc=0，smooth=0
    #    主動換倉時：tc=tc_cost，smooth=smooth_high
    #    策略選擇「不動」的優勢 = 懲罰避免量 vs 市場信號
    inaction_advantage = (tc_cost_per_step + smooth_penalty_high) - (tc_cost_zero_action + smooth_penalty_zero)
    inaction_ratio     = inaction_advantage / (market_signal + 1e-10)

    # F. 判斷主因
    #    若 smooth_penalty_high > market_signal × 0.5：換倉懲罰過重
    #    若 tc_cost_per_step   > market_signal × 0.3：成本懲罰過重
    smooth_dominant = smooth_penalty_high > market_signal * 0.5
    tc_dominant     = tc_cost_per_step    > market_signal * 0.3
    inaction_rational = inaction_ratio > 0.5   # 不動的好處超過市場信號的 50%

    if smooth_dominant and inaction_ratio > 0.5:
        dominant_term = "ACTION_SMOOTH_LAMBDA"
    elif tc_dominant and not smooth_dominant:
        dominant_term = "TC_MULTIPLIER"
    elif smooth_dominant and tc_dominant:
        dominant_term = "BOTH"
    else:
        dominant_term = "NEITHER"

    return {
        "reward_components": {
            "market_signal_abs_mean": round(market_signal, 6),
            "excess_return_mean":     round(excess_signal, 6),
            "risk_free_daily":        round(rfd, 6),
        },
        "tc_penalty": {
            "TC_MULTIPLIER":           tcm,
            "tc_ratio_per_trade":      round(mkt["tc_ratio_per_trade"], 6),
            "assumed_turnover":        ASSUMED_TURNOVER,
            "tc_cost_per_step":        round(tc_cost_per_step, 6),
            "ratio_to_market_signal":  round(ratio_tc_to_signal, 4),
            "tc_dominant":             tc_dominant,
        },
        "smooth_penalty": {
            "ACTION_SMOOTH_LAMBDA":           lam,
            "assumed_delta_a_high":           ASSUMED_DELTA_A_NORM_HIGH,
            "assumed_delta_a_low":            ASSUMED_DELTA_A_NORM_LOW,
            "smooth_penalty_active_trade":    round(smooth_penalty_high, 6),
            "smooth_penalty_minor_adjust":    round(smooth_penalty_low,  6),
            "smooth_penalty_no_trade":        smooth_penalty_zero,
            "ratio_active_to_market_signal":  round(ratio_smooth_high_to_signal, 4),
            "ratio_minor_to_market_signal":   round(ratio_smooth_low_to_signal,  4),
            "smooth_dominant":                smooth_dominant,
        },
        "inaction_analysis": {
            "inaction_advantage_per_step":  round(inaction_advantage, 6),
            "inaction_ratio_to_signal":     round(inaction_ratio, 4),
            "rational_to_freeze":           inaction_rational,
            "interpretation": (
                f"每步主動換倉的總懲罰（TC+Smooth）比不動多 {inaction_advantage:.6f}，"
                f"相當於市場信號的 {inaction_ratio:.1%}。"
                f"{'策略凍結是理性的 Nash 均衡。' if inaction_rational else '懲罰量級尚在合理範圍。'}"
            ),
        },
        "dominant_term": dominant_term,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 建議沙盒實驗設計
# ═══════════════════════════════════════════════════════════════════════════════

def generate_sandbox_recommendation(cfg: dict, analysis: dict) -> dict:
    lam = cfg["ACTION_SMOOTH_LAMBDA"]
    tcm = cfg["TC_MULTIPLIER"]
    dom = analysis["dominant_term"]

    experiments = []

    if dom in ("ACTION_SMOOTH_LAMBDA", "BOTH"):
        experiments.append({
            "name":        "exp_A_remove_smooth",
            "description": "完全移除換倉平滑懲罰",
            "changes":     {"ACTION_SMOOTH_LAMBDA": 0.0},
            "expected":    "mobility 顯著回升，occupancy > 0.02",
            "episodes":    15,
            "priority":    1,
        })
        experiments.append({
            "name":        "exp_B_reduce_smooth_10x",
            "description": f"將 ACTION_SMOOTH_LAMBDA 降低 10 倍（{lam} → {lam/10:.4f}）",
            "changes":     {"ACTION_SMOOTH_LAMBDA": lam / 10},
            "expected":    "mobility 部分回升",
            "episodes":    15,
            "priority":    2,
        })

    if dom in ("TC_MULTIPLIER", "BOTH"):
        experiments.append({
            "name":        "exp_C_reduce_tc_multiplier",
            "description": f"將 TC_MULTIPLIER 降低至 0.1（原值 {tcm}）",
            "changes":     {"TC_MULTIPLIER": 0.1},
            "expected":    "mobility 微幅回升，但效果有限",
            "episodes":    15,
            "priority":    3,
        })

    if dom == "NEITHER":
        experiments.append({
            "name":        "exp_D_combined_relax",
            "description": "同時放寬 ACTION_SMOOTH_LAMBDA 和 TC_MULTIPLIER",
            "changes":     {"ACTION_SMOOTH_LAMBDA": 0.0, "TC_MULTIPLIER": 0.1},
            "expected":    "若仍無改善，根因在 reward 結構或訓練資料分佈",
            "episodes":    20,
            "priority":    1,
        })

    return {
        "recommended_experiments": experiments,
        "execution_note": (
            "每個實驗：載入黃金基準模型權重，在驗證集上繼續訓練 10-20 episodes，"
            "完成後執行 policy_autopsy.py 觀察 occupancy 和 mobility 變化。"
            "不需要從頭訓練，使用 fine-tune 模式。"
        ),
        "success_criterion": "action_occupancy_volume > 0.02 且 mean_mobility > 0.01",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. 判決
# ═══════════════════════════════════════════════════════════════════════════════

def determine_verdict(analysis: dict) -> tuple[str, str]:
    dom   = analysis["dominant_term"]
    ratio = analysis["inaction_analysis"]["inaction_ratio_to_signal"]
    smooth_ratio = analysis["smooth_penalty"]["ratio_active_to_market_signal"]

    if dom == "ACTION_SMOOTH_LAMBDA" and ratio > 0.5:
        verdict = "REWARD_SMOOTHING_CONFIRMED_PRIMARY"
        reason  = (
            f"ACTION_SMOOTH_LAMBDA={analysis['smooth_penalty']['ACTION_SMOOTH_LAMBDA']} "
            f"導致主動換倉的懲罰量級達市場信號的 {smooth_ratio:.0%}，"
            f"不動的總優勢為市場信號的 {ratio:.0%}。策略凍結是 Nash 均衡。"
        )
    elif dom == "BOTH":
        verdict = "REWARD_SMOOTHING_CONFIRMED_PRIMARY"
        reason  = f"ACTION_SMOOTH_LAMBDA 與 TC_MULTIPLIER 共同壓制換倉激勵，不動優勢比 {ratio:.0%}。"
    elif dom == "TC_MULTIPLIER":
        verdict = "REWARD_TC_SUSPECTED_PRIMARY"
        reason  = f"TC_MULTIPLIER 是主要壓制因子，ACTION_SMOOTH_LAMBDA 量級相對較小。"
    else:
        verdict = "REWARD_DESIGN_INCONCLUSIVE"
        reason  = f"懲罰量級相對市場信號尚在合理範圍（不動優勢比 {ratio:.0%}），慣性可能源於更深層的訓練動力學問題。"

    return verdict, reason


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase4() -> dict:
    cfg = load_config()
    print(f"[Phase4] 配置：ACTION_SMOOTH_LAMBDA={cfg['ACTION_SMOOTH_LAMBDA']}, "
          f"TC_MULTIPLIER={cfg['TC_MULTIPLIER']}")

    mkt      = load_market_stats()
    analysis = analyze_reward_components(cfg, mkt)
    sandbox  = generate_sandbox_recommendation(cfg, analysis)
    verdict, reason = determine_verdict(analysis)

    # 從 autopsy 讀取實際 mobility 數值
    autopsy_path = OUTPUT_DIR / "autopsy_summary.json"
    actual_mobility = None
    actual_occupancy = None
    if autopsy_path.exists():
        ap = json.loads(autopsy_path.read_text(encoding="utf-8"))
        mob_vals = [v for v in (ap.get("mobility_by_regime") or {}).values() if v is not None]
        actual_mobility  = round(float(np.mean(mob_vals)), 6) if mob_vals else None
        actual_occupancy = ap.get("action_occupancy_volume")

    report = {
        "config": {
            "ACTION_SMOOTH_LAMBDA": cfg["ACTION_SMOOTH_LAMBDA"],
            "TC_MULTIPLIER":        cfg["TC_MULTIPLIER"],
            "BROKER_FEE":           cfg["BROKER_FEE"],
            "SECURITY_TAX":         cfg["SECURITY_TAX"],
            "LOT_SIZE":             cfg["LOT_SIZE"],
            "RISK_FREE_DAILY":      cfg["RISK_FREE_DAILY"],
        },
        "observed_behavior": {
            "actual_occupancy":     actual_occupancy,
            "actual_mean_mobility": actual_mobility,
            "note": "來自 policy_autopsy.py 的實測數值",
        },
        "analysis": analysis,
        "sandbox_recommendation": sandbox,
        "verdict": verdict,
        "verdict_reason": reason,
        "phase_summary": {
            "phase1_lot_size":   "LOT_SIZE_NOT_PRIMARY",
            "phase2_tc_zero":    "TC_NOT_PRIMARY（推理層面；訓練層面待 Phase 4 確認）",
            "phase3_gamma":      "GAMMA_NOT_PRIMARY",
            "phase4_reward":     verdict,
            "conclusion": (
                "策略慣性的根源已定位至訓練期 reward 設計。"
                "建議優先執行 exp_A（ACTION_SMOOTH_LAMBDA=0）的 fine-tune 沙盒實驗，"
                "確認 mobility 是否恢復。"
            ) if "CONFIRMED" in verdict else (
                "執行層診斷未能確認單一根因。建議進行 reward 結構全面審查。"
            ),
        },
    }

    out_path = OUTPUT_DIR / "phase4_reward_attribution.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[Phase4] 完成！報告已儲存：{out_path}")
    print(f"\n  ── 量級分析摘要 ──")
    print(f"  市場信號（日絕對報酬均值）      = {mkt['daily_ret_abs_mean']:.6f}")
    print(f"  ACTION_SMOOTH_LAMBDA 主動換倉懲罰 = {analysis['smooth_penalty']['smooth_penalty_active_trade']:.6f}"
          f"  （市場信號的 {analysis['smooth_penalty']['ratio_active_to_market_signal']:.0%}）")
    print(f"  TC_MULTIPLIER 換倉成本            = {analysis['tc_penalty']['tc_cost_per_step']:.6f}"
          f"  （市場信號的 {analysis['tc_penalty']['ratio_to_market_signal']:.0%}）")
    print(f"  不動的總優勢                      = {analysis['inaction_analysis']['inaction_advantage_per_step']:.6f}"
          f"  （市場信號的 {analysis['inaction_analysis']['inaction_ratio_to_signal']:.0%}）")
    print(f"  主因：{analysis['dominant_term']}")
    print(f"\n  判決：{verdict}")
    print(f"  {reason}")

    return report


if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  Friction Attribution — Phase 4")
    print(f"  獎勵函數歸因分析（靜態分析，無需推理）")
    print(f"{'='*60}\n")

    report = run_phase4()

    print(f"\n{'='*60}")
    print(f"  Phase 4 最終判決：{report['verdict']}")
    print(f"{'='*60}")