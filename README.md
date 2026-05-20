# SAC-Stock 歸因研究

針對 [SAC-Stock](https://github.com/MRSogzz/SAC-stock) 投資組合強化學習系統的完整歸因實驗紀錄。

從策略行為診斷、交易摩擦分析、Alpha 存在性驗證到幾何結構識別，歷經九個階段的實驗，最終確認策略失效的根本原因與修復方向。

> **最終結論**：Alpha 的本質是「稀疏排序型中期配置」。SAC 的連續高熵單純形策略與之存在根本性的幾何失配。

---

## 研究背景

**主系統**：[MRSogzz/SAC-stock](https://github.com/MRSogzz/SAC-stock)

**研究對象**：SAC-Stock-v7（`PortfolioActorLogitDelta` + `LogitReplayBuffer`）

**研究目的**：釐清 SAC 策略在台股投資組合管理中的失效原因，為下一代架構設計提供依據。

---

## 專案結構

```
SAC-stock-research/
├── attribution/        # 歸因實驗腳本（摩擦歸因、策略解剖、可塑性探針）
├── alpha/              # Alpha 存在性與幾何結構分析
├── validation/         # 最終主動報酬驗證
└── docs/               # 實驗文件與完整歸因矩陣
```

> `Registry.py`、`validators.py` 等診斷框架基礎設施維持在主 repo 的 `backend/diagnostics/` 下，本 repo 的腳本透過主 repo 的路徑呼叫。

---

## 實驗階段總覽

| 階段 | 主題 | 腳本位置 | 關鍵結論 |
|------|------|---------|---------|
| 第一～二階段 | 特徵與策略結構診斷 | — | 策略陷入「慣性均衡」 |
| 第三階段 | 交易摩擦歸因 | `attribution/friction_attribution_phase1~4.py` | 所有外部枷鎖排除 |
| 第四階段 | 可塑性探針 | `attribution/probe_plasticity.py` | **RIGID_ATTRACTOR** |
| 第五階段 | 策略解剖 | `attribution/policy_autopsy.py` | Critic 梯度坍塌至低維流形 |
| 第六～七階段 | 梯度通道與訊號鏈 | — | `EAR ≈ 0`，`MI_proxy = 0.0006` |
| 第八階段 | Alpha 存在性審計 | `alpha/alpha_existence_audit.py` | **ALPHA_EXISTS**：60 日 IC = 0.16 |
| 第九階段 | Alpha 幾何識別 | `alpha/alpha_geometry_identification.py` | **ALPHA_IS_SPARSE_RANKING** |

完整實驗矩陣請見 [docs/SAC_Stock_v7_Attribution.md](docs/SAC_Stock_v7_Attribution.md)。

---

## 環境需求

本研究腳本依賴主系統的模組，需先 clone 主 repo 並安裝相依套件：

```bash
# 1. clone 主系統
git clone https://github.com/MRSogzz/SAC-stock.git

# 2. clone 本研究 repo，放在同一層目錄
git clone https://github.com/MRSogzz/SAC-stock-research.git
```

目錄結構應如下：

```
work/python/
├── SAC-stock/           # 主系統
└── SAC-stock-research/  # 本研究 repo
```

安裝相依套件：

```bash
cd SAC-stock/backend
pip install -r requirements.txt
```

---

## 執行方式

所有腳本須在主系統的 `backend/` 目錄下執行：

```bash
cd D:/work/python/SAC-stock/backend

# Alpha 存在性審計
python ../../SAC-stock-research/alpha/alpha_existence_audit.py

# 摩擦歸因第一階段
python ../../SAC-stock-research/attribution/friction_attribution_phase1.py

# 最終主動報酬驗證
python ../../SAC-stock-research/validation/final_active_return_validation.py
```

輸出圖表與 JSON 報告產生於 `backend/diagnostics/output/`。

---

## 關鍵數據

### Alpha 幾何識別（第九階段）

| 組合 | Sharpe | 年化報酬 | 最大回撤 | 換手率 |
|------|--------|----------|----------|--------|
| 黃金基準 SAC | 1.94 | — | — | — |
| h60_k5（最佳） | 3.36 | 1.34 | -0.10 | 0.016 |
| h60_k1（最差） | -0.39 | -0.23 | -0.20 | 0.032 |
| h60_k10（等權） | 2.91 | 0.73 | -0.10 | 0.0 |

### IC 衰減曲線

| Horizon | Mean IC | ICIR | 方向 |
|---------|---------|------|------|
| 1d | -0.033 | -0.089 | 負 |
| 5d | -0.011 | -0.027 | 接近零 |
| 10d | +0.051 | +0.128 | 開始轉正 |
| 60d | +0.084 | +0.227 | 最強 |

---

## 注意事項

- 本研究之結果**僅供學術研究與參考**，不構成任何投資建議
- 所有實驗均基於歷史資料回測，不代表未來實際績效
- 腳本執行需要已訓練完成的模型檔案（`.pkl`），請先完成主系統的訓練流程