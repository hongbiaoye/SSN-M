# CSA 晋升标准（讨论稿 · 未批准）

> 本文仅供讨论，**不是**已批准的训练 / Test 门槛。

## 主目标（Test982，一次性盲评申请后）

| 指标 | Method v1.0 | 建议 |
|------|------------:|------|
| CIDEr | 43.5 | **≥ 45.5** 且配对 Bootstrap 95% CI 下界 **> 0** |
| Bleu-1 | 56.4 | ≥ 基线 |
| Bleu-4 | 14.7 | 不明显下降（建议 Δ ≥ −1.0 pp 绝对，再议） |
| METEOR | 16.8 | ≥ 基线 |
| SPICE | 8.6 | ≥ 基线 |

## 隔离保护（程序级：CSA LoRA 不启用）

| 指标 | Method v1.0 | 要求 |
|------|------------:|------|
| MCQ | 90.0% | 原路径保持 |
| Object O1 Macro-F1 | 44.0% | 原路径保持 |
| S1 Subject Acc | 58.7% | 原路径保持 |
| Retrieval R@1 | 10.6% | 原路径保持 |

## Dev Gate（先于 Test 申请）

在 **Dev_heldout**（非仅 Val300）上：

- CIDEr vs Method v1.0 caption 路径 **≥ +0.02**（与 CAP 协议同量纲）  
- 幻觉 / subject-omission 相对 CAP-V1 Audit **不恶化到不可接受**（阈值 CSA-1 细化）  
- 句长分布接近 COCO refs（避免 SOC 式塌缩）

## 明确不晋升

- 仅 Val300 点估计升高、无 Bootstrap  
- CE-only 阶段（Stage A）的中间 ckpt  
- 任何改动 Connector / O1 / S1 权重的变体
