# CSA — Caption Semantic Adaptation（方案设计 · 未批准训练）

**状态:** DESIGN ONLY · **不启动训练**  
**前置:** CAP-V1 无训练路径已关闭（SOC / Planning 均未过 Val Gate）  
**Method v1.0:** 冻结（V2-ES@200 / Connector / S1 / O1 / MCQ / Retrieval）

## 研究假设

> Can caption-specific adaptation improve the linguistic realization of neural visual representations without altering the underlying brain-to-vision alignment?

## 架构（隔离风险）

```
fMRI → Frozen V2-ES@200 → Frozen Connector → Visual Tokens Z
                                                    │
                         ┌──────────────────────────┼──────────────────────────┐
                         v                          v                          v
                   MCQ / LIST                 Caption path               S1 Head
                   Original LLaVA             LLaVA + **CSA LoRA**       Frozen
                   (+ O1 post on LIST)        (trainable, caption-only)
```

| 模块 | CSA 期间 |
|------|----------|
| V2-ES@200 / BrainXS / Perceiver | Frozen |
| Connector | Frozen |
| LLaVA base weights | Frozen |
| **Caption-only LoRA** | **Trainable（唯一）** |
| S1 / O1 | Frozen · 不接入训练损失 |
| MCQ / Retrieval | 原路径 · 不跑 CSA LoRA |

## LoRA 配置（草案）

| 项 | 建议值 |
|----|--------|
| 基座 | LLaVA-v1.5-7B（`mllm/llava-v1.5-7b`，LlamaForCausalLM） |
| 注入位置 | Attention `q_proj` / `v_proj`（可选再扩 `k_proj`/`o_proj`） |
| rank / α | r=16, α=32（初值；Val 选，不扫 Test） |
| dropout | 0.05 |
| 启用时机 | **仅** `CAPTION_PROMPT` 前向；MCQ/LIST 推理强制 `disable_adapter` |
| 依赖 | 设计期可用 `peft` 或自研 LoRA 包装；当前环境 **未装 peft**（训练前安装） |

**禁止:** Connector LoRA（C1 已否决）、全量 LLaVA 微调、改 O1 阈值。

## 损失与两阶段

\[
L = L_{\mathrm{CE}} + \lambda_1 L_{\mathrm{CIDEr}} + \lambda_2 L_{\mathrm{KL}}
\]

| 阶段 | 损失 | 目的 |
|------|------|------|
| **Stage A** | CE + KL（λ₁=0） | 学会正确、自然的描述 |
| **Stage B** | CE + CIDEr(SCST) + KL | 直接优化共识分数 |

- \(L_{\mathrm{CE}}\): teacher-forcing on **单条** `caption_target`（见 CSA-0）  
- \(L_{\mathrm{CIDEr}}\): SCST，\(R=\) multi-ref CIDEr；baseline = greedy 自批评  
- \(L_{\mathrm{KL}}\): \(D_{\mathrm{KL}}(P_{\mathrm{base}}\parallel P_{\mathrm{CSA}})\) on caption tokens（对齐 C1 的 `kl_preserve` 思路，但作用在 **LLaVA+LoRA vs frozen LLaVA**）

**不**从 Step-0 就开 CIDEr reward，避免指标迎合损害真实性。

## 数据协议（摘要，详 CSA-0）

- Train: NSD Subject1 **8558**，每图均有 COCO multi-ref（≈5）；CE 用 bank 单条 `caption_target`  
- **Dev held-out:** 从 train 分层留出 ~10%（草案 n≈856），官方 Val300 仅作辅助  
- Val300: 多轮已用，**不作唯一选模集**  
- Test982: **封存**；CIDEr refs = BrainHub `fmri_cococap.json` ≡ COCO multi-ref  

## 晋升标准（讨论稿 · 未批准）

| 指标 | 当前正式 | 建议目标 |
|------|----------|----------|
| Test CIDEr | 43.5 | ≥45.5（+2.0）且配对 Bootstrap CI 下界 >0 |
| Bleu-1 / METEOR / SPICE | 56.4 / 16.8 / 8.6 | 不下降 |
| Bleu-4 | 14.7 | 不明显下降 |
| Object F1 / MCQ / S1 / R@1 | 44.0 / 90.0 / 58.7 / 10.6 | 原路径保持（程序隔离） |

另报：幻觉率 / subject·object mention（相对 Audit 基线）。

## Roadmap

0. **CSA-0** 数据与协议审计 ← 本轮  
1. CSA-1 建立 Caption-only LoRA 代码骨架（仍可不训）  
2. CSA-2 Stage A：CE+KL  
3. CSA-3 Stage B：+CIDEr SCST  
4. CSA-4 Val/Dev Gate  
5. CSA-5 申请 Test982 盲评  

**当前批准范围: CSA-0 + 设计文档。训练需另批。**
