# SSN-M — Official Results (CSA Stage A release)

**Split:** NSD Subject1 Test · n=982

## 1. Headline metrics

| Module | Status | Metric | Score |
|--------|--------|--------|------:|
| V2-ES@200 | Backbone frozen | — | retained |
| Connector / LLaVA base | Frozen | — | retained |
| MCQ | Formal (LoRA off) | Accuracy | **90.0%** |
| Caption **CSA Stage A@2000** | **Promoted (this release)** | CIDEr | **60.9** |
| Object O1 | Promoted | Macro-F1 | **44.0%** |
| S1 Subject | Frozen promoted | Accuracy | **58.7%** |
| Retrieval | Original path | R@1 | **10.6%** |

## 2. Caption ablation (V2-ES vs CSA Stage A)

| | CIDEr | BLEU-1 | BLEU-4 | METEOR | SPICE | ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|
| V2-ES (sealed) | 0.435 | 0.564 | 0.147 | 0.168 | 0.086 | 0.413 |
| **CSA Stage A@2000** | **0.609** | **0.624** | **0.200** | **0.200** | **0.120** | **0.458** |
| Δ | **+0.174** | +0.060 | +0.053 | +0.031 | +0.034 | +0.045 |

- Paired Bootstrap ΔCIDEr 95% CI: **[+0.141, +0.207]** (B=10000; P(Δ>0)=1.000)
- Gates: CIDEr ≥ 0.455 **PASS** · CI lower > 0 **PASS**

## 3. Object / Subject (unchanged by CSA)

| | Score |
|---|---:|
| O1 Macro-F1 | 44.0% (raw LIST 30.8%, Δ+13.1 pp) |
| S1 Subject Acc | 58.7% (LLaVA 50.2%, Δ+8.5 pp) |

## 4. Explicitly NOT in this release

| Module | Disposition |
|--------|-------------|
| CSA Stage B (SCST) | Dev Gate FAIL — not promoted |
| Caption C1 / C2 | Rejected |
| A1 Attribute | Rolled back |
| OCAA | Not in stack |
