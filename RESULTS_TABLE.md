# Method v1.0 — Official Test982 Results (FROZEN)

**Split:** NSD Subject1 Test · n=982  
**Primary Object metric:** image-macro F1 = mean of per-image F1 (`list_macro_f1`)  
**Protocol:** `artifacts/OBJECT_F1_EVAL_PROTOCOL.md`

## 1. Headline metrics (paper table)

| Module | Status | Metric | Score |
|--------|--------|--------|------:|
| V2-ES@200 | Backbone frozen | — | retained |
| LLaVA | Frozen | — | retained |
| MCQ | Formal | Accuracy | **90.0%** |
| Caption | Original path | CIDEr | **43.5** |
| Object O1 | **Promoted** | Macro-F1 | **44.0%** |
| S1 Subject | Frozen promoted | Accuracy | **58.7%** |
| Retrieval | Original path | R@1 | **10.6%** |

## 2. Object List ablation (Raw LIST vs O1)

| | Macro-P | Macro-R | **Macro-F1** | Micro-F1 |
|---|---:|---:|---:|---:|
| Baseline (Raw LIST) | 23.9% | 54.0% | **30.8%** | 29.4% |
| **O1** | 45.7% | 50.0% | **44.0%** | 43.8% |
| Δ | +21.8 pp | −4.0 pp | **+13.1 pp** | +14.4 pp |

- Paired bootstrap ΔMacro-F1 95% CI: **[+12.0, +14.3] pp** (B=5000; P(Δ>0)=1.000)
- Baseline Macro-F1 reproduces `FULL_REPORT`: True

## 3. Subject ablation (LLaVA open subject vs S1)

| | Subject Acc |
|---|---:|
| V2-ES LLaVA open subject | 50.2% |
| **S1 Subject Head** | **58.7%** |
| Δ | **+8.5 pp** |
| Bootstrap 95% CI | **[+5.8, +11.3] pp** |

## 4. Full V2-ES@200 language / retrieval (unchanged by O1)

| Probe | Score |
|-------|------:|
| MCQ Acc | 0.900 |
| LLaVA Subject Acc (probe, ≠ S1) | 0.502 |
| Object Macro P/R/F1 (pre-O1) | 0.239 / 0.540 / 0.308 |
| Caption Bleu-1 | 0.564 |
| Caption CIDEr | 0.435 |
| Caption METEOR | 0.168 |
| Caption ROUGE-L | 0.413 |
| Caption SPICE | 0.086 |
| Retrieval R@1 / R@5 / R@10 | 0.106 / 0.263 / 0.368 |

## 5. Contribution separation (how to cite)

| Layer | What it contributes | Cite |
|-------|---------------------|------|
| Backbone | fMRI → visual semantics; MCQ / Caption / Retrieval | V2-ES@200 FULL_REPORT |
| S1 | Primary subject recognition only | S1_REPORT · FROZEN.json |
| O1 | Object-list Precision↑ under COCO-80; inference-only | O1_TEST982_BLIND |

## 6. Explicitly NOT Method v1.0

| Module | Disposition |
|--------|-------------|
| Caption C1 / C2 | Rejected / rolled back |
| A1 Attribute | Rolled back |
| OCAA | CONDITIONAL GO · not trained · not in v1.0 |
