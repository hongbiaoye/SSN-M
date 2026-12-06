# O1 Test982 Blind Eval Report

**Mode:** offline paired compare on frozen `language_predictions.jsonl`  
**Config:** original LIST → COCO-only canonicalize → **max_k=3**  
**No** threshold retune · **No** training · Caption/MCQ/Retrieval untouched

## Metric protocol (locked)

- **Primary:** image-macro P/R/F1 = mean of per-image P/R/F1 (`list_macro_*`)
- **Diagnostic:** `f1_from_macro_PR = 2PR/(P+R)` on macro P,R — **not** primary
- See `OBJECT_F1_EVAL_PROTOCOL.md`

## Object List (Test982, n=982)

| | Macro-P | Macro-R | **Macro-F1** | Micro-F1(std) | f1_from_macro_PR |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.239 | 0.540 | **0.308** | 0.294 | 0.331 |
| **O1** | 0.457 | 0.500 | **0.440** | 0.438 | 0.477 |
| Δ | +0.218 | -0.040 | **+0.131** | +0.144 | — |

Paired bootstrap ΔMacro-F1 95% CI: **[+0.120, +0.143]** (mean +0.131; P(Δ>0)=1.000)

Baseline Macro-F1 reproduces FULL_REPORT: True (file=0.308423)

## Unchanged branches (same artifact)

- Caption CIDEr: **0.4353** (keep)
- Caption Bleu-1: **0.5637**
- MCQ: **0.900**
- Retrieval R@1: **0.1059**
- S1 Subject Acc (paper): **58.7%** (frozen head)

## SHA256

- `O1_FROZEN_CONFIG.json`: `5ef4b3ce96796ec66c2c3ebe1dec59d1add9f679ea75aa5bef870ebb80bce8ff`
- `po_v1_object_postprocess.py`: `6f6bc11a21f8696fab4dfbab839747da8f024a176959d190a5cc937724cdf276`
- `language_predictions.jsonl`: `6cfa9d79f41bb63c4aea8abb2f6cc11ab0bc6278b2672115ead7858cfca8ba15`
- `OBJECT_F1_EVAL_PROTOCOL.md`: `acd0eecddec06a7b69b6dcdd21212fece79f2f214fa9644723e5fa1302ebba19`

## Decision input

O1 Test Macro-F1 vs baseline above; await formal promote-to-paper decision.
