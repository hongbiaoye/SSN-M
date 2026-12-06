# PO-V1 Val Report (no training · Test982 sealed)

- Created: 2026-12-06T13:43:39.236649+00:00
- Val n (dump): 300 · subject_acc monitor: 0.590

## Object F1 (Val)

| Config | P | R | F1 |
|---|---:|---:|---:|
| baseline_raw | 0.274 | 0.704 | 0.365 |
| o1_prompt_raw | 0.443 | 0.662 | 0.472 |
| **best O1** `from_baseline_list|coco_only=True|max_k=3` | 0.542 | 0.665 | **0.558** |

ΔF1 vs baseline_raw: **+0.193** (target ≥ +0.02)

### O1 sweep top-8

- `from_baseline_list|coco_only=True|max_k=3`: F1=0.558 P=0.542 R=0.665
- `from_o1_prompt|coco_only=True|max_k=5`: F1=0.557 P=0.562 R=0.669
- `from_o1_prompt|coco_only=True|max_k=6`: F1=0.557 P=0.560 R=0.678
- `from_o1_prompt|coco_only=True|max_k=3`: F1=0.556 P=0.581 R=0.620
- `from_o1_prompt|coco_only=True|max_k=4`: F1=0.555 P=0.567 R=0.647
- `from_o1_prompt|coco_only=True|max_k=8`: F1=0.552 P=0.555 R=0.680
- `from_o1_prompt|coco_only=True|max_k=None`: F1=0.551 P=0.554 R=0.681
- `from_o1_prompt|coco_only=True|max_k=10`: F1=0.551 P=0.554 R=0.681

## Caption (Val CIDEr etc.)

| Config | CIDEr | Bleu_1 | METEOR | SPICE | ROUGE_L |
|---|---:|---:|---:|---:|---:|
| c0_m24 | 0.6296 | 0.6125 | 0.19663841058975381 | 0.12745003723408047 | 0.4416 |
| c0_m32 | 0.6289 | 0.6094 | 0.19645912206993218 | 0.12712516602660054 | 0.4413 |
| c0_m48 | 0.6284 | 0.6042 | 0.19625425754734835 | 0.12709230529740115 | 0.4409 |
| c1_m24 | 0.5665 | 0.5284 | 0.17703790929728602 | 0.10962739284474364 | 0.4407 |
| c1_m32 | 0.5665 | 0.5278 | 0.17693870169813983 | 0.10962739284474364 | 0.4407 |
| c1_m48 | 0.5665 | 0.5282 | 0.17677660160361577 | 0.10962739284474364 | 0.4407 |

Best caption config: **c0_m24**
ΔCIDEr vs c0_m32: **+0.0008** (target ≥ +0.02 on 0–1 scale)

## Isolation / safety

- No weight updates; V2-ES@200 / S1 / LLaVA / Connector frozen.
- Object and Caption are separate generate_text calls + offline O1 postprocess.
- Test982 not used for selection.
- OCAA not started.

## Decision

- Object Val gate (+0.02 F1): **PASS**
- Caption Val gate (+0.02 CIDEr): **FAIL / discuss**

**STOP for human promotion decision. Do not run Test982.**
