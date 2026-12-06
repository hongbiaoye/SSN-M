# SSN-M · Method v1.0 (Sealed)

Neural Evidence-Grounded Structured Visual Semantic Decoding — **paper Method v1.0** freeze.

## Official Test982 (n=982)

| Module | Metric | Score |
|--------|--------|------:|
| MCQ | Acc | **90.0%** |
| Caption | CIDEr | **43.5** |
| Object O1 | Macro-F1 | **44.0%** (+13.1 pp vs 30.8%) |
| S1 Subject | Acc | **58.7%** (+8.5 pp vs 50.2%) |
| Retrieval | R@1 | **10.6%** |

## Promoted
- **O1** Object List Decoding (COCO-80 + synonym + max_k=3; inference-only)
- **S1** Subject Head (frozen)

## Not in v1.0
Caption C1/C2 · A1 · OCAA (untrained)

## Index
- `VERSION.md` / `METHOD_V1_0_ASCII.md` / `RESULTS_TABLE.md`
- `MANIFEST.json` / `FROZEN_AT.json` / `SEAL.txt` / `SHA256SUMS.txt`
- `artifacts/` · `code_snapshot/` · `paper_method_v1_0_SEALED.tar.gz`

**Do not retune O1 on Test982.**
