# SSN-M

**Semantic Structured Neural Mapping** — Neural Evidence-Grounded Structured Visual Semantic Decoding.

This repository freezes the **evaluated release** after CSA Stage A Test982 blind eval.

## Official Test982 (n=982)

| Module | Metric | Score | Notes |
|--------|--------|------:|-------|
| MCQ | Acc | **90.0%** | Method v1.0 sealed; Caption LoRA off |
| Caption (**CSA Stage A@2000**) | CIDEr | **60.9** | was 43.5; Δ+17.4, 95% CI [+14.1, +20.7] |
| Object **O1** | Macro-F1 | **44.0%** | +13.1 pp vs raw LIST 30.8% |
| **S1** Subject | Acc | **58.7%** | +8.5 pp vs LLaVA 50.2% |
| Retrieval | R@1 | **10.6%** | encoder-only; unchanged |

## Stack (precise names)

```
fMRI → V2-ES@200 (frozen) → Connector (frozen) → LLaVA (frozen)
         ├─ Retrieval R@1
         ├─ S1 Subject Head
         ├─ MCQ          (LoRA OFF)
         ├─ Object LIST → O1 post-hoc
         └─ Caption      (CSA Stage A LoRA ON @ Step2000)
```

- **V2-ES@200** = frozen backbone (not “BrainXS or V2-ES — pick one”).
- **CSA Stage B** (CIDEr SCST) = tried, Dev Gate FAIL → **not included**.

## Index

| Path | Content |
|------|---------|
| `METHOD_E2E_ASCII.md` | **Full end-to-end ASCII** (this release) |
| `METHOD_V1_0_ASCII.md` | Pre-CSA Method v1.0 ASCII |
| `RESULTS_TABLE.md` | Metrics tables |
| `code_snapshot/csa/` | CSA train / blind-eval code |
| `weights/csa_stage_a_adapter_step2000/` | Caption LoRA weights (SHA in PROTOCOL) |
| `artifacts/csa_test982/` | Blind report + predictions |
| `artifacts/csa_stage_a/` | Stage A Dev/Val + bootstrap |
| `artifacts/` | O1 / S1 / FULL_REPORT copies |
| `paper_method_v1_0_SEALED.tar.gz` | Earlier Method v1.0 seal archive |

## Hard rules

1. Do **not** retune O1 / S1 / CSA on Test982.
2. Caption Adapter must stay **disabled** for MCQ / LIST.
3. Large frozen weights (V2-ES, LLaVA, Connector, fMRI caches) are **not** in this repo — use local paths / POINTER files.
