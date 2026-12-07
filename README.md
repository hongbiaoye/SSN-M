# SSN-M

**Semantic Structured Neural Mapping** — full **evaluated** stack code + weights (except LLaVA 13GB and fMRI caches).

## Method (Test982)

| Branch | Module | Score |
|--------|--------|------:|
| Retrieval | V2-ES@200 cosine | R@1 **10.6%** |
| MCQ | LLaVA (Caption LoRA **OFF**) | **90.0%** |
| Subject | **S1** head | **58.7%** |
| Objects | LIST → **O1** (`max_k=3`) | Macro-F1 **44.0%** |
| Caption | LLaVA + **CSA Stage A@2000** LoRA **ON** | CIDEr **60.9** |

See `METHOD_E2E_ASCII.md` for the full end-to-end diagram.

## Repository layout

```
code/
  region_tokenizer_v7/   # V2-ES loaders, CSA, O1, S1, full eval, remi_llava, …
  region_tokenizer_v6/   # grouping / tokenizer helpers
  src/model/             # mm_utils, multimodal projector builder
  ssnm_paths.py          # ROOT resolver (SSNM_ROOT or auto)
refiner_pilot/
  runs/encoder_open_align/ES_seed0/step200.pt
  runs/method_v1/checkpoints/{stable_c_v0,open_fixed_v0}.pt
  runs/method_v1/scene_desc_wp2/last.pt
  runs/v2_es_s1/best.pt
  runs/v2_es_csa/stage_a/adapter_step2000/
  runs/v2_es_full/{metrics,test_ids,language_predictions}
  geometry_s1.npz
  cache_s1_test/         # YOU place fmri.npy here
mllm/llava-v1.5-7b.POINTER
BrainHub/data/caption/fmri_cococap.json
scripts/                 # runnable entrypoints
artifacts/               # sealed reports
```

## Setup

```bash
git clone git@github.com:hongbiaoye/SSN-M.git
cd SSN-M
pip install -r requirements.txt

# 1) LLaVA weights (~13GB) → mllm/llava-v1.5-7b/
# 2) Test982 fMRI cache → refiner_pilot/cache_s1_test/{fmri,target,image_ids}.npy

source scripts/env.sh
```

`SSNM_ROOT` is auto-detected from this repo; override with `export SSNM_ROOT=/path/to/SSN-M` if needed.

## Entrypoints

```bash
# Caption-only Test982 blind (CSA Stage A@2000)
bash scripts/run_caption_blind.sh

# O1 offline object blind (uses sealed language_predictions.jsonl)
bash scripts/run_o1_blind.sh

# Full V2-ES eval (MCQ + LIST + Caption + Retrieval) — long GPU job
bash scripts/run_v2es_full_eval.sh

# CSA Stage A train replay (needs cache_s1_full + semantic bank)
python3 code/region_tokenizer_v7/csa_stage_a_train.py --steps 2000
```

## Isolation rule

- Caption path → enable CSA LoRA  
- MCQ / LIST → disable CSA LoRA  
- S1 / Retrieval → no Caption LoRA  

## Not in this release

CSA Stage B (SCST Dev Gate FAIL) · C1/C2 · A1 · OCAA
