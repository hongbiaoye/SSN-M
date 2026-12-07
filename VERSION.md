# SSN-M Release Version

**Name:** SSN-M · Full code + CSA Stage A@2000  
**Date:** 2026-12-07  
**Remote:** https://github.com/hongbiaoye/SSN-M.git

## Included
- Full runnable Python stack for V2-ES / Connector / LLaVA glue / S1 / O1 / CSA / MCQ+Retrieval eval
- Weights: ES@200, Connector (stable_c + scene_desc_wp2), S1 best, CSA LoRA@2000
- Sealed Test982 reports + language_predictions.jsonl + caption refs

## External (not in git)
- `mllm/llava-v1.5-7b` (~13GB)
- `refiner_pilot/cache_s1_test/fmri.npy` (+ target/image_ids)
- `refiner_pilot/cache_s1_full/fmri.npy` (train replay)

## Rejected
- CSA Stage B SCST · C1/C2 · A1 · OCAA
