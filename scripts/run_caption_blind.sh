#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
# Requires: mllm/llava-v1.5-7b, refiner_pilot/cache_s1_test/fmri.npy
python3 -u "$SSNM_ROOT/code/region_tokenizer_v7/csa_stage_a_test982_blind.py"
