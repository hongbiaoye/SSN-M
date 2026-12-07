#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
# Full MCQ / Caption / LIST / Retrieval on Test982 (writes under refiner_pilot/runs/v2_es_full)
python3 -u "$SSNM_ROOT/code/region_tokenizer_v7/v2_es_full_eval.py" "$@"
