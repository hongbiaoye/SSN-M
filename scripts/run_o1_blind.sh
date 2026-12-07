#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python3 -u "$SSNM_ROOT/code/region_tokenizer_v7/po_v1_test982_o1_blind.py"
