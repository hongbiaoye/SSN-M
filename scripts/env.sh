#!/usr/bin/env bash
# Source before running any entrypoint.
export SSNM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$SSNM_ROOT/code:$SSNM_ROOT/code/region_tokenizer_v7:$SSNM_ROOT/code/region_tokenizer_v6:$SSNM_ROOT/code/src:${PYTHONPATH:-}"
echo "SSNM_ROOT=$SSNM_ROOT"
