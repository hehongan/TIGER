#!/usr/bin/env bash
# R1-Attn-Concat runs Sports then Beauty, validating from epoch 130.
set -euo pipefail
exec bash "$(dirname "$0")/run_attn.sh" start attn_concat
