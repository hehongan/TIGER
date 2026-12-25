#!/usr/bin/env bash
# Launch F-Loss in tmux after any running Beauty A-Loss queue.
set -euo pipefail
exec bash "$(dirname "$0")/run_a_loss.sh" start F
