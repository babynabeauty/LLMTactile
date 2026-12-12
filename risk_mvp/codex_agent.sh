#!/usr/bin/env bash
# The coding agent: `codex exec` with the project's fixed model and reasoning effort (risk_mvp/astra_model.py).
#   bash risk_mvp/codex_agent.sh --sandbox danger-full-access "<prompt>"
# Prints the model line first, so the log shows which model answered.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=$(sed -n "s/^MODEL = '\(.*\)'$/\1/p" "$HERE/astra_model.py")
EFFORT=$(sed -n "s/^EFFORT = '\(.*\)'$/\1/p" "$HERE/astra_model.py")
[ -n "$MODEL" ] && [ -n "$EFFORT" ] || { echo "cannot read MODEL / EFFORT from $HERE/astra_model.py"; exit 1; }
echo "codex_agent.sh: model $MODEL, reasoning effort $EFFORT"
exec codex exec --model "$MODEL" -c model_reasoning_effort="\"$EFFORT\"" "$@"
