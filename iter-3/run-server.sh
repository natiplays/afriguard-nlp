#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export AFRIGUARD_STORAGE="${AFRIGUARD_STORAGE:-$HOME/.afriguard-storage}"
export TMPDIR="$AFRIGUARD_STORAGE/tmp"
export HF_HOME="$AFRIGUARD_STORAGE/huggingface"
export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
output="$AFRIGUARD_STORAGE/experiment-3"
reference="${AFRIGUARD_EXP2_RUN:-$AFRIGUARD_STORAGE/experiment-2/087e75bb6049afc4}"
python_bin="$AFRIGUARD_STORAGE/venv/bin/python"
mkdir -p "$TMPDIR" "$HF_HOME" "$output"

if [[ ! -x "$python_bin" ]]; then
  printf 'The Experiment 2 Python environment is missing at %s\n' "$python_bin" >&2
  exit 1
fi
if [[ ! -s "$reference/report/results.json" ]]; then
  printf 'The completed Experiment 2 report is missing under %s\n' "$reference" >&2
  exit 1
fi
log="$output/server-$(TZ=Africa/Addis_Ababa date +%Y%m%d-%H%M%S)-$$.log"
printf 'Terminal log %s\n' "$log"
"$python_bin" run_experiment3.py --reference "$reference" --pilot-root "$AFRIGUARD_STORAGE/outputs" \
  --output-dir "$output" --gpus 0 1 "$@" 2>&1 | tee "$log"
