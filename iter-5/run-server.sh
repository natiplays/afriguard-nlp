#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export AFRIGUARD_STORAGE="${AFRIGUARD_STORAGE:-$HOME/.afriguard-storage}"
export TMPDIR="$AFRIGUARD_STORAGE/tmp"
export HF_HOME="$AFRIGUARD_STORAGE/huggingface"
export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
output="$AFRIGUARD_STORAGE/experiment-5"
e2="${AFRIGUARD_EXP2_RUN:-$AFRIGUARD_STORAGE/experiment-2/087e75bb6049afc4}"
e3="${AFRIGUARD_EXP3_RUN:-$AFRIGUARD_STORAGE/experiment-3/8d0db818c9a3bb44}"
e4="${AFRIGUARD_EXP4_RUN:-$AFRIGUARD_STORAGE/experiment-4/918d390c9b9a8b4f}"
python_bin="${AFRIGUARD_PYTHON:-$AFRIGUARD_STORAGE/venv/bin/python}"
mkdir -p "$TMPDIR" "$HF_HOME" "$output"
for path in "$python_bin" "$e2/report/results.json" "$e3/report/results.json" "$e4/report/EXPERIMENT-4-REPORT.md"; do
  if [[ ! -s "$path" ]]; then
    printf 'Missing Experiment 5 prerequisite at %s\n' "$path" >&2
    exit 1
  fi
done
log="$output/server-$(TZ=Africa/Addis_Ababa date +%Y%m%d-%H%M%S)-$$.log"
printf 'Terminal log %s\n' "$log"
"$python_bin" run_experiment5.py --experiment-2 "$e2" --experiment-3 "$e3" --experiment-4 "$e4" \
  --pilot-root "$AFRIGUARD_STORAGE/outputs" --output-dir "$output" "$@" 2>&1 | tee "$log"
