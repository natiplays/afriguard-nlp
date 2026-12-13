#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export AFRIGUARD_STORAGE="${AFRIGUARD_STORAGE:-$HOME/.afriguard-storage}"
export TMPDIR="$AFRIGUARD_STORAGE/tmp"
export HF_HOME="$AFRIGUARD_STORAGE/huggingface"
export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
experiment_dir="$AFRIGUARD_STORAGE/experiment-2"
mkdir -p "$TMPDIR" "$HF_HOME" "$experiment_dir"

python_bin="$AFRIGUARD_STORAGE/venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  printf 'The pilot Python environment is missing at %s\n' "$python_bin" >&2
  exit 1
fi

log_file="$experiment_dir/server-$(TZ=Africa/Addis_Ababa date +%Y%m%d-%H%M%S)-$$.log"
printf 'Terminal log %s\n' "$log_file"
"$python_bin" run_experiment2.py \
  --pilot-root "$AFRIGUARD_STORAGE/outputs" \
  --output-dir "$experiment_dir" \
  --gpus 0 1 --training-seed 42 "${@}" 2>&1 | tee "$log_file"
