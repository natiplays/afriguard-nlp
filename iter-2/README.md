# Experiment 2 on the dual RTX 3090 server

Experiment 2 trains one AfriqueQwen 50Langs specialist for each task. CUDA 0 trains Task A and CUDA 1 trains Task B. Each specialist trains for one epoch on the same 7,315 eligible Train rows, shuffled once with training seed 42. The 1,291-row Experiment 1 holdout is preserved and verified against its saved manifest. We select each specialist's checkpoint on that internal holdout and score only the selected pair on all 1,200 official Dev rows.

The [strategy](AfriGuard-Experiment-2-Strategy.md) documents the leaderboard analysis and follow-up options. The current run uses the natural sampling distribution and answer-plus-EOS supervision. Intent weighting, category balancing, weight averaging, distillation, synthetic data, extra training epochs, and alternate architectures are outside this run. Dev and Test stay out of training. Scoring is local.

## Launch

From the server's updated repository checkout, with the existing `$HOME/.afriguard-storage` directory and Experiment 1 artifacts available, run:

```bash
bash iter-2/run-server.sh
```

Use a persistent terminal such as tmux if available. Training may take several hours. The script preserves its output in a timestamped `server-*.log` and uses the pilot's Python environment, Hugging Face cache, and Conda library path. Set `AFRIGUARD_STORAGE` before launching if the pilot used a different location.

If the pilot environment is missing experiment packages after a server image change, run:

```bash
bash iter-2/run-server.sh --repair-env
```

The repair command checks for two visible GPUs with the existing CUDA-enabled PyTorch, pins that installed PyTorch version for the dependency install, and launches the experiment after installation succeeds. GPU runs check imports before spawning workers.

The default command runs the audit, smoke, and full training in order. To stop after the audit or smoke, pass `--mode prepare` or `--mode smoke`. `--mode full` requires a successful smoke from the same data and recipe. Run the same command after an interruption. Training resumes from the latest saved optimizer state and evaluation reuses completed predictions. Each specialist's immutable step directories at 125, 250, and 458 can be loaded directly by PEFT on the recorded 50Langs revision. The final batch contains three examples.

The experiment uses NF4 double quantization with BF16 compute, AdamW at 1e-4, rank 16, alpha 32, an effective batch of 16, and the pilot's `q_proj`, `v_proj` and `in_proj_qkv` targets. Training and evaluation use the original native template, canonical labels, the quoted prompt format, a 384-token input ceiling and 64-token evaluation cap. Diagnostics compare the quoted request, a plain request without a label cue, and a system-role instruction under both template flags. The selected checkpoint's capped quoted-default replies also receive a 128-token diagnostic.

## Where the results go

The launch prints its `$AFRIGUARD_STORAGE/experiment-2/<run-id>/` path. It contains:

- `pilot-audit.md` with paired Experiment 1 errors, category-by-intent statistics, template checks and available training telemetry.
- `report/EXPERIMENT-2-REPORT.md` with the final Dev scores, checkpoint comparisons, error analysis and the next decisions.
- `report/` CSVs containing per-language results, Task B confusion matrices and intent slices, template checks, and training stats. It also contains `dev-predictions.zip`, the local organizer scorer output, and `results.json` with the selected steps and checkpoint paths.
- `full/task-A/` and `full/task-B/` with each task's adapter checkpoints, resumption state, loss history, and evaluation caches. The original Experiment 1 outputs remain under `$AFRIGUARD_STORAGE/outputs/`.

After successful scoring, the runner appends a measured results block to `EXPERIMENT-LOG.md` in the server checkout. Bring back the audit, the complete `report/` directory, and the updated experiment log for review. The terminal log contains any interruptions and errors that occurred before the report was written.
