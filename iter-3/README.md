# Experiment 3 server runbook

Use the same checkout, virtual environment and storage as the completed Experiment 2. Run from the `experiment-3` branch of the AfriGuard repository on the dual-3090 server.

```bash
bash iter-3/run-server.sh
```

The default workflow checks the completed Experiment 2 artifacts and writes the CPU diagnostic before accessing CUDA. It reproduces the stored scores and checks the release, split, checkpoint and selected adapter hashes. It then reloads the Task B parent, scores the two missing role/cue combinations and retries capped invalid replies. The original quoted, plain and bare-system panel outputs are reused. Both one-update GPU smokes must pass before the measured continuation workers start concurrently.

Use `--mode cpu` for the CPU diagnostic alone, `--mode reference` to include the GPU format investigation, or `--mode smoke` to stop after the two smoke updates. Run the same command again after an interruption. The workflow reuses matching predictions, completed evaluations, checkpoints and saved optimizer/RNG states. It keeps previous experiment outputs read-only. Set `AFRIGUARD_EXP2_RUN` if the completed run was moved.

Both measured Task B arms begin at the verified update-458 adapter and saved AdamW moments and RNG state. GPU 0 continues with quoted wording. GPU 1 uses a deterministic split of 3,658 quoted, 1,828 plain-user and 1,829 bare-system examples, spread across language/category strata. Both use the same natural one-pass row order and batches from shuffle seed 43. The 16-example microbatch accumulation, final three-example batch, loss, learning rate, precision, and LoRA targets carry forward. Only the input format varies. Task A's original predictions are reused unchanged for the combined Dev score.

Each arm saves immutable cumulative updates 573, 687 and 916. The held-out checkpoint score chooses each arm's finalist. The final 300-row robustness subset is disjoint from the original 100-row panel and includes an unseen natural instruction with a reordered category list. All scoring is local.

## Results

The terminal prints the run directory under `$HOME/.afriguard-storage/experiment-3/`. The final `experiment-3-aggregates.zip` contains the diagnostics and aggregate report tables. The individual files are also available:

- `experiment-2-diagnostic.md` and the aggregate `reference-format/format-investigation.md`
- `report/EXPERIMENT-3-REPORT.md`, `report/dev-per-language.csv`, `report/prompt-robustness.csv`, `report/holdout-checkpoints.csv`, and `report/paired-dev.csv`
- For each arm, the aggregate CSVs under `report/<arm>/`, including the confusion matrices and category-by-intent recall
- `report/results.json` and the measured addition to `EXPERIMENT-LOG.md`

The worker directories contain checkpoints and per-row diagnostics. Keep those directories, the per-ID prediction ZIPs, and raw reply files on the server. The aggregate Markdown and CSVs are sufficient to review the experiment without copying model weights, raw prompts or generated replies.
