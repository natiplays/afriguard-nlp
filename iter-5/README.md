# Experiment 5 server runbook

Use one or two RTX 3090s and the existing Experiment 2–4 environment and run directories. B-weighted uses the quoted prompt. B-format uses unit weights. Both start from the pinned 50Langs base and fresh adapters and use the original 7,315 rows in seed-42 order for 458 updates. The default uses GPUs 0 and 1 in parallel.

```bash
bash iter-5/run-server.sh
```

On a server with one RTX 3090, run the two arms back to back on GPU 0.

```bash
bash iter-5/run-server.sh --gpus 0
```

The default invocation audits Experiment 4 on CPU, runs both disposable two-update smoke runs with an interruption after update one, and starts the measured arms only after the initial adapter hashes and smoke checks agree. `--mode audit` runs the CPU checks and writes both weight summaries. `--mode smoke` also runs the GPU checks. These modes reuse the same run directory and smoke state as the default invocation.

If the baseline environment is installed at another path, set `AFRIGUARD_PYTHON` to its Python executable. GPU runs verify its package versions against the original Experiment 2 manifest.

Use `nohup` or a persistent terminal. Relaunch the same command with the same GPU indices after an interruption. Training restores the latest atomically saved state and preserves immutable adapters at updates 125, 250 and 458. Generation and likelihood resume from per-row SQLite caches. The GPU list is part of the run identity. An existing output lock prevents a second process from starting the same experiment root.

The runner evaluates quoted Dev and holdout by both methods, then scores the frozen 300-row prompt panel in all four formats. Updates 125 and 250 get generation-only holdout evaluations. Likelihood uses the validated Experiment 4 scorer and settings. The runner preserves the existing model and evaluation artifacts in the Experiment 2–4 directories.

The console prints the Experiment 5 run directory and aggregate ZIP. The ZIP includes the report, paired intervals, per-language F1, the category and intent breakdowns, training weight summaries, runtime, GPU checks, the prior aggregate diagnostic and the updated experiment log. Per-ID predictions, caches, optimizer states and adapter files stay in the private run directory.
