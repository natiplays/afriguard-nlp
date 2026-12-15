# Experiment 4 server runbook

Use the same dual-3090 server, Python environment, and checkout as Experiment 3. Experiment 4 reads the selected A-458, B-parent-458, B-control-573 and B-mixed-573 checkpoints. It checks the complete Experiment 2 and 3 manifests, adapter hashes, and frozen split. The report uses candidate log-likelihood and standard generation as separate evaluators. The organizer has yet to specify exact candidate scoring details.

## Launch

```bash
bash iter-4/run-server.sh --early
```

`--early` adds Task B updates 125 and 250 on holdout only. Omit it when GPU time is tight. Use `--mode validate` to perform the synthetic test and validate the checkpoints without bulk inference. The default command completes those gates first and proceeds only when every scheduled checkpoint passes. Use the same command after an interruption to resume from the row cache. Start it in a persistent terminal or with `nohup`.

The validator reloads ten stored greedy predictions per checkpoint and compares batched candidate token scores against unpadded, unbatched full logits. It tests all four top-label rankings, then reverses candidate order and checks the scores again in canonical order. The gate allows at most 0.10 nats per token and requires the top label to agree in every test. It retries with chunk size one if needed. The token boundary, standalone tokenization, first-token sharing and EOS ID are recorded in the audit.

The primary inference run uses a 384-token input limit, explicit thinking off, the native chat template and original quoted instructions. Candidate scores use the original training target tokens. Summed log-likelihood without EOS is the predeclared primary evaluator. The same passes also provide mean, sum with EOS, and mean with EOS. The evaluator runs on the full original holdout and Dev and compares the same four formats on the frozen 300-row robustness panel. It reuses matched generation outputs and fills in any missing ones by the original greedy path.

## Evidence

The console prints the run directory under `$HOME/.afriguard-storage/experiment-4/`. Retrieve `experiment-4-aggregates.zip` from that directory. The ZIP contains the updated `EXPERIMENT-LOG.md`, complete report, official combined score comparisons, paired intervals, per-language metrics, category confusion matrices, category-by-intent recall, robustness, score-convention disagreements, validation, and GPU telemetry. The original `experiment-3-aggregates.zip` is nested inside unchanged and its SHA-256 is in `report/provenance.json`. Per-prompt candidates, prediction IDs, raw replies and weights stay on the server.

## Checkpoint eligibility question

The public card describes the pinned McGill-NLP 50Langs Instruct revision as post-trained and does not document its full post-training mixture. The underlying 50Langs card documents continued multilingual pretraining. This does not settle whether the Instruct stage included safety-specific tuning. Keep the pinned revision and data lineage in the model description. [Instruct card](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) · [Underlying checkpoint](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs)

### Draft question for the organizers

> Is `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` at revision `0ff0ff64853f73e7065d6f743585309ad87755d3` eligible as a starting checkpoint under the 13 December safety-fine-tuning rule? Its card describes general multilingual post-training and does not give a complete data list. We apply our own prompt-only AfriGuard Train fine-tuning after loading that revision.
