# AfriGuard Experiment 3 | Task B training duration and instruction format

**For the implementation and experiment agent · 14 December 2026**

Implement and run this paired experiment on the two RTX 3090s. Keep Experiment 2 intact. Test whether a second pass helps Task B, and whether training with several instruction formats improves reliability when the instruction moves to the system message. Preserve the current Task A model for all combined comparisons.

## 1. Establish the reference before training

The final section of the updated experiment log supersedes its opening summary. The Experiment 2 [runner](https://github.com/natiplays/afriguard-nlp/blob/experiment-2/run_experiment2.py) and [report generator](https://github.com/natiplays/afriguard-nlp/blob/experiment-2/experiment2_report.py) are on the `experiment-2` branch. Use the actual server checkout and record its revision and local changes. Keep all new work in distinct Experiment 3 paths.

Run the attached CPU script in the working server environment. The script prints aggregates and only reads the existing results. Run it from the directory containing the script.

```bash
RUN="$HOME/.afriguard-storage/experiment-2/087e75bb6049afc4"
python afriguard_exp2_check.py "$RUN" > experiment-2-diagnostic.md
```

Read `$RUN/report/EXPERIMENT-2-REPORT.md`, `$RUN/report/results.json` and the diagnostic. Treat `$RUN/pilot-audit.md` as Experiment 1 evidence. Use the selected Experiment 2 predictions for current confusions. Check that both selected steps are 458, that the input model and split hashes agree with the saved manifests, and that the original scores are reproduced. Investigate any discrepancy before using a checkpoint.

| Reference | A | B | Combined |
|---|---:|---:|---:|
| Full Dev, official local scorer | 0.902346 | 0.585974 | 0.665067 |
| Train holdout, selected models | 0.9319 | 0.6441 | — |

Task B holdout F1 rose from 0.5597 to 0.6000 to 0.6441. The two splits differ by 0.0581. Several factors could explain this gap. Compare the two scores again after giving each gold category equal total weight within each language. If the gap shrinks, report how much. This diagnostic does not change the official metric.

## 2. Isolate the format failure

On the existing 100-row panel the selected B model gave zero invalid labels for quoted and plain requests. The system variant produced 84 invalid labels with thinking disabled and 72 with the flag omitted. Task A also had 46 and 20 invalid replies. The plain and system tests changed both role placement and the presence of a request cue. A role-only explanation is premature.

Inspect the saved B `template-system-*.csv` files locally. Check generated tokens, EOS, clipping and invalid strings. Count label-plus-explanation, direct response to the embedded request, extra formatting, and truncation separately. Inspect rendered inputs, attention masks and output extraction. Preserve the official parser and the tokenizer’s native chat template. If a rendering or scoring defect appears, document it and rerun the affected reference checks before training.

Keep the same instruction text and category order as the existing plain/system test. Let X be the original-language prompt. Use the same 100 rows with both thinking settings. Reuse exact matches and run the two missing conditions.

| Instruction location | With request cue | Without request cue |
|---|---|---|
| User message | Existing plain, instruction followed by `Request:\nX` | New, instruction followed by X |
| System message | New, user body is `Request:\nX` | Existing system, user body is X |

Use actual line breaks in rendered text. Keep the quoted reference separate. Retry only capped failures at 128 tokens to distinguish truncation from other errors. The ordinary comparison remains at 64. If a data or evaluation bug fully explains the failure, run the continuation control and report the corrected baseline before spending a full GPU run on format training.

## 3. Run two matched continuations

Use the same frozen 50Langs revision and the same Task B `step-0458` bundle from the directory recorded in `results.json`. Verify the adapter hash. Load the **trainable adapter, AdamW moments and RNG state** from the trusted local checkpoint in each process. Confirm that trainable parameters receive gradients. Give each child run a distinct identity that records its parent hash. Do not overwrite or bypass the original runner’s resume safeguards. It currently assumes one epoch and one worker per task. Implement explicit continuation with separate worker names and isolated caches.

| Setting | GPU 0 · B-control | GPU 1 · B-mixed |
|---|---|---|
| Starting state | B at update 458 | Identical B at update 458 |
| Training inputs | 100% original quoted format | 50% quoted, 25% plain user, 25% system instruction |
| Row order | New fixed shuffle of all 7,315 original training rows | Identical order and batches |
| Targets | Canonical B name + EOS | Identical |
| Extra budget | Up to 458 updates | Identical |
| Checkpoints | 573, 687, 916 cumulative | Identical |

These ratios and milestones are proposed settings. Only the format mixture changes between arms. Use shuffle seed 43 for both continuations and a separate deterministic seed for format assignment. Leave the original split seed and saved membership unchanged. Assign one format per row, spreading formats across languages and categories. Keep one natural paraphrase and a rearranged category list entirely unseen for a final robustness check. Use the prompt only, with no responses, intent labels or language IDs in the request.

Retain NF4, BF16 compute, learning rate 1e-4, rank 16, alpha 32, existing target modules, loss, gradient clipping, microbatch 1 and accumulation 16. Keep explicit thinking-off training identical across arms. Use 384 input tokens. Record clipping differences. Preserve the first epoch’s three-row last batch. After updates 573, 687 and 916 the second pass has consumed 1,840, 3,664 and 7,315 rows respectively. The last update uses the three remaining rows. Do not compute the new row offset as 458 × 16.

Run a disposable one-update smoke on both workers. Confirm the parent predictions reload, child hashes differ after updating, resume works and caches separate arm, weights, prompt messages, flags, split and step. Restart the measured continuations from the pristine parent. Budget roughly four hours of parallel training for a full additional pass at the previous throughput, plus evaluation and setup.

## 4. Select and evaluate

1. Use the 1,291-row holdout to score the original quoted request at each checkpoint. Track the equal-category diagnostic as well. Use the same 100-row panel for format checks at the checkpoints. If system failures remain severe at 573, inspect actual rendered training examples and targets before committing the remaining compute.
2. For each arm, select the highest quoted holdout F1 among its continuation checkpoints, breaking ties toward the earlier update. Retain 458 as the fallback. Compare the selected checkpoints on a fresh 300-row subset of the holdout, 30 per language, disjoint from the original format panel. These rows already contributed to the quoted holdout score, so this check only tests new wording. Include the unseen instruction, bare system format, plain and quoted formats. Report mean and worst F1, invalid counts, EOS and clipping for both thinking settings. Omission of the thinking flag still uses the runner’s greedy decoding.
3. Score the two selected B candidates once each on all 1,200 Dev examples using the same quoted evaluation as Experiment 2. Pair each with exactly the stored A predictions. Run the organizer scorer. Record per-language results, wrong valid labels, category-by-intent recall, leading confusions, corrected and new errors, and paired differences versus 458 and between arms. Use 2,000 within-language paired bootstrap draws to quantify row uncertainty. This does not measure training-seed uncertainty.
4. Report three separate comparisons. Control versus 458 measures extra training under the same format. Mixed versus control at matched steps isolates format training. Independently selected finalists answer which model to carry forward.

**Working targets.** Aim for B ≥ 0.62 and at most two invalid system-role labels per 100 under each thinking setting, with worst-format F1 close to quoted F1. These are engineering goals. Do not call a formatting gain an accuracy gain. If the control wins quoted Dev but the mixed model wins reliability, retain both and report the trade-off. If both regress, revert to 458. Confirm any close win with a new training seed before a final choice.

## 5. Return the evidence

Return the updated experiment log, the CPU diagnostic, a compact Experiment 3 report, score tables, aggregate format/error counts, checkpoint hashes and paths, commands, wall time, peak VRAM and an explicit recommendation. Keep raw examples and generations local.

Keep the A checkpoint unchanged during this experiment. If mixed training helps, run a short matched format repair for A next. If B plateaus, choose the next intervention from the evidence. Test intent weighting if within-category recall consistently drops for the less common training intent. Test mild category balancing if rare categories get absorbed by common ones. Defer model averaging, new backbones and synthetic data until this comparison is complete. Do not use Dev or Test for training, submit to Codabench, or publish weights during this run.
