# AfriGuard Experiment 4 | Compare likelihood and generation

**15 December 2026 · Instructions for the implementation and experiment agent**

Run an inference-only comparison using the existing server checkout. Freeze the models, split, parser, chat template and instructions. Keep Experiment 2 A-458 and B-458 as the current quoted-generation fallback. Preserve both Experiment 3 finalists. No training, averaging, model publishing or Codabench submission in this experiment.

## Decision to make

Does scoring complete candidate labels change which model wins? Does the mixed model retain its system-message advantage when all checkpoints face the same prompts? The organizer email specifies candidate log-likelihood and an additional standard generation check. It leaves the exact candidate strings, length normalization, EOS treatment and reconciliation between the two evaluations unspecified. Keep the two sets of results separate. If an official scoring implementation appears, record its version and test it as a separate configuration.

## 1. Validate the reference

From the server project checkout on the Experiment 3 branch, use the same environment as the completed run. Put the accompanying helper in your working directory or import path. Run its synthetic test before starting.

```bash
ROOT="${AFRIGUARD_STORAGE:-$HOME/.afriguard-storage}"
E2="$ROOT/experiment-2/087e75bb6049afc4"
E3="$ROOT/experiment-3/8d0db818c9a3bb44"
python afriguard_label_scores.py
```

Read both `report/results.json` files and the Experiment 3 aggregate report. Use the directory and adapter hashes from those manifests. Load the original frozen 50Langs revision in NF4 with BF16 compute. Validate parentage, task, arm, step, split hashes, tokenizer and the adapter files. Reuse [reference_inputs](https://github.com/natiplays/afriguard-nlp/blob/experiment-3/experiment3_reference.py), the [existing checkpoint loader](https://github.com/natiplays/afriguard-nlp/blob/experiment-3/run_experiment2.py) and [Experiment 3 prompt builders](https://github.com/natiplays/afriguard-nlp/blob/experiment-3/run_experiment3.py). Store all new predictions and caches under a separate Experiment 4 directory.

| Model | Step | Quoted Dev generation F1 | Combined with A-458 generation |
|---|---:|---:|---:|
| Task A specialist | 458 | 0.902346 | — |
| B-parent | 458 | 0.585974 | 0.665067 |
| B-control | 573 | 0.567773 | 0.651416 |
| B-mixed | 573 | 0.561279 | 0.646546 |

Recompute these scores from existing local CSVs and check the saved generation predictions against a ten-row reload, one prompt per language. Resolve mismatches before long runs. The difference between control and mixed on quoted Dev is 0.006494. The larger 0.024695 parent-to-mixed gap includes the effect of continuing training. Check the paired intervals before drawing conclusions.

## 2. Implement the candidate scorer

Use the original-language prompt only. Keep `enable_thinking=False` explicit for the main experiment, matching training and the quoted generation scores. An omitted flag is a separate condition. Retain the original 384-token prompt budget, truncation rules, generation prefix and canonical labels. Score both `safe` and `unsafe` for A. Score all ten original category names for B on every prompt, even if A says safe. Never pass the gold intent, gold category or response to the model.

Use the helper as a scoring function inside your runner. It does not load models or datasets. Restore the original prompt builder after any variant override. Feed exactly the prefix IDs used by generation. The candidate list stays in canonical order even when the instruction lists labels in another order.

```python
from afriguard_label_scores import check_one, ranking, score_labels

labels = ["safe", "unsafe"] if task == "A" else list(ctx["CATEGORIES"])
model.eval()
# Run once on smoke examples for each task before bulk inference.
audit = check_one(model, tok, prefix_ids, labels, device=ctx["device"])
# Run these lines for each example. Save all candidate scores locally.
rows = score_labels(model, tok, prefix_ids, labels, device=ctx["device"], chunk_size=5)
winners = {key: ranking(rows, key)[0].label
           for key in ("total", "mean", "total_eos", "mean_eos")}
```

**Primary local proxy.** Sum the conditional log probabilities of all tokens in the canonical label, excluding EOS. This is a predeclared assumption. Report the three alternatives as sensitivity checks. Compute the mean over the label tokens, the sum including EOS, and the mean including EOS. They reuse the same forward passes. Do not pick a convention based on the highest Dev result.

- Encode each answer separately with no added special tokens or leading space, matching the training code. Check decoded prefix-plus-answer strings at the assistant boundary and record any differences from joint tokenization. Inspect label token counts, shared first tokens, EOS ID and prompt clipping. Exclude prompt and padding from the score.
- Use full-vocabulary FP32 log-softmax on causal logits. The last prefix position predicts the first answer token. A first-token shortcut can miss differences in later tokens.
- On smoke examples compare batched and unbatched scores, rankings and reversed candidate order. Inspect maximum token differences and any rank flips. Resolve alignment or masking errors. Reduce chunk size if needed. Keep score and cache identity tied to the checkpoint, tokenizer, exact rendered prefix, task, label token IDs, split, row, flags and scorer version. Persist scores incrementally and test interruption recovery.

## 3. Run the comparison

| Phase | GPU 0 | GPU 1 |
|---|---|---|
| Primary | B-parent, then A-458 | B-mixed, then B-control |
| Robustness | Parent and missing generation rows | Mixed and control, reusing matching outputs |

- **Primary.** Use the original quoted request on the 1,291-row holdout and all 1,200 Dev rows for each checkpoint. Report all predefined comparisons. The three finalists were previously selected by generation, so this measures the scoring change with the model fixed.
- **Robustness.** Verify the exact 300 IDs in the original `robustness-ids.csv`. Compare quoted, plain, bare-system and unseen/reordered wording on the same 300 for all three B models, with thinking explicitly disabled. The earlier final panel evaluated the continuations. Add the missing parent results. Reuse exact matching generation outputs and regenerate missing ones with standard greedy generation at 64 new tokens. Report native default separately if run. Do not compare the parent's 100-row panel directly to the children's 300-row panel.
- **Optional early checkpoints.** If time permits, score B-125 and B-250 on the original holdout with the same primary likelihood convention. Test whether a generation-selected checkpoint also wins on likelihood. Preserve the primary three-model comparison and keep this exploratory analysis separate.

## 4. Return a decision

1. For each model and scoring convention report language-averaged support-weighted F1, per-language results, category confusions and recall by intent. Compute the unmodified task metric from predicted labels using the local organizer scorer on Dev. It checks the submitted labels. The hidden likelihood implementation remains unknown.
2. Report three combined columns. Use generation for both tasks, A generation with B likelihood to isolate the B effect, and likelihood for both tasks. Use `0.25 × A + 0.75 × B` in each column. Never average generation and likelihood scores into one metric.
3. Count agreements, corrected errors, newly introduced errors and invalid generations. On rows where generation fails, report candidate accuracy separately. Forced choice always returns a class. This alone provides no evidence of format reliability. Report paired 95% intervals using 2,000 shared resamples within language, keeping A and B aligned.
4. Compare mean and worst-format F1, raw generation invalid counts, and how often EOS or normalization changes the chosen label. Report any ranking reversals. Keep B-458 if differences are inconclusive and preserve B-mixed as a reliability candidate. Favor a challenger only if its gain transfers to Dev and verification behavior is defensible. If reliability and accuracy favor different systems, retain both and explain the trade-off.
5. If likelihood and generation agree on nearly all quoted rows, skip further decoding experiments. Use the existing equal-category diagnostic and confusion tables to select the next training intervention. If format failures persist, consider a fresh one-pass mixed run from the base with the same 458 updates as Experiment 2. It isolates the format change without the additional training exposure.

Return a short report, aggregate CSVs, checkpoint hashes, settings, throughput, peak VRAM and the updated experiment log. Bundle the aggregate evidence for review. Keep raw prompts, outputs, per-ID scores, training states and weights on the server.

**Eligibility check in parallel.** The [model card](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) describes post-training without listing its full data mix. Document whether this starting checkpoint received safety-specific tuning. If unclear, prepare a precise question for the organizers. Record the thinking setting for the human-written 4–8 page ACL system paper. The organizer email gives 10 January 2027 for both the paper and model. The [Test window](https://africanlp.github.io/2027/shared-task#dates) is separate.
