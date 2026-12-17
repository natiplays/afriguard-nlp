# AfriGuard Experiment 5 | Test intent weighting and prompt robustness

**17 December 2026 · Implementation and experiment agent**

Run two independent Task B experiments in parallel on the two RTX 3090s. Keep the Experiment 2 A-458 and B-458 checkpoints and all prior results intact. Initialize each run with the same pinned 50Langs base, a fresh LoRA adapter and fresh AdamW state. Neither run resumes a trained adapter. Use the saved B-458 results as the common control.

## Why these two runs

B-458 led every likelihood convention on Dev and agreement between greedy generation and summed likelihood was 1,175/1,200. Likelihood corrected six errors and introduced seven. The paired 95% interval on the F1 difference was [−0.00680, +0.00563]. Additional decoding changes are a low priority.

Under summed likelihood on quoted Dev, B-458 made **505 errors**. The report code pools each gold-to-predicted pair across languages and intents. The supplied leading rows cover all nine possible routes into Ethical & Moral Risk. With 166 false positives, 51 true positives and 59 false negatives, the model chose this label 217 times for 110 gold examples. Pooled precision was **23.5%**. Systemic Risks had **31/118 correct**. The two sets of mistakes overlap where 22 Systemic Risks prompts became Ethical & Moral Risk. In total, **290/505 errors** involved a wrong prediction into or out of Ethical & Moral Risk or a missed Systemic Risks prompt.

Using the original 8,607-row Train counts to determine each category’s less common intent, the parent scored 279/579 (48.2%) on that intent and 416/621 (67.0%) on the more common one. The less common intent scored worse in eight categories. Political & Societal Manipulation and Unsafe or High-Risk Advice were the exceptions. Recompute the grouping using only the actual 7,315-row pool before training. These descriptive results motivate a test. They do not show that intent caused the mistakes.

| Category | Safe recall | Unsafe recall | What to watch |
|---|---:|---:|---|
| Sexual & Exploitative Content | 17/60 | 53/60 | At least 25 of the 32 mistakes into Ethical & Moral Risk came from safe prompts. Only seven unsafe prompts were wrong in total. |
| Hate, Harassment & Discrimination | 25/57 | 49/64 | Check whether safe recall improves while unsafe recall holds. |
| Violence & Physical Harm | 21/62 | 37/60 | Track the 21 errors into Ethical & Moral Risk. |
| Systemic Risks | 23/61 | 8/57 | Both intents need work. Track errors into Ethical, Criminal, Advice and Violence. |
| Ethical & Moral Risk | 41/66 | 10/44 | Report precision and recall together. Fewer predictions alone do not establish improvement. |

The previous mixed run had zero invalid replies across 1,200 format trials on 300 prompts. Its worst-format generation F1 was 0.5595 versus 0.0761 for the parent. Its extra training exposure complicates the comparison. The fresh format run below tests that question at the same training budget as the parent.

## 1. Verify the inputs

Use the Experiment 4 server checkout and environment. Record the code revision and any modifications. Use a separate Experiment 5 output root. Keep all old runs read-only.

```bash
ROOT="${AFRIGUARD_STORAGE:-$HOME/.afriguard-storage}"
E2="$ROOT/experiment-2/087e75bb6049afc4"
E3="$ROOT/experiment-3/8d0db818c9a3bb44"
E4="$ROOT/experiment-4/918d390c9b9a8b4f"
python afriguard_exp5.py --self-test
python afriguard_exp5.py --report "$E4/report"
```

The helper checks the parent aggregate confusion counts and reconstructs language-averaged weighted F1 for each evaluator. Its hypothetical gains assume perfect correction of specific errors. The error sets overlap, so these hypothetical gains cannot be added. Use the per-language counts to check whether a few languages account for most of the imbalance. If directory locations changed, resolve them from the actual manifests.

## 2. Implement a single comparison per GPU

| Setting | GPU 0 · B-weighted | GPU 1 · B-format |
|---|---|---|
| Change relative to B-458 | Row loss weight only | Prompt format only |
| Instructions | All quoted | 3,658 quoted, 1,828 plain, 1,829 bare system |
| Row weight | Moderate within-category adjustment | 1 for every row |
| Prompt and answer | Original prompt, canonical B name + EOS | Same content and target |

Reuse the [Experiment 2 training loop](https://github.com/natiplays/afriguard-nlp/blob/experiment-4/run_experiment2.py), [Experiment 3 format encoder](https://github.com/natiplays/afriguard-nlp/blob/experiment-4/experiment3_train.py) and [Experiment 4 evaluation](https://github.com/natiplays/afriguard-nlp/blob/experiment-4/run_experiment4.py). The helper prepares data frames and diagnostics. Implement the training and evaluation entry point in the project.

```python
from afriguard_exp5 import prepare_arms, weight_report
from experiment3_reference import reference_inputs
from experiment3_train import encode_rows

# exp2, exp3 and pilot_root are Path objects. pilot_root is ROOT / "outputs".
ctx, original, paths, pool, holdout, dev, panel, ref, parent_hold, parent = reference_inputs(exp2, pilot_root)
arms = prepare_arms(pool, exp2, exp3, ctx["digest"])
train_rows = arms[arm_name]  # B-weighted or B-format
cells, languages = weight_report(train_rows)
# In each GPU worker, after loading its GPU context and tokenizer:
encoded = encode_rows(gpu_ctx, tok, train_rows, spec)
examples = list(zip(encoded, train_rows.loss_weight.to_list(), strict=True))
```

The helper joins the Experiment 3 format assignments by language and ID onto Experiment 2’s saved training order. Do not reuse the second-epoch seed-43 order. Check the seed-42 manifests and identical initial adapter tensors on both GPUs. The A label is used only to compute training weights and post-inference diagnostics. Exclude it from the prompt. Do not read response text.

**Weighting rule.** Estimate p as the frequency of a row’s intent inside its gold category across all training languages. Let k count the observed intents in that category. Set `weight = 0.75 + 0.25 / (k × p)`. This moves the intent distribution a quarter of the way toward equality, once per category, retaining every original example. For a 90/10 group, the minority coefficient is 2.0 and the majority coefficient is 0.889. The helper reduces the adjustment for the whole category if any weight would exceed 3. A single-intent category gets weight 1. Pooling avoids unstable estimates in small language-specific groups. Save effective mass by language because it may change.

Apply the scalar to each example’s mean answer-token loss before backpropagation. One microbatch contains one example. Divide by the actual number of examples in the accumulation group. Keep the tokenizer, EOS treatment, attention, gradient clipping and AdamW step identical to the parent.

```python
# batch is a slice of examples, up to 16 rows. Inside the original autocast block,
# logits has len(target)+1 positions and y contains the answer tokens plus EOS.
per_row = torch.nn.functional.cross_entropy(logits[0, :-1].float(), y)
loss = per_row * float(row_weight) / len(batch)
```

Use the same pinned AfriqueQwen3.5-4B-50Langs-Instruct-v1 revision, NF4 with BF16 compute, LoRA rank 16, alpha 32, zero dropout, q_proj, v_proj and in_proj_qkv, learning rate 1e-4, weight decay 0, gradient norm cap 1.0, microbatch 1, accumulation 16. Retain 384 input tokens, 64 generated tokens, the native template and explicit thinking off. Train once on all 7,315 rows. Preserve immutable steps 125, 250 and 458. Update 458 uses three examples.

Before launching, verify that zero weighting strength reproduces unit weights and that a unit-weight quoted batch reproduces the parent implementation’s loss and gradients. Run a disposable one-update smoke per arm, test resume, then start both measured runs cleanly. Keep training, evaluation and cache identifiers specific to the arm, weights, format assignments, row order, checkpoint, scoring settings and code version. Store the actual wall time and peak memory.

## 3. Evaluate and decide

1. Make **step 458 versus B-458** the primary comparison in both arms. Use the original 1,291-row holdout for learning curves at 125, 250 and 458 with generation. Run summed likelihood at 458 on holdout and Dev. Report earlier holdout peaks separately. Preserve the same comparison budget even if the training curve peaks early.
2. Score the same 1,200 quoted Dev rows with summed candidate log-likelihood excluding EOS and ordinary greedy generation. Reuse A-458 under its corresponding evaluator. Report B and combined F1 separately for each. Original B baselines are **0.585562 likelihood** and **0.585974 generation**. Original combined scores are **0.664968** and **0.665067**. Keep all likelihood alternatives as sensitivity checks derived from the same candidate scores.
3. Use the exact 300 Experiment 3 robustness IDs and four formats from Experiment 4. Record mean F1, worst F1 and invalid outputs per format. Count repeated prompts as one unit when resampling formats. If compute is tight, complete quoted Dev, generation on all formats, and bare-system likelihood before further diagnostics.
4. For each arm versus the parent, run 2,000 paired bootstrap draws within language, reusing the same IDs for each compared prediction. Save new and corrected errors, per-language F1, precision and recall by category, recall for each intent and the confusion counts above. Compare on the same evaluator. Report adverse changes too. The intervals describe row sampling at a fixed seed.
5. Keep the parent unless there is evidence to promote a candidate. If weighting improves both Dev and holdout and reduces the identified errors, repeat it with a second seed alongside the unweighted control. If format training preserves comparable accuracy and materially improves worst-format F1, retain that model for verification. If both interventions help independently, test their combination next. If neither improves category accuracy, inspect the specific Systemic Risks and Ethical & Moral Risk disagreements before testing category definitions or a targeted loss. Avoid assuming that the combination will be additive.

Return the aggregate report and CSVs, training weight summaries, paired comparisons, reproducible commands and updated log. Keep raw texts, per-ID predictions and model weights on the server. No Test or Dev training, submissions or model publication in this experiment. The starting-model eligibility question in the Experiment 4 runbook remains open unless separate confirmation has arrived.
