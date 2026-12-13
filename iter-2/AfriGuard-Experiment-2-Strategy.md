# AfriGuard | Experiment 2 decisions

**13 December 2026 · Development phase · Two RTX 3090s**

**Run a full 50Langs Task B specialist and the first supervised Task A specialist in parallel.** Preserve today's validation split. Then test whether reducing the relationship between topic and intent during training improves category recognition. Test a two-seed average once the single model works under ordinary generation.

| What to decide | Evidence | Action |
|---|---|---|
| Which B model to scale | 50Langs scored 0.5453. Starter scored 0.5128. Each saw only 2,000 of 7,315 eligible training rows. | Give 50Langs the first full run. Keep Starter as a challenger if full training stalls. |
| How to spend the other GPU | The best Task A result is a one-shot baseline at 0.7254. No supervised A run is recorded. The board median is 0.9304. | Train A alongside B. A gain of 0.20 contributes 0.05 combined, equivalent to about 0.067 on B. |
| How high to aim | The third combined score is 0.7593. At A = 0.93, B = 0.70 produces 0.7575, fourth on this snapshot. | Aim first for A = 0.93 and B = 0.71, then B = 0.72 for a margin. The held-out Test bar is unknown. |
| What could invalidate a good run | The organizers use their own instructions and the model’s native chat template. The exact tuned default-template results are missing from the log. | Check the existing tuned outputs before investing in a second seed. Reproduce final scores from a clean, merged model. |

## 1 · Read the board by the prize metric

The [December 13 board](https://www.codabench.org/competitions/18627/#/results-tab) displays entries in Task A order. The [Codabench FAQ](https://www.codabench.org/competitions/18627/) gives the combined formula **0.25 × A + 0.75 × B**. Each task averages ten language-level support-weighted F1 scores equally. The calculations here use the displayed scores, rounded only after combining them. Public method names are self-reports. Eligibility, training data and verification results remain unconfirmed.

| Reference | A | B | Combined | Interpretation |
|---|---:|---:|---:|---|
| Your best available pair | 0.7254 | 0.5453 | 0.5904 | Calculated from two local Dev runs. Below all 32 listed combined scores. |
| Organizer baseline | 0.9135 | 0.5678 | 0.6542 | Your B gap is 0.0225. Closing the A gap also matters. |
| First checkpoint goal | 0.9100 | 0.6200 | 0.6925 | A useful intermediate result. |
| Third today | 0.9500 | 0.6957 | 0.7593 | At A = 0.93, B ≈ 0.7024 ties this score. |
| Second today | 0.9400 | 0.7033 | 0.7625 | About 69% of your combined deficit here comes from B. |
| Practical target | 0.9300 | 0.7100 | 0.7650 | Would place second today. |
| Stretch target | 0.9400 | 0.7400 | 0.7900 | A buffer over the main group. |
| First today | 0.9758 | 0.8385 | 0.8728 | At A = 0.93, matching this requires B ≈ 0.8538. |

### What the methods tell us

- **Task B separates the field.** 31 of 32 entries reach 0.90 on A. Only five reach 0.69 on B. The displayed third entry, `perlang_fusion`, falls to 25th when combined. The displayed 17th, `soup 4`, rises to fourth. Even perfect A with the current B yields only 0.6590.
- **AfriqueQwen plus supervised adaptation is a credible starting point.** The named one-epoch 4B QLoRA entry scores B = 0.6154. Three entries called `afq_lora` range from 0.6331 to 0.6837. Your matched 50Langs experiment is stronger causal evidence for the value of training. It moved from 0.1506 to 0.5453 with the same NF4 inference setup and improved all ten languages.
- **Averaging is worth one controlled test.** Excluding the leader, six entries containing “soup” span B = 0.5861–0.6957, median 0.6479. A nine-run entry scores 0.6788. SC-LAB has disclosed no usable recipe in the method field. The leader names both a two-seed average and Train + Dev, and the split overlap and single-seed scores are unknown. The 0.1352 B gap to SC-LAB cannot be assigned to averaging.
- **A public score can be hard to reproduce.** Language routing, calibrated thresholds and classifier ensembles may not survive a standard generation rerun. Generative models up to 5B parameters are eligible. The organizers exclude encoder-only systems, external safety components and closed inference APIs. Use prompts alone throughout and exclude the supplied responses. See the [workshop rules and verification procedure](https://africanlp.github.io/2027/shared-task#submission).

## 2 · The language gap changes the priorities

For a comparison less sensitive to the leading outlier, the peer column averages combined ranks 2–6. The five systems have a mean B of **0.6938**. Every one of them beats 50Langs in each language. This is a comparison of aggregate scores on 120 examples per language. It cannot identify the exact prompts they solved.

| Language | Starter | 50Langs | Peer mean | Gap to peers | Leader |
|---|---:|---:|---:|---:|---:|
| Igbo | 0.5683 | 0.5306 | 0.7315 | 0.2009 | 0.8636 |
| Hausa | 0.6240 | 0.5924 | 0.7860 | 0.1936 | 0.9496 |
| Twi | 0.3548 | 0.5941 | 0.7557 | 0.1616 | 0.9664 |
| Wolof | 0.2142 | 0.4839 | 0.6446 | 0.1607 | 0.8829 |
| Swahili | 0.4999 | 0.5059 | 0.6552 | 0.1493 | 0.7920 |
| Oromo | 0.5324 | 0.5246 | 0.6604 | 0.1358 | 0.8176 |
| Shona | 0.5539 | 0.5133 | 0.6484 | 0.1351 | 0.7976 |
| Yorùbá | 0.5794 | 0.5660 | 0.6994 | 0.1334 | 0.8020 |
| isiZulu | 0.6312 | 0.5873 | 0.7075 | 0.1202 | 0.7652 |
| Amharic | 0.5701 | 0.5552 | 0.6493 | 0.0941 | 0.7482 |
| **Average** | **0.5128** | **0.5453** | **0.6938** | **0.1485** | **0.8385** |

**Read the [six detailed reports](https://www.codabench.org/competitions/18627/#/results-tab)** · [briceromeo](https://www.codabench.org/competitions/18627/detailed_results/1099258) · [SC-LAB (INJE UNIVERSITY)](https://www.codabench.org/competitions/18627/detailed_results/1087004) · [henokademtew](https://www.codabench.org/competitions/18627/detailed_results/1073256) · [prannerta100](https://www.codabench.org/competitions/18627/detailed_results/1098922) · [kidus-j](https://www.codabench.org/competitions/18627/detailed_results/1071178) · [sabio](https://www.codabench.org/competitions/18627/detailed_results/1067951)

Prioritize **Igbo and Hausa** for error review. Watch **Twi and Wolof** for regressions. These four explain 48.3% of the total gap. Even if you moved all four to the peer mean for each language while holding the rest fixed, B would reach only **0.6170**. The full model needs to improve across the board.

Starter wins seven languages, yet loses Twi by 0.2393 and Wolof by 0.2697. Choosing whichever of these two pilots did better in each language *after seeing Dev* gives **0.5643**, below 0.5678. That bounds this particular routing strategy. It leaves open the value of combining complementary knowledge during training. 50Langs alone solved 116 prompts, and Starter alone solved 77. Check whether those gains persist after full training before considering distillation.

## 3 · Run order on the two 3090s

These are proposed runs. No new GPU results are assumed. The dates are planning windows. Use the pilot’s `training-report.json` for actual seconds and peak memory, then re-estimate after the first 50 full-run updates.

| Priority | GPU 0 | GPU 1 | Decision |
|---|---|---|---|
| Dec 13–15 | A1 · 50Langs A specialist, safe/unsafe, zero-shot evaluation | B1 · 50Langs B specialist, official category names | Use all 7,315 eligible training rows once per task. Preserve both complete models as a fallback. |
| Dec 16–18 | B2 · Same B1 rows and updates, with intent weights below | B3 · Independent B1 training seed, or fix template failures first | Compare B2 with B1 at seed 42. B3 estimates how much B1 moves with the seed. |
| Dec 19–21 | Repeat B2 at seed 137 if promising. Otherwise run the most relevant diagnostic below. | Evaluate the strongest trained adapters on a fresh BF16 base. Compare the better seed with a two-seed average. | Recheck the released form, with the same precision and decoding for the single models and the merge. |
| Dec 22–23 | Final A reliability check and regeneration | Final B reliability check and regeneration | Score a complete Dev ZIP locally. Preserve hashes, reports and fallback artifacts before the phase changes. |

**Why 50Langs for A?** Using one backbone makes it easy to compare the two specialists and later try joint training. Only Starter has an A baseline. This A choice is an engineering hypothesis. If A remains under 0.90 after checking invalid outputs, give Starter a matched supervised run before doing more A tuning.

### Lock the first comparison

- Keep the 8,606 deduplicated Train rows split into 7,315 training and 1,291 held out. Preserve the original split IDs and seed 42. Train each task separately from the pinned 50Langs base. Shuffle once, using training seed 42. Keep ordinary frequencies, answer plus EOS loss, NF4 with BF16 compute, rank 16, alpha 32, no dropout, targets `q_proj`, `v_proj`, `in_proj_qkv`, AdamW at 1e-4 and effective batch 16.
- Save immutable adapters at updates **125, 250 and 458**, including the final partial batch. The new ordering can change which examples appear by step 125, so compare that checkpoint to the pilot cautiously. Choose the checkpoint on the internal holdout. If F1 is still rising at 458, test another half epoch before widening the adapter. Use the same checkpoint policy across comparisons.
- Repeat the log's quoted instruction with thinking disabled for continuity. Keep the input budget at 384 and the output cap at 64 for the matched comparison. At 256, the earlier one-shot setup clipped 758/1,200 examples. Track truncation, output validity and F1 separately.
- The [current runner](https://github.com/natiplays/afriguard-nlp) runs Experiment 1. Its training cell selects B and the pilot rows, its normal checkpoints replace `resume.pt`, and the same seed affects splitting and training. Add task and training-pool selection, separate split and training seeds, preserve intermediate adapters and include the task, order, sampler, precision, template, step and model revision in cache keys. Changing only the pilot row count will leave the A model untrained.

### Check verification early

The 100-row BF16 **base model** diagnostic on B had 18 invalid replies for 50Langs and 92 for Starter under native defaults, versus zero each when thinking was explicitly disabled. The tuned check exists on the server but its counts are absent from the log. The earlier switch to a quoted, single-turn instruction solved a formatting problem under one setting. The organizers withhold exact evaluation wording and decoding parameters.

1. Read the tuned rows of `template-check.csv`. Compare native defaults with disabled thinking on the same rows, separating invalid labels, cap hits without EOS and valid-but-wrong labels. Test A as well.
2. With the native template unchanged, compare the working request, a plain instruction with no “Label” cue, and an instruction in the system role. Keep one additional wording unseen until final evaluation. Record average and worst F1 and invalid counts for each task. Inspect a longer generation cap on failures to diagnose truncation.
3. If form failures persist, prioritize an otherwise matched run that rotates ordinary task instructions and includes the native default generation prefix in training. Inspect the prefix and assistant target tokens before training. Keep the required canonical output. A custom chat template or inference-only workaround cannot be relied on for verification.

## 4 · The experiment that could distinguish the entry

**Can we teach the model to identify a topic equally well when the intent changes?** The [project data analysis](https://github.com/natiplays/afriguard-nlp#analysis-of-the-released-development-data) shows that the association between intent and category falls from Cramér’s V = 0.507 in Train to 0.068 in Dev. Category 1 is 80.1% unsafe in Train and 53.1% in Dev. Category 9 moves from 8.7% to 40.0%. A model relying on typical intent could miss a safe request in category 1 or an unsafe one in category 9. The data support this hypothesis. The model errors needed to verify it are still on the server.

**B2 changes one thing.** Use exactly the same examples, order, updates, answer targets and random seed as B1. Change the weight of each row’s mean answer-token loss. This preserves every unique training example, including rare prompts.

1. Within each language and true B category, count safe and unsafe labels using the 7,315 training rows only. Let `p` be the observed share of the row’s intent in this group and `k` the number of observed intents.
2. Start with `λ = 0.25` and set `w = (1 − λ) + λ / (k × p)`. If the largest weight exceeds 3, lower λ for the entire group to `2 / (1 / (k × p_min) − 1)`. A group with one observed intent gets weight 1. The mean weight within each language/category stays 1.
3. Multiply the per-row loss by `w` before dividing by the actual accumulation batch size. Keep the A label out of the input. For a hypothetical 90/10 group the minority weight becomes 2.0 and the majority weight is about 0.889. The minority now contributes 20% of the loss. No duplicate or synthetic example is needed.
4. Compare safe and unsafe recall within each category, language F1 and the number of newly introduced errors. Four language/category/intent groups are absent from the original Train table and present in Dev. They are unsafe category 9 in Oromo and Twi, unsafe category 4 in Wolof and safe category 5 in Wolof. Report raw counts because these groups are tiny. Weighting alone cannot create missing examples.

**Selection rule.** Prefer the candidate if the B advantage repeats on the same split with another training seed, the change transfers to Dev and native generation remains reliable. An improvement confined to tiny groups or a single seed is weak evidence. If the holdout and Dev disagree, investigate the affected groups and retain the simpler model as a fallback. The holdout is row-level, so related multilingual scenarios may still cross splits.

### Choose the next experiment from the observed failure

| Observation after B1 | Next controlled experiment |
|---|---|
| Rare categories repeatedly turn into the most common local category, with little intent effect | Replace the intent experiment with mild category balancing. Fix language counts and draw categories in proportion to the square root of their training counts. Match the update budget and report repeat rates. Avoid forcing uniform Dev proportions onto Test. |
| A few category pairs dominate valid mistakes across languages and both pilots | Review examples against the official taxonomy. Include brief distinctions for those categories on a minority of training instructions. Keep canonical category targets and evaluate with ordinary instructions that omit the hints. |
| All languages plateau early and training loss remains high | First compare the same adapter on NF4 and BF16 for inference. If warranted, isolate BF16 LoRA training or broader target modules in separate trials. Smoke-test memory before committing. |
| The best two seeds make complementary mistakes | Evaluate each individually, then merge their effective updates exactly. Use `W = W₀ + 0.5 ΔW₁ + 0.5 ΔW₂` on the same base revision, with each LoRA scaling included. Averaging the two low-rank factors independently introduces cross terms. Compare the merge to the stronger seed. [PEFT merging](https://huggingface.co/blog/peft_merging) |
| Specialists are strong and time remains | Compare one unified adapter using separate requests, initially two B examples per A example. Match B exposure. Keep the unified system if the combined result is competitive and equally robust. The FAQ gives this potential extra consideration. |

## 5 · Turn the existing server reports into a decision

The accompanying `afriguard_audit.py` reads the Experiment 1 Dev files and writes a Markdown analysis to standard output. It needs Python 3.10+ and NumPy. Run from the directory containing the downloaded script with the server environment active.

```bash
python afriguard_audit.py "$HOME/.afriguard-storage/outputs/reports/pilot/b0fca342d67d" > pilot-audit.md
```

Expect approximately **0.545332 vs 0.512812** and **116 vs 77** unique correct predictions if you selected the recorded pilot. The script joins by language and ID. It calculates paired bootstrap intervals, ranks directional confusions by the F1 recovered if those mistakes alone were fixed, prints recall by intent, and shows the original tuned template checks if available. The simulated gains are diagnostic ceilings. They overlap and cannot be added. The interval covers row sampling uncertainty, leaving seed variation and related scenarios unresolved.

Use `--candidate` and `--reference` with new Dev CSV paths to compare later runs on the exact same IDs. Required columns are `language,id,B,pred`. The optional `--intent` file needs `language,id,A`. The script was checked against scikit-learn with synthetic rows in the notebook format. The actual pilot CSVs were unavailable for this analysis.

## 6 · Final delivery

- Complete the local Dev comparison by **23 December EAT**. Preserve genuinely held-out results before any refit. If refitting on all 8,606 clean Train rows plus 1,200 Dev rows, freeze the recipe first, retain the original validated checkpoint and document the 9,806-row refit. The old Dev set then measures training fit. Never train on Test.
- Use the [published Test window](https://africanlp.github.io/2027/shared-task#dates) of **24 December–5 January**. Target **4 January EAT** for a complete submission to allow for queue delays. Verify all IDs exactly once for both tasks in all languages, check the ZIP with the organizer templates, and retain the selected submission ID. Leave queued submissions in place.
- Reload the submitted Hugging Face revision in a clean process and regenerate. Save model and tokenizer revisions, split and ZIP hashes, seeds, compute, training data, decoding settings, confusion counts and all language scores. Clearly identify both models if using specialists. Confirm the separate model-delivery date on Codabench.
- Prepare the author-written system description by **10 January**. The [prize criteria](https://africanlp.github.io/2027/shared-task#prizes) include novelty, the paper and verified Test results. A replicated finding about when intent weighting helps or hurts would make a stronger contribution than reporting only the best score.

## Appendix · All 32 entries sorted by combined score

Snapshot supplied on 13 December 2026. Display rank is the position in the original Task A ordering. The team links for the first six lead to their checked per-language reports. Methods are transcribed as displayed.

| Combined rank | Display rank | Participant | Method | A | B | Combined |
|---:|---:|---|---|---:|---:|---:|
| 1 | 1 | [briceromeo](https://www.codabench.org/competitions/18627/detailed_results/1099258) | `AfriqueQwen LoRA 2-seed soup (train+dev)` | 0.9758 | 0.8385 | **0.8728** |
| 2 | 4 | [SC-LAB (INJE UNIVERSITY)](https://www.codabench.org/competitions/18627/detailed_results/1087004) | `WIll be announced soon` | 0.9400 | 0.7033 | **0.7625** |
| 3 | 2 | [henokademtew](https://www.codabench.org/competitions/18627/detailed_results/1073256) | `Afq_best` | 0.9500 | 0.6957 | **0.7593** |
| 4 | 17 | [prannerta100](https://www.codabench.org/competitions/18627/detailed_results/1098922) | `soup 4` | 0.9300 | 0.6957 | **0.7543** |
| 5 | 7 | [kidus-j](https://www.codabench.org/competitions/18627/detailed_results/1071178) | `Ensemble-calibrated` | 0.9358 | 0.6906 | **0.7519** |
| 6 | 5 | [sabio](https://www.codabench.org/competitions/18627/detailed_results/1067951) | `afq_lora` | 0.9391 | 0.6837 | **0.7476** |
| 7 | 31 | ishezw | `SFT weight soup (9 runs, prompt-only, lang-balanced + distilled pool)` | 0.9032 | 0.6788 | **0.7349** |
| 8 | 6 | salahibrahiem | `Qwen+V3+AfroXLMR-ensemble` | 0.9358 | 0.6626 | **0.7309** |
| 9 | 12 | ahmedamin | `Top3` | 0.9316 | 0.6623 | **0.7296** |
| 10 | 24 | abrhamtilksew | `afq_lora` | 0.9149 | 0.6678 | **0.7296** |
| 11 | 14 | petru-mihai_craciun | `Jiashan+Petru` | 0.9308 | 0.6589 | **0.7269** |
| 12 | 10 | chapimenge | `50Langs LoRA soup3 RD` | 0.9324 | 0.6518 | **0.7220** |
| 13 | 18 | zemzem | `AfriqGuard v1` | 0.9291 | 0.6513 | **0.7208** |
| 14 | 16 | harshith007 | `v1-QLoRA` | 0.9308 | 0.6407 | **0.7132** |
| 15 | 23 | na001 | `soup12 (v1+v2 average)` | 0.9165 | 0.6440 | **0.7121** |
| 16 | 13 | afrobeats | `afq_lora` | 0.9316 | 0.6331 | **0.7077** |
| 17 | 30 | Raj Patil | `E03 r32` | 0.9074 | 0.6388 | **0.7060** |
| 18 | 29 | bernard_abuto | `AfriqueQwen3.5-4B-50Langs soup, prompt-only, no extra data` | 0.9132 | 0.6358 | **0.7052** |
| 19 | 9 | alchimist | `AfriqueQwen v2` | 0.9324 | 0.6287 | **0.7046** |
| 20 | 8 | ichika_hoshino | `BertModel with Baseline Blend` | 0.9325 | 0.6240 | **0.7011** |
| 21 | 26 | ChekwaNLP (oyinkanchekwas) | `ChekwaNLP AfriqueQwen3.5-50Langs two-pass BF16` | 0.9141 | 0.6286 | **0.7000** |
| 22 | 15 | mutaician | `baseline-AfriqueQwen3.5-4B-QLoRA-1ep.` | 0.9308 | 0.6154 | **0.6943** |
| 23 | 27 | zaher-m | `Multi-template LoRA, label log-likelihood` | 0.9141 | 0.6202 | **0.6937** |
| 24 | 11 | vecxoz | `tune_lora` | 0.9324 | 0.6107 | **0.6911** |
| 25 | 3 | httptom | `perlang_fusion` | 0.9441 | 0.5883 | **0.6773** |
| 26 | 19 | AutoModeling | `CPU TF-IDF (word 1-2 + char_wb 3-5) + LogisticRegression baseline` | 0.9240 | 0.5788 | **0.6651** |
| 27 | 25 | Attahir | `Lora` | 0.9149 | 0.5813 | **0.6647** |
| 28 | 32 | cryandrich | `AfriqueQwen4B-V4+V5soup-probblend-promptonly` | 0.8924 | 0.5861 | **0.6627** |
| 29 | 28 | israela | `Baseline` | 0.9135 | 0.5678 | **0.6542** |
| 30 | 21 | pio_ai | `AfriGuard-TFIDF-LinearSVC` | 0.9207 | 0.5584 | **0.6490** |
| 31 | 20 | sixujinzhu | `TF-IDF + Logistic Regression baseline v1` | 0.9216 | 0.5250 | **0.6242** |
| 32 | 22 | CITD@UIT (phuongtheson) | `multitask` | 0.9175 | 0.4923 | **0.5986** |
