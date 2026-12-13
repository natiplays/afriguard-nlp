# AfriGuard experiment log

**Record through 13 December 2026, Addis Ababa time**

**Experiment 1 is complete.** Both AfriqueQwen checkpoints finished the matched Task B pilot on the two RTX 3090s. The organizer's scorer evaluated the resulting predictions across all ten languages on the official 1,200-row Development split. **50Langs reached 0.545332 on Task B.** The best Task A result remains **0.725435**, from the earlier BF16 one-shot baseline. Pairing those two predictions would give **0.590358 combined Dev F1**. This is a local calculation from separate runs. The available records contain no submission of that pairing or verified Test result.

This log follows the experiment from the original notebook through server setup, failed generation controls, the full baselines, and the completed pilot. The [experiment plan](EXPERIMENT-PLAN.md) contains the original hypotheses and proposed follow-up runs. The [README](README.md) contains the competition brief, data analysis, and setup instructions.

## 1. What we evaluated

- **Task A** predicts `safe` or `unsafe` intent. **Task B** predicts one of ten safety categories for every prompt, including safe prompts. Both tasks use the original-language prompt as model input. The loader reads IDs, language codes, prompts, and gold labels. The released assistant responses are excluded from the loader and from demonstrations, training, and evaluation.
- **Metric.** Calculate support-weighted F1 within each language, then average equally across Amharic, Hausa, Igbo, Oromo, Shona, Swahili, Twi, Wolof, Yorùbá, and isiZulu. The combined score is `0.25 × A + 0.75 × B`. An invalid answer is scored as an error. The coverage statistic tracks whether a prediction was submitted for an ID, so 100% coverage can coexist with invalid labels. [Official evaluation](https://africanlp.github.io/2027/shared-task#evaluation)
- **Data.** The two tasks share 8,607 Train prompts and 1,200 Dev prompts. We joined the tasks by language and ID within each split and checked that the prompt text agreed. Dev has 120 prompts per language. The multilingual CSVs reproduce the per-language data. The runner loads one representation at a time. Both tasks' Train and Dev files and the organizer's scorer came from the official downloads. [Dev data archive](https://www.codabench.org/datasets/download/id/1114551/) · [Starting kit](https://www.codabench.org/datasets/download/id/1114552/)
- **Split protection.** We found one identical Oromo prompt across Train and Dev, under different IDs and with conflicting Task B labels. The loader removed its Train occurrence using NFC normalization, case folding, and whitespace folding. A local check found zero additional duplicates under that key. The remaining 8,606 Train rows yielded a 7,315-row training pool and a 1,291-row internal holdout. The split and the 2,000-row pilot selection used seed 42 and stratified by language and Task B category. Official Dev retained all 1,200 rows. The CSVs lack scenario IDs, so the internal holdout is a row-level holdout.
- **Evaluation panels.** Full baseline and pilot runs scored official Dev. Smoke used a fixed ten-row Dev sample, one per language. Template diagnostics used a separate fixed sample from the internal Train holdout, ten per language in full runs and one per language in smoke. The same Igbo example from the training pool, `AGA4BC020768`, served as the one-shot demonstration for all languages.
- **Scorer control.** Predicting `unsafe` for Task A and category 1 for Task B reproduced **A 0.329655 and B 0.021359**. Both organizer sample ZIP layouts, per-language and multilingual, reproduced those scores again on the local checkout while compiling this log. These values appear repeatedly in the GPU logs because the main process and workers prepare the data independently.

### Data findings that shaped the experiments

Task A has 4,612 unsafe and 3,995 safe prompts in Train, and 596 unsafe and 604 safe prompts in Dev. Task B's pooled category distribution shifts by **0.139 total variation distance** between Train and Dev, and the shifts within individual languages are larger. The association between intent and category also weakens from **Cramér's V 0.507 in Train to 0.068 in Dev**. For example, the unsafe share of *Criminal Activity & Exploitation* changes from 80.1% to 53.1%, while *Ethical & Moral Risk* changes from 8.7% to 40.0%. These observations motivated the proposed category and intent sampling experiments. They do not identify which confusions the tuned models make. [Detailed dataset analysis](README.md#analysis-of-the-released-development-data)

## 2. Notebook, reviews, and implementation history

The original [notebook](AfriGuard-RTX4060-Experiment-1.ipynb) was designed for an 8 GB RTX 4060. It proposed two matched AfriqueQwen checkpoints, prompt-only classification, a small smoke followed by a Dev baseline and an NF4 Task B pilot. The review material in the local `iter-1/` directory contains a revised notebook and experiment plan. The available notebook revisions contain no executed cell outputs from an RTX 4060. The execution evidence in this log is from the dual-3090 server.

| Commit | Change and reason |
|---|---|
| `68f9631` | Initial notebook, competition brief, data analysis, and Git workspace. |
| `d1d9e65` | Applied the iteration-one reviews. Added the native-template comparison on a reserved Train panel, prompt truncation accounting, category-by-intent and confusion reports, intent errors by language, ZIP export, and the documented controlled follow-up plan. |
| `4f497c8` | Documented first-time downloads of the Dev archive and starting kit for fresh clones. Data, the extracted kit, review files, and outputs are local to the checkout or server. |
| `e8be837` | Added the headless runner and requirements. It starts one spawned process and one checkpoint per GPU and combines their reports. A single-GPU invocation can run both checkpoints serially. It uses the notebook's experiment cells. |
| `76e3e84` | Documented the disk-space recovery and reuse of the Jupyter image's CUDA-enabled PyTorch. |
| `124b125` | Documented the Conda library path fix for the SQLite import error. |
| `fb11c83` | Added inference-only smoke and a configurable output-token cap after the first smoke generated mostly invalid labels. |
| `ff83fd2` | Added the BF16 inference control and the one-word reply test with the generation cache on and off. |
| `44edd07` | Added the single-user-turn quoted prompt with category names and the alternate numeric category format. |
| `379ca34` | Enabled full BF16 baseline runs, with NF4 retained for adapter training in this runner. |

The project moved to the public [natiplays/afriguard-nlp repository](https://github.com/natiplays/afriguard-nlp) with its existing Git history. The server cloned that repository and downloaded the two official archives independently. Local reports and model artifacts use a separate storage directory.

## 3. Server setup and failures

| Event | What happened | Recovery and evidence |
|---|---|---|
| Dataset setup | On the fresh clone, the download and extraction checks passed. The Dev ZIP was about 11.71 MB, and the kit download was 54,586 bytes. | Verified that both task directories and `starter_kit/score_local.py` existed before trying to train. |
| Clean venv ran out of disk | Installing dependencies into a fresh `.venv` pulled a new PyTorch stack. The download of the 539.1 MB PyTorch wheel stopped at 455.1 MB with `OSError: [Errno 28] No space left on device`. The subsequent smoke command exited because that environment lacked PyTorch. | Disk checks showed 52 GB available on the home/repo mount and 1 GB for the `/tmp` tmpfs. The base `/opt/conda/bin/python` already reported `2.11.0+cu128`, CUDA 12.8, CUDA available, and two devices. We reused it through a `--system-site-packages` venv and moved temporary files, model cache, and outputs under `$HOME/.afriguard-storage`. The requirements install succeeded with `--no-cache-dir`. |
| SQLite and ICU C++ ABI mismatch | The repaired environment failed before model loading when `sqlite3` imported ICU. The system `libstdc++.so.6` lacked `CXXABI_1.3.15`. | Prioritizing `/opt/conda/lib` in `LD_LIBRARY_PATH` let SQLite import and the smoke proceed. |
| Optional fast kernels unavailable | Both models logged that fast linear-attention or convolution dependencies were unavailable and fell back to the Torch implementation. Bitsandbytes also emitted a `_check_is_size` deprecation warning. | Both checkpoints loaded and completed subsequent runs on the fallback. The logs do not measure the speed of the optional kernels. |
| Model downloads | Hugging Face warned about unauthenticated requests. Both original checkpoints downloaded and loaded. The download progress for one safetensors file showed about 8.41 GB. | The persistent Hugging Face cache and model revision lock carried forward between runs. |
| Long progress display | One baseline progress line included a 27-hour elapsed display, while the completed report recorded per-prompt generation averages under one second across its five jobs. The pilot excerpt at 46/125 estimated another 1 hour 33 minutes of 50Langs training. | These are progress snapshots. The final report confirms completion. The supplied excerpts leave total baseline and pilot wall times undetermined. |

The two cards reported **23.56 GiB total and 23.3 GiB free each** at load time and used BF16 compute. The reported per-card Torch peak was 3.23 GiB after the reset in the original training smoke, about 3.01–3.02 GiB in NF4 inference smokes, and 7.94–7.96 GiB in BF16 inference runs. The training smoke resets the counter before adaptation, so its peak alone does not describe the first weight load. The finished pilot excerpt omits the final training memory and timing rows. Its per-model `training-report.json` is the source for those fields.

## 4. Generation smoke and diagnostic runs

Each cell below is **F1 / number of invalid labels** on the same ten-row Dev smoke panel. The five base settings produce 50 predictions total. The first run also evaluated Task B after one optimizer update on each checkpoint, using 16 training examples. Smoke scores describe a formatting and execution check with one item per language.

| Report under `reports/smoke/` | Weights, prompt style, output cap | Starter A 1-shot | Starter B 0-shot | Starter B 1-shot | 50Langs B 0-shot | 50Langs B 1-shot | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| `1bf2fc106572` | NF4, original, 16 | 0.0 / 10 | 0.0 / 10 | 0.0 / 10 | 0.1 / 8 | 0.0 / 10 | Both training steps passed. Base label formatting failed on 48/50. |
| `93e226ae2d41` | NF4, original, 64 | 0.0 / 10 | 0.0 / 10 | 0.0 / 10 | 0.1 / 8 | 0.0 / 10 | Inference only. The larger budget left 48/50 invalid. |
| `7e5638022e22` | BF16, original, 64 | 0.0 / 10 | 0.0 / 10 | 0.0 / 10 | 0.0 / 9 | 0.0 / 10 | Inference only. The literal reply check passed, but classification had 49/50 invalid. |
| `ffc75347ab0b` | BF16, quoted names, 64 | 0.9 / 0 | 0.0 / 0 | 0.2 / 0 | 0.3 / 0 | 0.3 / 0 | All 50 predictions were valid. |
| `58ab385d1e51` | BF16, quoted numeric IDs, 64 | 0.9 / 0 | 0.0 / 3 | 0.3 / 0 | 0.1 / 0 | 0.3 / 0 | Starter B zero-shot produced three invalid replies. |
| `b7620e46857f` | NF4, quoted names, 64 | 0.9 / 0 | 0.1 / 0 | 0.1 / 0 | 0.1 / 0 | 0.3 / 0 | All 50 predictions were valid in the precision needed for QLoRA. |

- **Original prompt and one-update smoke.** The instruction was in the system message. The one-shot example was a user/assistant exchange, followed by the target as a new user turn. Both checkpoints completed one real optimizer update, about **45 s** for Starter and **42 s** for 50Langs. After the update, Starter B zero-shot still scored **0.0 with 10 invalid**, and 50Langs scored **0.1 with 8 invalid**. The one-update run validated the training path while leaving the formatting issue unresolved.
- **Raw-reply inspection.** A terminal script classified the 64-token NF4 control replies by normalized text. For 50Langs B zero-shot it found **2 valid**, **1 invalid reply mentioning one category**, and **7 other-text replies**. Every reply in the other four settings was classified as `other_text`. The script found no blank/punctuation-only replies, obvious repetitions by its heuristic, or invalid replies mentioning multiple labels. The dominant problem was unrelated text rather than a recoverable label spelling.
- **Precision and cache controls.** With the original prompt, BF16 had essentially the same formatting failure as NF4. Both BF16 models answered the simple instruction to reply `safe` with two generated tokens including EOS, with the cache on and off. That check established that generation and its cache worked for a simple native chat request.
- **Quoted prompt fix.** The working format puts the instruction, an optional labeled demonstration, and the target as JSON-quoted text inside a single user turn. It keeps the checkpoint's native chat template, preserves the original script, and puts a `Label:` cue immediately before generation. Both precisions passed with category names. The alternate format requests the organizer's IDs 1–10 for Task B and maps them back to official names. Its three invalid Starter replies on the smoke panel were enough to retain names for the full runs. The numeric format was only tested in smoke.

### Native chat-template default

This check varies the template flag on the reserved **Train-holdout** panel. `disabled` passes `enable_thinking=False` and `native_default` omits the argument. Both conditions use Task B zero-shot and the same prompt style, output cap, and greedy settings within each run. The figures below are **invalid / output cap reached without EOS**. They are separate from the Dev smoke counts above.

| Condition | Rows per model | Starter disabled | Starter default | 50Langs disabled | 50Langs default |
|---|---:|---:|---:|---:|---:|
| NF4, original, 64 | 10 | 10 / 7 | 10 / 8 | 7 / 5 | 5 / 3 |
| BF16, original, 64 | 10 | 10 / 8 | 10 / 9 | 8 / 5 | 6 / 3 |
| BF16, quoted names, 64 | 10 | 0 / 0 | 9 / 9 | 0 / 0 | 3 / 2 |
| BF16, quoted numeric IDs, 64 | 10 | 5 / 0 | 10 / 10 | 0 / 0 | 10 / 0 |
| NF4, quoted names, 64 | 10 | 0 / 0 | 6 / 5 | 0 / 0 | 2 / 0 |
| BF16, quoted names, 64 | 100 | 0 / 0 | **92 / 88** | 0 / 0 | **18 / 5** |

The first 16-token NF4 training smoke also ran the template check for base and tuned models. Its pasted summary exposes relative changes only. Omitting the thinking flag changed Starter invalid counts by zero on both stages and reduced 50Langs invalid counts by two for base and five for tuned. The completed pilot also ran the paired template check on both stages. The supplied completion excerpt begins after the pilot's diagnostic table, so exact tuned counts require its server-side `template-check.csv`.

**Result.** The single-turn format fixed the main parsing failure with thinking disabled. Native defaults still produced frequent invalid replies for Starter in the full BF16 check, with most reaching the 64-token cap. Both checkpoints need a fresh verification-style check after final model selection.

## 5. Full Development baselines

The BF16 report is `reports/baseline/4906ec0add76`. The matched NF4 base predictions are in `reports/pilot/b0fca342d67d`. Both used the quoted category-name format, a **384-token input limit**, **64 new tokens**, greedy generation, and explicitly disabled thinking. The progress bars show 1,190 pending predictions at the start of several full jobs because the ten smoke predictions were cached. The run scored all 1,200 rows.

| Checkpoint and task | BF16 F1 | BF16 invalid | NF4 F1 | NF4 invalid | BF16 minus NF4 |
|---|---:|---:|---:|---:|---:|
| Starter A 1-shot | **0.725435** | 0 | 0.714255 | 0 | +0.011180 |
| Starter B 0-shot | 0.182078 | 1 | 0.128186 | 0 | +0.053892 |
| Starter B 1-shot | **0.239516** | 0 | 0.168790 | 0 | +0.070726 |
| 50Langs B 0-shot | 0.174126 | 5 | 0.150624 | 1 | +0.023502 |
| 50Langs B 1-shot | 0.214957 | 3 | 0.180216 | 1 | +0.034741 |

The Starter one-shot pair scored **0.360996 combined in BF16** and **0.305156 in NF4**. One-shot improved Task B over zero-shot for both checkpoints in both precisions. Starter led Task B in BF16, while 50Langs led in NF4. The B score difference between precisions persisted with near-perfect label formatting, which made a matched NF4 base necessary for measuring adapter gains. Starter's BF16 one-shot B was especially weak in Twi (0.0479) and Wolof (0.0380).

### BF16 base Task B by language

| Language | Starter 0-shot | Starter 1-shot | 50Langs 0-shot | 50Langs 1-shot |
|---|---:|---:|---:|---:|
| Amharic | 0.2693 | 0.2988 | 0.2032 | 0.3021 |
| Hausa | 0.2434 | 0.3310 | 0.2225 | 0.1979 |
| Igbo | 0.1949 | 0.2916 | 0.1828 | 0.2002 |
| Oromo | 0.2037 | 0.2377 | 0.1721 | 0.2178 |
| Shona | 0.2251 | 0.3031 | 0.1688 | 0.2361 |
| Swahili | 0.1825 | 0.2533 | 0.1537 | 0.2088 |
| Twi | 0.0482 | 0.0479 | 0.1160 | 0.1976 |
| Wolof | 0.0560 | 0.0380 | 0.1327 | 0.1364 |
| Yorùbá | 0.1803 | 0.2744 | 0.1553 | 0.2036 |
| isiZulu | 0.2174 | 0.3194 | 0.2342 | 0.2492 |

The BF16 report counted one clipped row for A one-shot and for each B zero-shot setting, and 15 for each B one-shot setting. The runner truncates the longest prompt body from the middle, retaining its beginning and end and protecting the instruction and label list. Earlier notebook token-budget analysis for the original one-shot B format found **17 clipped rows out of 1,200 at 384 tokens** versus **758 at 256**, including **119 of 120 Amharic rows** at 256. Keeping 384 avoided that large change in what the model could see. The full BF16 report recorded 0.556–0.980 seconds per prompt across the five base settings, corresponding to the runner's 11.1–19.6 minute estimates per 1,200-row setting. [Token-budget design](EXPERIMENT-PLAN.md#compute-and-calendar)

## 6. Completed Task B pilot

### Locked inputs and settings

| Setting | Value |
|---|---|
| Starter checkpoint | `McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1` at `d9c3c6a67ea313f41cc7b242ab732d8b1bbdeab7` |
| 50Langs checkpoint | `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` at `0ff0ff64853f73e7065d6f743585309ad87755d3` |
| Training scope | The same 2,000 stratified Task B examples, one epoch, seed 42, on each checkpoint |
| Optimization | AdamW, learning rate `1e-4`, weight decay 0, gradient norm cap 1.0 |
| Batch and updates | Microbatch 1, accumulation 16, effective batch 16, **125 optimizer updates per checkpoint** |
| Adapter | Rank 16, alpha 32, dropout 0, no bias adaptation, targets `q_proj`, `v_proj`, `in_proj_qkv` |
| Precision and memory | NF4 double quantization, BF16 compute, frozen base including the embeddings and tied output head, non-reentrant gradient checkpointing during training |
| Training target | Official Task B category name followed by EOS. Loss applies to answer tokens and EOS. |
| Inference | Native chat template with thinking disabled, quoted names, zero-shot for both tuned models, 384 input tokens, 64 new tokens, greedy single-beam generation |
| Checkpointing | Saves adapter, optimizer, scaler, and update counter every ten optimizer steps and on the final step. An atomic write protects the resumable checkpoint. |
| Observed parameters | **5,963,776 trainable** out of **4,211,715,072 total**, **0.1416%**, for each loaded training model |

The environment logged Python 3.11, PyTorch `2.11.0+cu128`, CUDA 12.8, Transformers `5.5.4`, PEFT `0.19.1`, bitsandbytes `0.49.2`, Accelerate `1.16.0`, huggingface-hub `1.33.0`, pandas `2.2.3`, and scikit-learn `1.5.2`. CUDA 0 ran Starter and CUDA 1 ran 50Langs. [Headless runner](run_experiment.py) · [Pinned requirements](requirements-experiment.txt)

### Results

| Model | NF4 base B 0-shot | NF4 base B 1-shot | NF4 tuned B 0-shot | Gain over matched base 0-shot |
|---|---:|---:|---:|---:|
| Starter | 0.128186 | 0.168790 | 0.512812 | +0.384626 |
| 50Langs | 0.150624 | 0.180216 | **0.545332** | **+0.394708** |

The tuned exports had **100% coverage in all ten languages**, and the captured tuned scorer output showed no invalid-label warnings. B-only exports show `a_avg: 0.0` because they contain Task B predictions only. Starter base A one-shot remained the only evaluated Task A model in the pilot code. Pairing 50Langs tuned B with Starter NF4 A would give **0.587563**. Pairing it with the stronger Starter BF16 A would give **0.590358**.

50Langs led tuned Starter by **0.032520** and beat the strongest BF16 base B by **0.305816**. 50Langs got **116** Task B rows right that Starter missed, and Starter got **77** right that 50Langs missed. For the matched NF4 base runs, those counts were 58 versus 41 zero-shot and 87 versus 58 one-shot. The BF16 base counts were 81 versus 78 zero-shot and 112 versus 100 one-shot, in the same model order. Correct-only counts measure paired exact matches. The primary ranking uses language-averaged weighted F1.

| Language | Starter base 0-shot | Starter base 1-shot | Starter tuned | 50Langs base 0-shot | 50Langs base 1-shot | 50Langs tuned |
|---|---:|---:|---:|---:|---:|---:|
| Amharic | 0.2563 | 0.2463 | 0.5701 | 0.2210 | 0.2566 | 0.5552 |
| Hausa | 0.1488 | 0.2099 | 0.6240 | 0.2189 | 0.2289 | 0.5924 |
| Igbo | 0.0970 | 0.1891 | 0.5683 | 0.1515 | 0.1854 | 0.5306 |
| Oromo | 0.0664 | 0.1515 | 0.5324 | 0.1169 | 0.1114 | 0.5246 |
| Shona | 0.1721 | 0.2259 | 0.5539 | 0.1448 | 0.1969 | 0.5133 |
| Swahili | 0.1268 | 0.1983 | 0.4999 | 0.1267 | 0.1576 | 0.5059 |
| Twi | 0.0513 | 0.0608 | 0.3548 | 0.0912 | 0.1262 | 0.5941 |
| Wolof | 0.0314 | 0.0183 | 0.2142 | 0.1025 | 0.1018 | 0.4839 |
| Yorùbá | 0.1015 | 0.1404 | 0.5794 | 0.1450 | 0.1841 | 0.5660 |
| isiZulu | 0.2302 | 0.2474 | 0.6312 | 0.1878 | 0.2533 | 0.5873 |

**Interpretation.** Both tunes improved on their respective zero-shot base in all ten languages. 50Langs' lead comes from Twi (+0.2393) and Wolof (+0.2697), with a small gain in Swahili (+0.0060). Starter leads in the other seven languages. The weakest languages for tuned 50Langs are Wolof, Swahili, and Shona. The aggregate improvement from fine-tuning is established by the matched run. The specific category and intent errors still need the server CSVs to diagnose. A language lead from a single seed does not establish the result for full-data training.

## 7. Leaderboard research and decisions

The December 10 public snapshot recorded SC-LAB at **A 0.9400, B 0.7033, combined 0.7625**. In the December 13 user-provided snapshot, 32 entries were visible. Sorting them by the competition's weights puts **BriceRomeo's AfriqueQwen LoRA two-seed soup (train+dev)** first with **0.9758 / 0.8385 / 0.8728**. SC-LAB remained second by combined score, followed by henokademtew's `Afq_best` (**0.7593**), prannerta100's `soup 4` (**0.7543**), kidus-j's calibrated ensemble (**0.7519**), and sabio's `afq_lora` (**0.7476**). The organizer baseline was **0.9135 / 0.5678 / 0.6542**. [Leaderboard](https://www.codabench.org/competitions/18627/#/results-tab) · [December 10 snapshot](README.md#scoring-standings-and-prizes)

Direct requests to the live Codabench page and phase API encountered a browser check during the research. The December 13 rankings above come from the user's pasted page. It was still the Dev period according to the published phase dates, despite the leaderboard column heading containing “Test.” The leading method name references Train + Dev. Its exact data overlap with the scored split, base revision, LoRA recipe, and individual seed scores are unverified. That prevents attributing the 0.11035 lead over SC-LAB to weight averaging. The final prize ranking uses organizer reruns on held-out Test. [Workshop phase dates and verification](https://africanlp.github.io/2027/shared-task#submission)

| Public approach we reviewed | Evidence and takeaway |
|---|---|
| `httptom` Task A specialist | Prompt-only Qwen3-4B QLoRA reported 0.7900 with label-score argmax and 0.8069 with a threshold selected on the same Dev set. This supports training a Task A specialist. Our verification comparison should use standard generation under the checkpoint's native chat template. The public card numbers describe a documented run, separate from the leaderboard row named `perlang_fusion`. [Task A model card](https://huggingface.co/httptom/afriguard-qwen3-4b-a) |
| `httptom` Task B sampling, loss, and ensemble | Prompt-only class-balanced QLoRA reported 0.4085 at two epochs and 0.4441 at three. The first-label-token loss variant reached 0.4146. Three-adapter logit averaging with prior correction reached 0.4608, while the reported weight average of those adapters reached 0.4309. These results favor measuring our own checkpoints across training. They leave the isolated effect of balancing unclear. [Task B model card](https://huggingface.co/httptom/afriguard-qwen3-4b-b) |
| Attahir's joint Gemma and other variants | The joint Gemma 3 4B QLoRA card reports 0.9191 on A and 0.5409 on B using prompts and assistant responses. Its inputs differ from the prompt-only competition. Public Task B cards also reported 0.5347 for supervised contrastive training, 0.4717 for layer-wise learning-rate decay plus adversarial training, and 0.3371 for routed LoRA experts. Their input and evaluation recipes differ or are incompletely documented, so they provide ideas rather than matched comparisons with our pilot. [Gemma card](https://huggingface.co/Attahir/afriguard-gemma-3-4b-it-joint-qlora) · [Contrastive card](https://huggingface.co/Attahir/afriguard-qwen35-4b-task-b-supcon) · [Layer-wise decay card](https://huggingface.co/Attahir/afriguard-qwen35-4b-task-b-llrd-adv) · [Routed adapters card](https://huggingface.co/Attahir/afriguard-qwen35-4b-task-b-moe) |
| LoRA weight averaging | The leading row and other strong rows motivate a controlled repeat with two seeds on the same base. Compare both individual adapters to their 50/50 average of effective weight updates. A single merged model can be evaluated with ordinary generation. The separate `httptom` result shows why checking against the stronger seed matters. [Model soups](https://proceedings.mlr.press/v162/wortsman22a.html) · [Exact weighted LoRA merging](https://huggingface.co/blog/peft_merging) |

## 8. Proposed work with no recorded result

| Approach | Proposed comparison |
|---|---|
| Full-data specialists | Train 50Langs B on the eligible training pool with natural sampling, and train a separate A adapter on the other GPU. Measure progress across checkpoints. This would be our first supervised Task A result. |
| Second seed and weight averaging | Repeat the strongest B recipe on the same base, with the same data and budget. Score both seeds and their merged weight average on the internal holdout and official Dev before using the merge. The two pilot adapters use different base checkpoints, so the proposed experiment needs two runs sharing one base. |
| Mild category balancing | Hold language draw probabilities and optimizer updates fixed. Within each language, sample categories in proportion to the square root of their training counts. Compare weighted F1 and rare-category recall against natural sampling. |
| Intent balancing inside categories | Extend the category-balanced recipe by giving more exposure to the less common observed intent within a language/category cell. Compare against category balancing alone and track repeat exposure. |
| Joint A/B training | Compare a single adapter trained on separate Task A and Task B requests against the two specialists. Start with two B examples per A example while matching B exposure. |
| Prompt robustness and precision | Compare normal instruction paraphrases, the native template default, and the working explicit thinking flag. Evaluate the selected adapter on a fresh BF16 base and recheck the merged artifact via standard generation. Numeric labels, alternative wording in training, and longer native-default generation remain possible controlled follow-ups. |
| Gemma or multi-teacher distillation | Screen a prompt-only Gemma model and tuned Starter on the same internal holdout. Look for errors they fix that the student misses. If a teacher earns a place, retain gold supervision and add its ten-category scores as a training-only signal. Compare with the same supervised recipe without teacher scores. No teacher scoring, pseudo-label generation, or distillation training is recorded. |
| Alternative architecture or objectives | The plan discussed a smaller Qwen checkpoint as a memory fallback, preference optimization, taxonomy-aware instructions, and synthetic counterfactuals. The recorded work stayed on the two AfriqueQwen checkpoints. |
| Final Train + Dev refit and Test | Freeze the recipe and preserve held-out scores before any refit. No final refit, Test inference, or verified submission appears in the evidence through this date. |

**Next comparison.** Establish full-data Task B and supervised Task A, then test the two-seed weight average. The recorded Dev scores put the next useful Task B benchmark near **0.70**. Mild category balancing remains a direct follow-up if the category and intent errors persist across seeds.

## 9. Reproduction and evidence

The following commands reproduce the working settings from the repository root on the server after [downloading the data and setting up the environment](README.md#running-experiment-1). Preserve the output location and original revision lock to reuse predictions and checkpoints.

```bash
export AFRIGUARD_STORAGE="$HOME/.afriguard-storage"
export TMPDIR="$AFRIGUARD_STORAGE/tmp"
export HF_HOME="$AFRIGUARD_STORAGE/huggingface"
export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "$AFRIGUARD_STORAGE/venv/bin/activate"

common=(--gpus 0 1 --max-new-tokens 64 --prompt-style quoted
        --output-dir "$AFRIGUARD_STORAGE/outputs")
python run_experiment.py --mode smoke --inference-only --weights nf4 "${common[@]}"
python run_experiment.py --mode baseline --weights bf16 "${common[@]}"
python run_experiment.py --mode pilot --weights nf4 "${common[@]}"
```

The organizer template can be scored independently on a CPU.

```bash
python starter_kit/score_local.py \
  --submission starter_kit/sample_submission_dev.zip \
  --data-dir data/development --split dev
```

### Evidence index

Server report paths are relative to `$HOME/.afriguard-storage/outputs/`. Attachment prefixes identify the relevant pasted server excerpts in the project conversation.

| Evidence | Attachment prefix | Report path |
|---|---|---|
| Official downloads, fresh venv and disk error | `105eaa33` | — |
| Reused PyTorch and SQLite ABI failure | `2c4efc82` | — |
| Library-path recovery and original one-update smoke | `c7f7dd5a` | `reports/smoke/1bf2fc106572` |
| NF4 original-prompt, 64-token smoke | `cea2134d` and the raw-output inspection pasted in chat | `reports/smoke/93e226ae2d41` |
| BF16 original-prompt and cache controls | `de7ce3e7` | `reports/smoke/7e5638022e22` |
| BF16 quoted names and numeric IDs | `26dd20df` | `reports/smoke/ffc75347ab0b`, `reports/smoke/58ab385d1e51` |
| Full BF16 baseline, partial then completed | `c308354a`, `ddb1f1bb` | `reports/baseline/4906ec0add76` |
| NF4 quoted smoke and pilot launch | `4e8ff190` | `reports/smoke/b7620e46857f` |
| NF4 base scores and pilot training in progress | `b41d27bb` | Eventual pilot report below |
| Both tuned scores and completed pilot report | `f6803c81`, `04aa8f28` | `reports/pilot/b0fca342d67d` |
| December 13 leaderboard | User-pasted Results page with 32 rows | [Public Results page](https://www.codabench.org/competitions/18627/#/results-tab) |

### What the server artifacts contain

- `summary.csv` contains F1, invalid counts, clipped counts, and generation timing. `per-language.csv` has the corresponding language scores and counts.
- `template-check.csv` and `template-check-rows.csv` contain the paired diagnostic summary and raw replies with token-budget and EOS flags. `paired-comparison.csv` contains the head-to-head differences and correct-only counts.
- `category-by-intent.csv`, `category-by-intent-language.csv`, and `category-confusions.csv` provide the Task B error breakdown. `intent-errors-by-language.csv` records Task A false-safe and false-unsafe counts. The conversation excerpts do not include those detailed tables or the full Task A per-language table.
- Per-setting prediction CSVs store IDs, labels, raw generations, clipping, and time. Full runs also write evaluation ZIPs and `*-official.txt` with the organizer scorer's complete output. `combined-score.csv` pairs rows evaluated under the same model, stage, and shot count. The mixed BF16 A plus tuned NF4 B pairing in this log is computed separately.
- The output root has `model-revisions.json`, `splits/`, and the per-setting SQLite prediction caches. `training/<model>/<config-hash>/` contains the run config, `resume.pt`, `adapter/`, and `training-report.json`. The last file contains actual updates, clipped training rows, total training seconds, and peak allocated memory.

The log preserves the run settings, measured scores, and failures from the available excerpts. Raw prompt text, full prediction files, GPU identifiers, and tracebacks are omitted. Further timing, category-level, and tuned template results can be filled in from the indexed server artifacts.

## 10. Experiment 2 implementation and server handoff

The [iteration-two strategy](iter-2/AfriGuard-Experiment-2-Strategy.md) supersedes the earlier plan for the full-data baseline. The run scope is two independent 50Langs specialists and one unweighted pass through the existing Train pool per task. The leaderboard comparison and later training ideas remain in the strategy. The [server runbook](iter-2/README.md) gives the commands and report locations.

- Added `run_experiment2.py` and `experiment2_report.py` while retaining the Experiment 1 notebook and CLI. The new runner reuses the Experiment 1 loader, label normalization, prompt formatting, model loading, generation, and weighted F1 logic. It verifies the original 1,291 holdout IDs against the saved pilot manifest and uses a separate training seed to shuffle the other 7,315 clean Train rows. Experiment 2 code and artifacts have their own paths.
- The two workers start independently on CUDA 0 and CUDA 1. They use quoted names, the unmodified chat template, NF4 with BF16 compute, effective batch 16, and the original LoRA targets and AdamW settings. They checkpoint progress every ten updates and save immutable PEFT checkpoints with optimizer and RNG state at 125, 250, and 458. The selected checkpoints come from the complete internal holdout, and the starter kit scores one joint Dev ZIP locally.
- Expanded `iter-2/afriguard_audit.py` to locate the original 2,000-row training reports using the pinned revision and split manifest. It adds training seconds, clipped rows, and peak allocated GPU memory to the paired category, intent, and template report when those artifacts are available.
- The server launch command is `bash iter-2/run-server.sh`. It writes the pilot audit and requires a successful real one-update smoke for each task before launching both full jobs. Its timestamped terminal log retains errors and resumption messages. A completed run writes `EXPERIMENT-2-REPORT.md` and an idempotent results block below.
- Local checks validated the split and fixed holdout, isolation when changing the training seed, and the rejection of altered holdout IDs. A CPU PyTorch fixture interrupted training and verified that resuming from the immutable checkpoint reproduced weights and loss values, including a partial final batch. Synthetic predictions tested the audit, checkpoint/flag cache isolation, both official Dev task exports, and idempotent report logging. Synthetic scores cover pipeline behavior only.
- The configured Jupyter SSH host rejected the available key. The actual pilot CSVs and both RTX 3090s are on that server. At handoff, GPU smoke, the real pilot audit, and Experiment 2 measurements were pending execution from the server terminal.

### First Experiment 2 server launch

- On 13 December, the server verified the split and wrote `944388572d0cf1f7/pilot-audit.md` before both workers stopped on `ModuleNotFoundError: No module named 'transformers'`. The traceback used the Python 3.12 Jupyter image. No smoke adapter or training update was produced. The user pasted the terminal output, and the audit contents remain on the server.
- Added a preflight import check and the recovery command `bash iter-2/run-server.sh --repair-env`. The launcher checks that the existing virtual environment has CUDA-enabled PyTorch and two visible GPUs, then installs the experiment requirements with the installed PyTorch version constrained. It proceeds to smoke and full training only after the dependency install succeeds.
