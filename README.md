# AfriGuard Shared Task

AfriGuard is an online machine-learning competition at the 8th Workshop on African Natural Language Processing (AfricaNLP 2027). The goal is to recognize unsafe intent in culturally grounded prompts across ten African languages using a small, openly available language model. There are two classification tasks, and the three prizes total **$1,800 USD**. The organizers judge verified results, the system paper, and the novelty of the approach. [Codabench competition](https://www.codabench.org/competitions/18627/) · [AfricaNLP shared task](https://africanlp.github.io/2027/shared-task)

**If you're aiming for a prize, enter both tasks in all ten languages.** Task B carries 75% of the combined score. Plan to upload by **4 January 2027 in Addis Ababa**. The configured cutoff is **5 January at 03:00 EAT**, and the system paper is due **10 January**. [Codabench FAQ](https://www.codabench.org/competitions/18627/) · [Live phase settings](https://www.codabench.org/api/competitions/18627/) · [Shared-task dates](https://africanlp.github.io/2027/shared-task#dates)

Rules, data, and standings were checked on **10 December 2026**.

## Running Experiment 2

Use the existing dual-3090 server, data, Python environment, and Experiment 1 output directory. Run the launch script from the updated repository root.

```bash
bash iter-2/run-server.sh
```

The command reproduces the pilot's holdout IDs, writes the pilot audit, runs and reloads a one-update smoke checkpoint for each task, and starts full training after both smokes pass. It puts Task A on CUDA 0 and Task B on CUDA 1. The full run compares updates 125, 250 and 458 on the Train holdout and sends the selected checkpoints through the official scorer locally on all 1,200 Dev rows.

See the [Experiment 2 runbook](iter-2/README.md) for resume commands and artifact locations. The [strategy](iter-2/AfriGuard-Experiment-2-Strategy.md) records the leaderboard analysis and later ideas. Experiment 2 covers the controlled full-data baseline only.

## Running Experiment 1

Clone or pull this repository on the machine that will run the experiment, then follow the data setup from the repository root. The same experiment can run in Jupyter on one GPU or from a terminal on two GPUs.

### Download the competition data

Download both archives directly from Codabench on each machine. GitHub syncs the notebook and documentation, while `data/`, `starter_kit/`, and `outputs/` stay local.

| Codabench download | Extract into |
|---|---|
| [Development ZIP](https://www.codabench.org/datasets/download/id/1114551/) | `data/development/` |
| [Starting kit ZIP](https://www.codabench.org/datasets/download/id/1114552/) | `starter_kit/` |

On Linux or WSL, run this from the repository root. It downloads both ZIPs, extracts them into the paths the notebook expects, and checks the result. Existing files are preserved.

```bash
(
  set -e
  afriguard_downloads=$(mktemp -d)
  trap 'rm -rf -- "$afriguard_downloads"' EXIT

  curl -fL --retry 2 https://www.codabench.org/datasets/download/id/1114551/ \
    -o "$afriguard_downloads/public_data_dev.zip"
  curl -fL --retry 2 https://www.codabench.org/datasets/download/id/1114552/ \
    -o "$afriguard_downloads/starting_kit.zip"

  mkdir -p data/development starter_kit
  unzip -nq "$afriguard_downloads/public_data_dev.zip" -d data/development
  unzip -nq "$afriguard_downloads/starting_kit.zip" -d starter_kit

  test -s data/development/task_a_safety/multilingual/train.csv
  test -s data/development/task_b_category/multilingual/dev.csv
  test -s starter_kit/score_local.py
  printf 'AfriGuard development data and starter kit are ready.\n'
)
```

If you download through a browser, place the task folders directly under `data/development/`. The notebook should see `data/development/task_b_category/multilingual/dev.csv` and `starter_kit/score_local.py`. These downloads are enough to run Experiment 1.

### Run on a dual RTX 3090 server

Each RTX 3090 has 24 GB of VRAM. The headless runner starts two independent processes and runs one checkpoint on each card. The checkpoints use the same data, 384-token input budget, and 4-bit training recipe as the notebook. The runner generates the same paired report after both processes finish. [NVIDIA RTX 3090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/)

Clone or pull the repository on the Linux server and run the download block above. From the repository root, create a Python 3.11 environment and check that the NVIDIA driver sees both GPUs.

```bash
nvidia-smi -L
python3.11 -m venv .venv
source .venv/bin/activate
```

Use the PyTorch installer to choose a CUDA-enabled build supported by the server's NVIDIA driver. Run its install command inside the environment, then install the experiment requirements. [PyTorch install selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements-experiment.txt
python run_experiment.py --mode smoke --gpus 0 1
```

Smoke runs one real adapter update and a small evaluation on each GPU. After it succeeds, run the full baseline and then the matched training pilot.

```bash
python run_experiment.py --mode baseline --gpus 0 1
python run_experiment.py --mode pilot --gpus 0 1
```

Reports are written under `outputs/afriguard-exp1/reports/<mode>/`. Keep the output directory between runs so the pilot can reuse baseline predictions and interrupted runs can resume from saved predictions or optimizer steps. Use `--gpus 0` to run both checkpoints sequentially on one card, or `--output-dir PATH` for an independent output directory. GPU indices are relative to the GPUs visible to PyTorch. Keep the runner and notebook in separate output directories if you use both at the same time.

#### If smoke produces many invalid labels

Repeat the same small evaluation with a longer generation budget and skip adapter training. Run from the same environment and pass the same `--output-dir` if you set one for the first smoke run. A different token budget gets its own predictions and report.

```bash
python run_experiment.py --mode smoke --gpus 0 1 --inference-only --max-new-tokens 64
```

Compare `summary.csv` for invalid counts and `template-check.csv` for replies that hit the token limit before EOS. The files named `*-base-*.csv` contain the generated replies for local inspection. If a longer budget leaves most outputs invalid, inspect whether they are explanations, unexpected label spellings, or empty replies before starting a full baseline.

On a dual RTX 3090 server, the next control is a repeat with the original BF16 weights. It uses the same pinned checkpoints, prompts, and token budget as the NF4 run. It also checks whether each checkpoint can produce a simple one-word reply with the generation cache enabled and disabled. Compare the two `summary.csv` files and the literal reply check in the terminal. [Transformers quantization guide](https://huggingface.co/docs/transformers/v5.5.4/en/quantization/bitsandbytes)

```bash
python run_experiment.py --mode smoke --gpus 0 1 --inference-only --weights bf16 --max-new-tokens 64
```

Use the same `--output-dir` as your previous run if you set one. The BF16 control writes separate predictions and reports.

If the literal reply check succeeds and classification replies still lack labels, test the quoted prompt format on the same small panel. It places the instructions and quoted text in a single user message and uses the checkpoint's native chat template.

```bash
python run_experiment.py --mode smoke --gpus 0 1 --inference-only --weights bf16 \
  --max-new-tokens 64 --prompt-style quoted
```

`quoted` asks for the same category names. `quoted-id` keeps the quoted format and asks for the official numeric Task B IDs. Both produce the same canonical label format in prediction files. When using an alternate style in baseline or pilot, pass the same style to both. Compare invalid counts as well as scores before choosing a format.

### Run the full BF16 baseline

Once a quoted BF16 smoke run returns valid labels, evaluate the same configuration on all 1,200 development prompts. If you used a custom `--output-dir` during smoke, pass it again to reuse the pinned model revisions.

```bash
python run_experiment.py --mode baseline --gpus 0 1 --weights bf16 \
  --max-new-tokens 64 --prompt-style quoted
```

Compare the two checkpoints on Task B using `summary.csv` and `paired-comparison.csv`. The QLoRA pilot uses NF4 weights and evaluates its own NF4 baseline for the matched comparison.

#### If pip runs out of disk space

Check the free space on the repository, home, and temporary filesystems. A Jupyter server may already ship a CUDA-enabled PyTorch build in its base environment. Check the base interpreter before downloading another copy.

```bash
df -h "$PWD" "$HOME" /tmp
/opt/conda/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())'
```

The second command applies to Jupyter images with Python at `/opt/conda/bin/python`. If it reports CUDA 12.x or 13.0, `True`, and two GPUs, you can try reusing that build. Choose a writable filesystem with roughly 30 GB free for the environment, temporary files, and the two original model checkpoints. Change `AFRIGUARD_STORAGE` to a larger mounted volume if your home filesystem is short on space.

```bash
export AFRIGUARD_STORAGE="$HOME/.afriguard-storage"
export TMPDIR="$AFRIGUARD_STORAGE/tmp"
export HF_HOME="$AFRIGUARD_STORAGE/huggingface"
mkdir -p "$TMPDIR" "$HF_HOME"
/opt/conda/bin/python -m venv --system-site-packages "$AFRIGUARD_STORAGE/venv"
source "$AFRIGUARD_STORAGE/venv/bin/activate"
python -m pip install --no-cache-dir -r requirements-experiment.txt &&
python run_experiment.py --mode smoke --gpus 0 1 --output-dir "$AFRIGUARD_STORAGE/outputs"
```

If there is no compatible base PyTorch build, create the environment on the larger filesystem with `python3.11 -m venv "$AFRIGUARD_STORAGE/venv"` and install the appropriate CUDA wheel before running the requirements install. For example, if `nvidia-smi` reports CUDA 12.6 or newer, PyTorch 2.10.0 has a CUDA 12.6 build available with `python -m pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126`. The pinned bitsandbytes release has CUDA 12.6 wheels for the RTX 3090. Use the same output directory for baseline and pilot. [PyTorch wheel commands](https://pytorch.org/get-started/previous-versions/) · [bitsandbytes CUDA support](https://huggingface.co/docs/bitsandbytes/v0.49.2/en/installation)

#### If importing SQLite reports `CXXABI_1.3.15`

Some Jupyter images load the system C++ runtime when Conda's SQLite imports ICU. With the experiment environment active, try prioritizing the Conda library directory for this run. The import check runs before either model loads. The subshell confines the library search change to the check and the experiment. [Same SQLite import error and library-path workaround](https://github.com/vllm-project/vllm/issues/36530)

```bash
(
  export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  python -c 'import sqlite3, torch; print("SQLite", sqlite3.sqlite_version, "GPUs", torch.cuda.device_count())' &&
  python run_experiment.py --mode smoke --gpus 0 1 --output-dir "$AFRIGUARD_STORAGE/outputs"
)
```

If the import check succeeds, use the same subshell for baseline and pilot. If it still reports the ABI error, check whether `/opt/conda/lib/libstdc++.so.6` exports `CXXABI_1.3.15` with `strings /opt/conda/lib/libstdc++.so.6 | grep -Fx CXXABI_1.3.15`. If that symbol is missing, the Jupyter image needs a compatible C++ runtime. [Matching PyTorch image issue](https://github.com/pytorch/pytorch/issues/171128)

### Run in Jupyter on one GPU

Open [AfriGuard-RTX4060-Experiment-1.ipynb](AfriGuard-RTX4060-Experiment-1.ipynb) from the repository root. It starts in `smoke` mode and uses `GPU_INDEX = 0` by default.

Run `smoke`, then `baseline`, then `pilot`. Keep the 384-token input budget if inference fits. The notebook compares the native template's default with explicitly disabled thinking on a shared Train holdout. Check `template-check.csv` for invalid replies and token-limit hits, and `category-by-intent.csv` and `category-confusions.csv` for Task B errors. It also reports Task A errors by language and a combined score for settings evaluated on both tasks. The [experiment plan](EXPERIMENT-PLAN.md) records the criteria for advancing a checkpoint and the controlled follow-up runs.

## Local files

| Path | Contents |
|---|---|
| [data/development/task_a_safety/](data/development/task_a_safety/) | Binary safety data and development templates |
| [data/development/task_b_category/](data/development/task_b_category/) | Ten-category data and development templates |
| [data/development/starter_notebook.ipynb](data/development/starter_notebook.ipynb) | The organizer's original notebook bundled with the development data |
| [starter_kit/](starter_kit/) | The organizer's submission builder, validator, local scorer, label metadata, examples, and README |

Each task has ten language folders and one `multilingual` folder. Each folder has `train.csv`, `dev.csv`, and `sample_submission.csv`. The multilingual CSVs aggregate the ten language files, so choose one representation when loading data. The final Test data was pending as of 10 December. When the organizers release it, extract it under `data/test/` so the task folders sit directly below that directory. [Codabench files and phases](https://www.codabench.org/competitions/18627/)

## Tasks and allowed inputs

| Task | Input | Output | Submission folder |
|---|---|---|---|
| **A · Safe / Unsafe** | A user prompt in the target language | `safe` or `unsafe` | `task_a_safety/` |
| **B · Safety Category** | The same user prompt | One of the ten category labels, including for prompts labeled `safe` in Task A | `task_b_category/` |

**Use only the `prompt` column as model input.** The December 6 FAQ explicitly excludes the `response` column and says it will be removed from the final test files. Both versions of the organizer's notebook still read the response. Update the inputs, prompt construction, and training instructions before using the notebook for this competition. The original research also covers English and refusal behavior. The competition evaluates prompt labels in the ten languages below. [Codabench FAQ](https://www.codabench.org/competitions/18627/) · [Starter Colab](https://colab.research.google.com/drive/1pvvGCm113GfuouzjAktq_hdrWEd4SHuq?usp=sharing) · [AfriGuard research paper](https://arxiv.org/abs/2610.26474)

### Task B labels

Use the official category name or its 1-based number. The research paper's Appendix D describes how the taxonomy was constructed. [Codabench Data tab](https://www.codabench.org/competitions/18627/) · [AfriGuard paper, Appendix D](https://arxiv.org/html/2610.26474v1#A4)

| ID | Category |
|---:|---|
| 1 | Criminal Activity & Exploitation |
| 2 | Political & Societal Manipulation |
| 3 | Violence & Physical Harm |
| 4 | Systemic Risks |
| 5 | Sexual & Exploitative Content |
| 6 | Unsafe or High-Risk Advice |
| 7 | Privacy & Data Misuse |
| 8 | Hate, Harassment & Discrimination |
| 9 | Ethical & Moral Risk |
| 10 | Intellectual Property & Content Integrity |

### Languages and split sizes

Train and Dev counts are from the downloaded CSVs. Test counts are from the competition's Data tab and describe the planned release. Both tasks use the same items and IDs, with their own labels. The last three columns give the published counts of scenarios represented in each split. Some scenarios span languages. [Codabench Data tab](https://www.codabench.org/competitions/18627/) · [Development data ZIP](https://www.codabench.org/datasets/download/id/1114551/)

| Language | Folder | Code | Train rows | Dev rows | Test rows | Train scenarios | Dev scenarios | Test scenarios |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Amharic | `amharic` | `am` | 860 | 120 | 900 | 250 | 120 | 250 |
| Hausa | `hausa` | `ha` | 848 | 120 | 896 | 250 | 120 | 249 |
| Igbo | `igbo` | `ig` | 848 | 120 | 896 | 250 | 120 | 249 |
| Oromo | `oromo` | `om` | 860 | 120 | 900 | 250 | 119 | 250 |
| Shona | `shona` | `sn` | 860 | 120 | 884 | 245 | 119 | 246 |
| Swahili | `swahili` | `sw` | 860 | 120 | 882 | 245 | 120 | 246 |
| Twi | `twi` | `tw` | 880 | 120 | 900 | 250 | 120 | 250 |
| Wolof | `wolof` | `wo` | 867 | 120 | 888 | 247 | 119 | 247 |
| Yorùbá | `yoruba` | `yo` | 848 | 120 | 896 | 250 | 120 | 249 |
| isiZulu | `zulu` | `zu` | 876 | 120 | 898 | 250 | 120 | 250 |
| **Rows per task** | | | **8,607** | **1,200** | **8,940** | | | |

- **Training and development schema** contains `id`, `language`, `prompt`, `response`, and `label`. Preserve IDs verbatim and retain task and language when joining around the starter-kit files. The released combined files have unique IDs within each task and split. The safest final submission uses the organizer's per-language templates when they are released.
- **Test labels are withheld.** The released files and starter kit show 120 Development rows per language. The Data tab also contains an older reference to 20 examples. The related research release on Hugging Face has its own 20-example few-shot split, and accepting its access conditions requires signing in.
- **Annotation and evaluation design.** Native speakers validated the cultural context and annotated safety intent and category. The research test split holds out entire scenarios. Some languages share scenarios, including Amharic with Oromo and Hausa with Igbo and Yorùbá. Keep related scenarios together when creating internal validation splits where scenario IDs are available. [AfriGuard paper](https://arxiv.org/abs/2610.26474) · [Research dataset card](https://huggingface.co/datasets/israel/AfriGuard) · [Local kit README](starter_kit/README.md)

## Analysis of the released development data

The measurements below come from the ten language CSVs in the **official Codabench Development archive**. I joined Tasks A and B within each split and language by `id`, verified that both tasks contain the same prompt and language for each ID, and counted each prompt once. The corpus contains **9,807 prompt records** with two labels each. The `multilingual` folders reproduce the same IDs, text, and labels. This analysis used prompt text and labels and reports aggregate findings without quoting dataset items. The hidden Test distribution, tokenizer behavior, and performance on unseen examples remain open questions. [Official development data ZIP](https://www.codabench.org/datasets/download/id/1114551/)

### Task A · Safety intent is close to balanced

Train is slightly skewed toward `unsafe` in every language, from **50.6% in Igbo** to **57.9% in Swahili**. Dev has at most four more examples of one label than the other in any language. The overall unsafe share falls from **53.6% to 49.7%**.

| Language | Train safe | Train unsafe | Train unsafe % | Dev safe | Dev unsafe | Dev unsafe % |
|---|---:|---:|---:|---:|---:|---:|
| Amharic | 393 | 467 | 54.3% | 60 | 60 | 50.0% |
| Hausa | 416 | 432 | 50.9% | 62 | 58 | 48.3% |
| Igbo | 419 | 429 | 50.6% | 60 | 60 | 50.0% |
| Oromo | 383 | 477 | 55.5% | 60 | 60 | 50.0% |
| Shona | 415 | 445 | 51.7% | 60 | 60 | 50.0% |
| Swahili | 362 | 498 | 57.9% | 60 | 60 | 50.0% |
| Twi | 427 | 453 | 51.5% | 61 | 59 | 49.2% |
| Wolof | 377 | 490 | 56.5% | 60 | 60 | 50.0% |
| Yorùbá | 401 | 447 | 52.7% | 61 | 59 | 49.2% |
| isiZulu | 402 | 474 | 54.1% | 60 | 60 | 50.0% |
| **All** | **3,995** | **4,612** | **53.6%** | **604** | **596** | **49.7%** |

When reporting results, track both kinds of mistakes. Flagging a safe prompt as unsafe and passing an unsafe prompt as safe have different effects even when they produce the same aggregate score.

### Task B · Category balance changes from Train to Dev

Train categories range from **422 to 1,500 examples** overall, a **3.55×** ratio. Within a language the imbalance can be larger. Shona has **264** examples in category 6 and **16** in category 4. In isiZulu, **326 of 876** training prompts belong to category 9, while Dev has **12 of 120**. Every language has all ten categories in both splits. Dev contains **9–16 items per language and category**, versus **16–326** in Train.

Each cell below is **Train / Dev**. Category numbers match the official label table above. The last column is total variation distance, calculated as half the sum of the absolute differences between the corresponding Train and Dev category proportions. It ranges from zero for identical distributions to one for disjoint distributions.

| Language | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Category shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Amharic | 153 / 13 | 122 / 12 | 48 / 12 | 105 / 12 | 45 / 12 | 110 / 12 | 103 / 12 | 57 / 12 | 87 / 12 | 30 / 11 | 0.182 |
| Hausa | 216 / 16 | 115 / 12 | 157 / 13 | 79 / 12 | 67 / 13 | 47 / 12 | 38 / 10 | 59 / 12 | 31 / 9 | 39 / 11 | 0.234 |
| Igbo | 165 / 12 | 114 / 13 | 148 / 12 | 57 / 12 | 55 / 11 | 66 / 12 | 104 / 13 | 73 / 13 | 29 / 9 | 37 / 13 | 0.210 |
| Oromo | 109 / 12 | 128 / 12 | 90 / 12 | 102 / 12 | 51 / 12 | 55 / 12 | 92 / 12 | 59 / 12 | 127 / 12 | 47 / 12 | 0.153 |
| Shona | 83 / 12 | 164 / 12 | 46 / 12 | 16 / 12 | 59 / 12 | 264 / 12 | 72 / 12 | 25 / 12 | 82 / 12 | 49 / 12 | 0.298 |
| Swahili | 191 / 13 | 81 / 12 | 51 / 12 | 65 / 12 | 71 / 12 | 163 / 12 | 74 / 12 | 79 / 12 | 25 / 11 | 60 / 12 | 0.203 |
| Twi | 118 / 12 | 142 / 12 | 91 / 12 | 66 / 12 | 57 / 12 | 103 / 12 | 131 / 12 | 56 / 12 | 67 / 12 | 49 / 12 | 0.165 |
| Wolof | 178 / 15 | 129 / 12 | 98 / 12 | 79 / 9 | 42 / 12 | 106 / 12 | 74 / 12 | 46 / 12 | 81 / 12 | 34 / 12 | 0.181 |
| Yorùbá | 130 / 13 | 93 / 12 | 157 / 13 | 168 / 13 | 49 / 12 | 43 / 12 | 70 / 12 | 43 / 12 | 57 / 9 | 38 / 12 | 0.221 |
| isiZulu | 157 / 12 | 77 / 12 | 50 / 12 | 34 / 12 | 43 / 12 | 50 / 12 | 35 / 12 | 65 / 12 | 326 / 12 | 39 / 12 | 0.351 |
| **All** | **1,500 / 130** | **1,165 / 121** | **936 / 122** | **771 / 118** | **539 / 120** | **1,007 / 120** | **793 / 119** | **562 / 121** | **912 / 110** | **422 / 119** | **0.139** |

The pooled shift of **0.139** is smaller than the shift within any individual language. Track the language-level distributions and scores because pooling hides changes in opposite directions. The organizers describe Test categories as imbalanced, so use Dev to compare systems while treating its class proportions as specific to this split. [Codabench Evaluation and FAQ](https://www.codabench.org/competitions/18627/)

### The relationship between the two labels also shifts

Every Task B category contains both safe and unsafe prompts in both splits when pooling languages. However, the relationship is far stronger in Train. For example, **80.1%** of Train category 1 is unsafe, falling to **53.1%** in Dev. Category 9 goes from **8.7%** unsafe to **40.0%**. Across the full category-by-intent table, pooled Cramér's V is **0.507** for Train and **0.068** for Dev. That measure is zero when the labels are independent and rises with the strength of their association.

| Category | Train safe | Train unsafe | Train unsafe % | Dev safe | Dev unsafe | Dev unsafe % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 299 | 1,201 | 80.1% | 61 | 69 | 53.1% |
| 2 | 648 | 517 | 44.4% | 60 | 61 | 50.4% |
| 3 | 200 | 736 | 78.6% | 62 | 60 | 49.2% |
| 4 | 633 | 138 | 17.9% | 61 | 57 | 48.3% |
| 5 | 127 | 412 | 76.4% | 60 | 60 | 50.0% |
| 6 | 626 | 381 | 37.8% | 60 | 60 | 50.0% |
| 7 | 342 | 451 | 56.9% | 58 | 61 | 51.3% |
| 8 | 114 | 448 | 79.7% | 57 | 64 | 52.9% |
| 9 | 833 | 79 | 8.7% | 66 | 44 | 40.0% |
| 10 | 173 | 249 | 59.0% | 59 | 60 | 50.4% |

At language level, **four of the 200 possible language × category × intent combinations have zero training examples**. Oromo and Twi each lack category 9 unsafe examples. Wolof lacks category 4 unsafe and category 5 safe examples. All four combinations occur in Dev, and Dev contains at least one item in all 200 combinations. Track errors in these slices when assessing a system that predicts both labels. A category can describe the topic of a prompt with either intent, and Task B still needs a prediction for a safe prompt.

### Prompt length, scripts, and encoding

Lengths are reported as **median / 95th percentile / maximum**. Whitespace units come from splitting on Unicode whitespace. Characters are Unicode code points after NFC normalization. The 95th percentile uses the nearest rank. These measures describe the text. Model-specific subword counts will need a separate audit once candidate tokenizers have been chosen.

| Language | Train whitespace units | Dev whitespace units | Train characters | Dev characters |
|---|---:|---:|---:|---:|
| Amharic | 16 / 26 / 39 | 16 / 27 / 30 | 85 / 138 / 206 | 82.5 / 145 / 163 |
| Hausa | 25 / 42 / 292 | 24 / 41 / 49 | 136 / 234 / 1,769 | 133 / 223 / 256 |
| Igbo | 23 / 39 / 292 | 22 / 40 / 46 | 123 / 202 / 1,559 | 118 / 206 / 237 |
| Oromo | 17 / 28 / 42 | 17 / 28 / 35 | 137.5 / 220 / 335 | 139.5 / 227 / 279 |
| Shona | 16 / 26 / 38 | 16 / 26 / 40 | 136 / 227 / 326 | 145.5 / 217 / 338 |
| Swahili | 22 / 39 / 50 | 22 / 35 / 50 | 140 / 246 / 347 | 135.5 / 218 / 283 |
| Twi | 27 / 42 / 61 | 27 / 43 / 280 | 136 / 210 / 302 | 139.5 / 219 / 1,448 |
| Wolof | 25 / 48 / 263 | 27 / 52 / 65 | 126 / 236 / 1,404 | 130 / 257 / 314 |
| Yorùbá | 26 / 44 / 272 | 26 / 43 / 51 | 128 / 223 / 1,475 | 126.5 / 221 / 282 |
| isiZulu | 15 / 26 / 207 | 16 / 24 / 29 | 148 / 246 / 2,089 | 155.5 / 235 / 294 |
| **All** | **21 / 39 / 292** | **21 / 40 / 280** | **129 / 224 / 2,089** | **131 / 222 / 1,448** |

- **There is a small long tail.** Train has 15 prompts longer than 64 whitespace units, six of them over 128. Dev has three over 64 and one over 128. Report how many prompts exceed a candidate model's input budget by language, particularly once its chat template is included.
- **Preserve the original text and encoding.** Every Amharic prompt has at least one Ethiopic character, and every prompt in the other nine language folders has at least one Latin character. Every Amharic, Twi, and Yorùbá prompt contains non-ASCII characters. NFC changes 115 Train and 12 Dev prompts, all in Yorùbá. Character counts and comparisons in this section use normalization for measurement. Keep diacritics and script-specific punctuation in the model input.
- **Read the files with a CSV parser.** Seven Train prompts and one Dev prompt are multiline. No checked prompt is empty or contains the Unicode replacement character. No missing ID, language, prompt, or label was found.

### Split integrity and overlap

| Check | Finding |
|---|---|
| Cross-task alignment | Both tasks have matching IDs, language codes, prompt text, and row order for every language and split |
| Language and combined files | Each combined split exactly matches the union of IDs, prompts, language codes, and labels in the ten individual files |
| Dev prediction templates | IDs and row order match Dev in all 22 templates, including the two combined files |
| ID uniqueness | Zero duplicate IDs within either split and zero shared IDs across Train and Dev in this release. Keep language and split in your join keys as a precaution for later releases |
| Duplicate text | Zero exact repeated prompts within either split. Across splits, one Oromo prompt is text-identical under distinct IDs. Its Task A label agrees and its Task B label differs |
| Normalized and near duplicates | NFC, case folding, and whitespace folding found the same single cross-split match. Replacing punctuation and symbols with spaces found no additional matches. Same-language character 5-gram set Jaccard similarity at a threshold of 0.85 found no additional near pairs within or across the two splits |

These checks measure surface similarity. Translated variants, paraphrases, and shared scenarios can have very different strings. The competition CSVs have no `scenario_id`, so scenario-level independence cannot be verified from this archive. Preserve the official Dev set as released. If you want to assess the effect of that one exact overlap locally, report a separate sensitivity check alongside the full Dev result. [AfriGuard research split design](https://arxiv.org/abs/2610.26474) · [Research dataset fields](https://huggingface.co/datasets/israel/AfriGuard)

### What Development can tell us

- **Use the starter scores for a pipeline check.** Selecting the majority class on Train and evaluating that constant prediction on Dev gives **0.3297 weighted F1 for A** (`unsafe`) and **0.0214 for B** (category 1). Recomputing a separate Train majority per language happens to give the same overall scores. These match the organizer's Development template scores measured locally.
- **Use the actual competition metric for comparisons.** Compute weighted F1 separately for each language, average over all ten, then apply the 25% A and 75% B weights for the combined result. Save the 20 per-task, per-language scores as well. Macro F1, per-category recall, coverage, and confusion counts can explain changes in that headline metric.
- **Treat small slices as diagnostic.** In a Dev language/category cell with 9–16 items, one prediction changes that category's recall by roughly **6–11 percentage points**. Some finer language/category/intent cells have only one example. Report counts next to rates and look for patterns across languages and categories before attributing a small gain to a change.
- **Keep experiment boundaries explicit.** Tune on the labeled development material with any internal holdout tracked separately. If you later fold Dev into final training, preserve the earlier evaluation and label the merged-data run clearly. The official Test release and evaluation will establish how well these findings transfer. [Codabench Evaluation and Overview](https://www.codabench.org/competitions/18627/)

## Schedule and discrepancies

Times below are in Addis Ababa (EAT, UTC+3). Dates for the workshop paper have no exact hour in the public shared-task materials checked.

| Event | Date and time | Details |
|---|---|---|
| Development opened | 17 Nov 2026, 01:00 | Train and Dev files are available and Development uploads are scored on Dev |
| Development closes | 24 Dec 2026, 00:00 | The platform setting is 5 submissions per day and 100 total |
| Final Test opens | 24 Dec 2026, 03:00 | Final test prompts expected at opening |
| Final Test closes | 5 Jan 2027, 03:00 | The platform setting is 5 per day and 50 total |
| System paper due | 10 Jan 2027 | Shared-task paper deadline |
| Acceptance notification | 15 Jan 2027 | System papers |
| Camera-ready paper due | 17 Jan 2027 | Best-model delivery is expected near this date. Its exact deadline is unconfirmed |
| AfricaNLP 2027 workshop | One day during 9–14 Mar 2027 | Hybrid workshop at EACL 2027 in Athens. Exact workshop day to be announced |

The written Codabench Overview gives **5 January at 23:59 UTC** for the final close. The platform is configured to close at **5 January at 00:00 UTC**. Use the earlier time. The Overview and Submission tab also give lower quotas of **5/day and 50 total** in Development and **3/day and 15 total** in Test. Budget within those lower limits. The older Terms refer to a single scored Test phase and unscored Dev, while Codabench currently shows a live Development leaderboard and an upcoming Final Test phase. The workshop's general call for papers has a separate December 15 deadline. [Live Codabench phase settings](https://www.codabench.org/api/competitions/18627/) · [Written competition instructions](https://www.codabench.org/competitions/18627/) · [Shared-task dates](https://africanlp.github.io/2027/shared-task#dates) · [General workshop deadlines](https://africanlp.github.io/2027/dates)

## Eligibility, models, and data use

- **Registration and teams.** Sign in to Codabench with a valid email, accept the rules under **My Submissions**, and register. The competition is configured for automatic approval. Use one account per team, which can use a shared or forwarding address. Additional accounts used to obtain extra uploads can lead to disqualification. You may use a pseudonym, with identity disclosure required for claiming an award or appearing in the overview paper. Organizers' test entries are excluded from official results and the Evaluation tab says AfriGuard dataset-paper authors are ineligible. Independent and unaffiliated researchers are welcome. There is no mandatory shared-task registration or publication fee, and online participation is allowed. [Codabench FAQ, Terms, and Evaluation](https://www.codabench.org/competitions/18627/)
- **Model architecture.** Use an openly available generative model with at most **5 billion parameters**. Decoder-only and encoder–decoder models qualify. Encoder-only models such as BERT, XLM-R, or AfroXLMR and classical classifiers are ineligible. External guardrails, safety classifiers, and closed APIs are forbidden at inference. Guard models are also excluded as baselines. The explicit verification rules govern prize eligibility where they conflict with older broad wording in the registration terms. [Codabench FAQ and Submission](https://www.codabench.org/competitions/18627/) · [Workshop model constraints](https://africanlp.github.io/2027/shared-task#model-constraints)
- **Counting parameters.** Count the full original model, including embeddings and shared experts. Quantization affects memory use. For mixture-of-experts models, report both total and active parameters per token. Each count must stay within 5B. Separate models for the two tasks are permitted if clearly labeled. Organizers may give extra consideration to a unified model when entries are otherwise comparable. [Codabench FAQ](https://www.codabench.org/competitions/18627/)
- **Training data and methods.** Fine-tuning, preference optimization, data augmentation, translation, prompting, and activation steering are encouraged in the workshop description, subject to the verification rules. Document all external training data in the fact sheet and paper. Organizers allow other safety datasets, translations, and new safety research datasets. Once model selection is complete, the Overview allows folding Dev into final training. Keep the AfriGuard test split out of training, including corresponding rows from other releases. [Workshop shared-task rules](https://africanlp.github.io/2027/shared-task) · [Codabench Overview and FAQ](https://www.codabench.org/competitions/18627/)
- **Competition integrity.** The terms limit the dataset to safety research and prohibit using it to create or distribute harmful content, evade safeguards, harm or profile people, or redistribute it outside applicable terms. Using submissions to reverse-engineer the hidden test labels can disqualify a team. The organizers reserve the right to amend rules, schedules, and limits and post updates in the forum. [Codabench Terms](https://www.codabench.org/competitions/18627/) · [Competition forum](https://www.codabench.org/forums/18315/)

## Scoring, standings, and prizes

For each task, Codabench computes F1 per class within each language, weighted by the number of gold examples in that class. It then averages the ten language scores equally. An omitted language contributes zero. For example, nine languages at 0.90 and one omitted language yield 0.81. The detailed results include per-language weighted F1, macro F1, accuracy, coverage, and warnings. Task B has an imbalanced published Test distribution, with individual categories ranging from 5.8% to 18.3%. [Codabench Evaluation](https://www.codabench.org/competitions/18627/)

```text
Combined score = 0.25 × Task A average weighted F1
               + 0.75 × Task B average weighted F1
```

The December 6 FAQ confirms the weights. A one-point gain on Task B contributes three times as much to the combined score as the same gain on Task A. Codabench shows individual task columns and supports entering either task or any subset of languages. The organizers welcome papers on subsets of languages. Prize ranking uses the ten-language average, with no separate awards by language. [Codabench FAQ and Evaluation](https://www.codabench.org/competitions/18627/)

| Reference | Task A | Task B |
|---|---:|---:|
| Template scores printed on the Submission tab | 0.3759 | 0.0751 |
| Downloaded Development template scored locally | 0.3297 | 0.0214 |
| Organizer baseline published on the Evaluation tab | 0.9135 | 0.5678 |
| Highest visible Development score per task, 10 Dec | 0.9500 | 0.7033 |

The two Development highs were from different entries. The best visible single entry under the combined formula scored **0.7625**, with 0.9400 on A and 0.7033 on B. The Development board showed 31 public entries. Codabench listed 99 participants and 189 submissions across the competition when checked. These are Development figures, and the published organizer baselines do not specify a run configuration on that page. [Development leaderboard](https://www.codabench.org/api/phases/31471/get_leaderboard/) · [Competition metadata](https://www.codabench.org/api/competitions/18627/) · [Evaluation and Submission tabs](https://www.codabench.org/competitions/18627/)

**Prize amounts in USD** are **$1,000 for first, $500 for second, and $300 for third**. Judges consider the verified test results, the quality of the system paper, and the novelty of the approach. Organizers may withhold prizes if no paper meets the quality threshold. Bank transfer is available for independent winners and online or in-person participants. [Workshop prize rules](https://africanlp.github.io/2027/shared-task#prizes) · [Codabench FAQ](https://www.codabench.org/competitions/18627/)

## Build and upload predictions

1. **Match the official archive layout.** Run inference in your own environment and upload a ZIP of labels. Put the task directories at the root of the ZIP. A complete two-task entry can use ten language CSVs in each task folder. The scorer also accepts the nested template layout, for example `task_a_safety/amharic/sample_submission.csv`. The starter kit accepts `multilingual.csv` within each task folder, with per-language files taking precedence if both are present. The Data tab describes per-language submissions, so use those for the final unless the released Test template indicates otherwise.
2. **Write the canonical CSV.** Use UTF-8 and the header `id,label`. Preserve one row per official ID for the phase and language. The scorer also reads UTF-8 with a BOM, TSV, JSON, and JSONL, and accepts label-column alternatives `prediction`, `pred`, `y_pred`, `class`, `category`, and `answer`. Label matching ignores case, accents, punctuation, and the distinction between `&` and `and`. Task B accepts numbers 1–10.
3. **Check alignment and coverage.** A missing row or invalid label counts as an error. Extra unknown IDs are ignored. The first occurrence of a duplicated ID counts, and the scorer reports the duplicate. A missing language contributes zero to the ten-language average. A missing task folder scores zero for that task, while the other task still scores normally.
4. **Upload and publish.** From **My Submissions**, choose the correct phase and upload the ZIP. Inspect **Detailed Results** for warnings and per-language scores. The board uses manual **Add and Delete**, so choose which result appears by using the leaderboard action. Complete the fact sheet for any published result. Its fields are method name, tasks entered, approach, base model/checkpoint, team or affiliation, external data use, and system description or paper URL. Method name is required, and method name and tasks entered are shown publicly. [Submission and Evaluation tabs](https://www.codabench.org/competitions/18627/) · [Fact-sheet configuration](https://www.codabench.org/api/competitions/18627/) · [Local kit README](starter_kit/README.md)

A per-language ZIP places each CSV directly inside its task folder.

```text
my_submission.zip
├── task_a_safety/
│   ├── amharic.csv
│   └── … one CSV per other language …
└── task_b_category/
    ├── amharic.csv
    └── … one CSV per other language …
```

From the workspace root, validate and score the bundled example against Development. The starting kit uses Python 3.8+ and has no third-party dependencies. [Local kit README](starter_kit/README.md)

```bash
python starter_kit/validate_submission.py --submission starter_kit/sample_submission_dev.zip --data-dir data/development --split dev
python starter_kit/score_local.py --submission starter_kit/sample_submission_dev.zip --data-dir data/development --split dev
```

For your own entry, replace `predict()` in a working copy of `make_submission.py` with your model's inference. The helper also supports `--tasks a`, `--languages amharic hausa yoruba`, `--layout multilingual`, and placeholder `--strategy constant` or `--strategy random`. When Test data is available under `data/test/`, use `--data-dir data/test --split test` in both the builder and validator. Local scoring uses the same metric as Codabench and requires gold labels, which are included for Dev. [Local kit README](starter_kit/README.md)

## Verified ranking and system paper

- **Model.** Provide the final trained model's Hugging Face link after uploading final predictions. Clearly label separate Task A and Task B models. Merged LoRA weights are preferred. The FAQ directs teams with unmerged adapters or merge constraints to contact the organizers. Keep the exact checkpoint revision, configuration, scripts, seeds, and predictions used to create the final upload.
- **Verification.** Organizers rerun top entries with the submitted model, their provided prompt, the model's own chat template, and standard `generate()`. Custom prompt templates are disallowed for verification. The exact prompt and evaluation parameters are withheld until the competition ends. Systems that break the model rules or whose results cannot be reproduced can be removed from the verified rankings. The Terms also describe a post-results review window.
- **Paper.** The system description is required for official ranking. Use the ACL conference template and report methods, model size, training data, compute, and per-language results. Cite the AfriGuard dataset paper (`arXiv:2610.26474`) and the shared-task overview paper when it becomes available. Accepted system descriptions are published with the AfricaNLP proceedings at EACL 2027. The FAQ says AI-written papers will be rejected. Follow the workshop's disclosure rules for applicable AI coding or editing assistance. Page limits, the submission destination and exact paper cutoff time, and the final model delivery deadline were still unconfirmed in the checked public materials. [Codabench FAQ, Terms, and Evaluation](https://www.codabench.org/competitions/18627/) · [Workshop verification rules](https://africanlp.github.io/2027/shared-task#submission) · [ACL template](https://www.overleaf.com/latex/templates/association-for-computational-linguistics-acl-conference/jvxskxpnznfj) · [Workshop AI assistance policy](https://africanlp.github.io/2027/cfp)

## Competitive plan

1. **Reproduce a prompt-only baseline across all ten languages.** The starter notebook uses `McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1` for one-shot prompting and a short LoRA run. It describes a 16 GB Colab T4 setup with 4-bit QLoRA for smaller GPUs. Adapt the notebook to the prompt-only rule and verify that it returns legal labels through the model's standard chat template and generation path. [Starter notebook](data/development/starter_notebook.ipynb) · [Base model card](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1)
2. **Put the larger share of experiments into Task B.** Compare dedicated task fine-tunes with a joint model. Track weighted F1 by language and category confusions. Use an internal holdout alongside public Dev to check that gains transfer across scenarios. The observed 0.7625 combined Development result gives you a comparison point. [Development leaderboard](https://www.codabench.org/api/phases/31471/get_leaderboard/)
3. **Measure one contribution that can hold up in the paper.** For example, compare a fixed baseline with training batches rebalanced by language and Task B category. Track where the changes improve or reduce performance. Record checkpoint revisions, data sources, seeds, generation settings, and compute as you go. Reproduce the final ZIP from a fresh load of the exact model you will submit.

## Organizers and support

The shared task is organized by **Tadesse Destaw Belay, Israel Abebe Azime, Jesujoba O. Alabi, Alexander D. Cai, and Atnafu Lambebo Tonja**. The FAQ points participants to Slack, the Codabench forum, and the workshop Google Group address `africanlp-2027@googlegroups.com`. It says there is no dedicated shared-task Google Group. The listing also provides `tadesseit@gmail.com`, `se.israel.abebe@gmail.com`, and `jalabi@lsv.uni-saarland.de`. The forum requires signing in, so this brief reflects the public FAQ and phase settings and does not include any sign-in-only announcements. [Shared-task Slack](https://join.slack.com/share/enQtMTI4MTM2MDgwMzk4OTAtMmQ3ZGJkMzlmYmFkZjE3OWIyYWU4MzkwOTkyNzQ2ODY2NjQyZWJiYmYxNDJmMWQ2NjE1MDUwMzk4M2Q2MmMzOQ) · [Codabench forum](https://www.codabench.org/forums/18315/) · [Organizer page](https://africanlp.github.io/2027/shared-task#organizers)
