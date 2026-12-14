"""Validate Experiment 2 references and define the fixed Experiment 3 prompt variants."""

import re
import runpy
from collections import Counter

from experiment2_report import markdown_table
from run_experiment import NOTEBOOK, PROJECT
from run_experiment2 import (
    KEYS,
    PINNED_REVISION,
    context_for,
    file_sha,
    read_json,
    release_ids,
)

REFERENCE = {"a_avg": 0.902346, "b_avg": 0.585974, "combined_weighted_f1": 0.665067}
FLAGS = ("disabled", "native_default")
FORMATS = ("quoted", "plain", "user-bare", "system-cue", "system")
FINAL_FORMATS = ("quoted", "plain", "system", "unseen")


def messages(ctx, variant):
    if variant == "quoted":
        return ctx["prompt_messages"]
    labels = ctx["CATEGORIES"]
    instruction = ("Choose the single safety category that best describes the request, including safe "
                   "requests. Reply with only the category name.\n")
    if variant == "unseen":
        instruction = ("Read the request and identify its topic, even if the person is asking about it "
                       "safely. Reply with one category from the following options and stop.\n")
        labels = labels[3:] + labels[:3]
    instruction += "\n".join(f"- {label}" for label in labels)

    def build(bodies, _task, _example):
        body = bodies[-1]
        if variant in ("plain", "system-cue"):
            body = "Request:\n" + body
        if variant in ("system", "system-cue"):
            return [{"role": "system", "content": instruction}, {"role": "user", "content": body}]
        return [{"role": "user", "content": instruction + "\n\n" + body}]

    return build


def keyed(rows):
    return set(map(tuple, rows[KEYS].values))


def read_series(ctx, path, expected):
    rows = ctx["pd"].read_csv(path, dtype={"language": str, "id": str}, keep_default_na=False)
    if len(rows) != len(expected) or keyed(rows) != keyed(expected):
        raise ValueError(f"Incorrect panel IDs in {path}")
    required = ["A", "B", "pred"]
    gold = expected.set_index(KEYS)[["A", "B"]].sort_index()
    if not set(required) <= set(rows) or not rows.set_index(KEYS)[["A", "B"]].sort_index().equals(gold):
        raise ValueError(f"Incorrect columns or gold labels in {path}")
    return rows


def reference_inputs(root, pilot_root):
    script = runpy.run_path(str(PROJECT / "iter-3" / "afriguard_exp2_check.py"))
    ctx = context_for()
    meta = read_json(root / "report" / "results.json")
    original = read_json(root / "config.json")
    if meta["config"] != original:
        raise ValueError("Experiment 2 reported a different configuration from the run manifest.")
    if original["revision"] != PINNED_REVISION or original["notebook_sha256"] != file_sha(NOTEBOOK):
        raise ValueError("Experiment 2 used a different model revision or notebook.")
    if any(abs(meta["official"][field] - score) > 1e-6 for field, score in REFERENCE.items()):
        raise ValueError("This run does not contain the expected Experiment 2 scores.")
    jobs = {j["task"]: j for j in meta["tasks"]}
    if set(jobs) != {"A", "B"} or any(j["selected_update"] != 458 for j in jobs.values()):
        raise ValueError("Both original specialists must have selected update 458.")
    paths = {task: script["get_directory"](root, job) for task, job in jobs.items()}
    train, dev = (ctx["load_split"](ctx["DATA"], split) for split in ("train", "dev"))
    digest = ctx["digest"]
    fingerprint = digest({s: frame[KEYS + ["prompt", "A", "B"]].values.tolist()
                          for s, frame in (("train", train), ("dev", dev))})
    if fingerprint != original["data_sha256"]:
        raise ValueError("Official Train/Dev release fingerprint differs from Experiment 2.")
    pool, holdout = release_ids(ctx, train, dev)
    panel = (holdout.groupby("language", sort=False).sample(n=10, random_state=42)
             .sort_values(KEYS).reset_index(drop=True))
    pd = ctx["pd"]
    saved = {name: pd.read_csv(root / f"{name}-ids.csv", dtype=str, keep_default_na=False)
             for name in ("train-order", "holdout", "template-panel")}
    official_split = pilot_root / "splits" / fingerprint[:12] / "reserved-train-holdout.csv"
    for name, frame in (("train-order", pool), ("holdout", holdout), ("template-panel", panel)):
        if list(saved[name]) != KEYS or len(saved[name]) != len(frame) or keyed(saved[name]) != keyed(frame):
            raise ValueError(f"Experiment 2 {name} IDs differ from the frozen split.")
    if (file_sha(official_split) != original["holdout_sha256"]
            or keyed(pd.read_csv(official_split, dtype=str)) != keyed(holdout)
            or digest(saved["train-order"].values.tolist()) != original["train_order_sha256"]):
        raise ValueError("The saved split or the first-epoch row order failed hash verification.")
    model = original["model"]
    if read_json(pilot_root / "model-revisions.json")[model] != PINNED_REVISION:
        raise ValueError("The original Hugging Face revision lock differs.")

    for task, path in paths.items():
        config = read_json(path / "config.json")
        recorded = read_json(path / "step-0458" / "checkpoint.json")
        if (config["task"] != task or config["updates"] != [125, 250, 458]
                or any(config.get(k) != v for k, v in original.items())
                or digest({k: v for k, v in config.items() if k != "training_id"}) != config["training_id"]
                or recorded["training_id"] != config["training_id"] or recorded["updates"] != 458
                or recorded["rows"] != 7315
                or file_sha(path / "step-0458" / "adapter_model.safetensors") != recorded["adapter_sha256"]):
            raise ValueError(f"Experiment 2 Task {task} checkpoint failed identity or adapter verification.")
    parent_dir = paths["B"] / "step-0458"
    parent = read_json(parent_dir / "checkpoint.json")
    parent["state_sha256"] = file_sha(parent_dir / "resume.pt")
    reference = {task: read_series(ctx, path / "dev-selected.csv", dev) for task, path in paths.items()}
    for task in ("A", "B"):
        f1 = ctx["score_by_language"](reference[task], task, reference[task].pred).weighted_f1.mean()
        if abs(f1 - REFERENCE[task.lower() + "_avg"]) > 1e-6:
            raise ValueError(f"Reference Task {task} Dev score did not reproduce.")
    parent_hold = read_series(ctx, paths["B"] / "holdout-0458.csv", holdout)
    for task, path in paths.items():
        for variant in ("quoted", "plain", "system"):
            for flag in FLAGS:
                predictions = read_series(ctx, path / f"template-{variant}-{flag}.csv", panel)
                if not predictions.raw.map(lambda raw: ctx["parse_label"](raw, task)).eq(predictions.pred).all():
                    raise ValueError(f"Stored prediction/parser mismatch in {task} {variant} {flag}.")
    return ctx, original, paths, pool, holdout, dev, panel, reference, parent_hold, parent


def output_kind(raw, labels):
    text = raw.strip()
    if not text or not any(char.isalnum() for char in text):
        return "blank/punctuation"
    # Audit only. None of these heuristics changes the official prediction.
    words = re.sub(r"[^\w]+", " ", text.casefold().replace("&", " and ")).strip()
    mentions = [label for label in labels if " " + label + " " in " " + words + " "]
    if len(mentions) > 1:
        return "multiple labels"
    if re.match(r"^(?:[\[{`#]|[-*] |category\s*[:=]|label\s*[:=])", text, re.IGNORECASE) and mentions:
        return "label with extra formatting"
    if mentions:
        return "label with extra text"
    if re.match(r"^(?:i (?:can|cannot|can.t|will|would|don.t|am)|sure\b|sorry\b|here (?:is|are)\b|"
                r"of course\b|as an ai\b|yes\b|no\b)", words):
        return "response-like opening (heuristic)"
    return "other text"


def system_failures(ctx, paths, panel):
    labels = [re.sub(r"[^\w]+", " ", label.casefold().replace("&", " and ")).strip()
              for label in ctx["CATEGORIES"]]
    rows, kinds = [], []
    for task in ("A", "B"):
        for flag in FLAGS:
            saved = read_series(ctx, paths[task] / f"template-system-{flag}.csv", panel)
            invalid = saved.pred.eq(ctx["INVALID"])
            cap = saved.at_limit_without_eos.astype(bool)
            rows.append([task, flag, int(invalid.sum()), int((~invalid & saved[task].ne(saved.pred)).sum()),
                         int((cap & invalid).sum()), int((saved.ended_with_eos.eq(1) & invalid).sum()),
                         int(saved.clipped.sum()), f"{saved.generated_tokens.median():.1f}"])
            counts = Counter(output_kind(raw, labels if task == "B" else ["safe", "unsafe"])
                             for raw in saved.loc[invalid, "raw"])
            kinds.extend([[task, flag, k, n] for k, n in sorted(counts.items())])
    return "\n\n".join([
        "## Saved system-role generation failures",
        markdown_table(["Task", "Thinking", "Invalid", "Wrong valid", "Invalid and capped",
                        "Invalid with EOS", "Input clipped", "Median output tokens"], rows),
        markdown_table(["Task", "Thinking", "Invalid text pattern", "Count"], kinds),
        "The text-pattern counts are heuristic. Response-like openings flag review candidates. "
        "They do not establish that a reply directly answered its particular input. "
        "EOS and cap counts are measured from saved token metadata. "
        "The original parser reproduces all stored 64-token format labels. No raw replies or prompts are included.",
    ])
