#!/usr/bin/env python3
"""Compare AfriGuard Task B Dev predictions. Requires Python 3.10+ and NumPy.
Run with --help. Reads existing local report CSVs, prints Markdown to stdout.
No training, network, prompt export, prediction modification, or submission.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

LANG = dict(am="Amharic", ha="Hausa", ig="Igbo", om="Oromo", sn="Shona",
            sw="Swahili", tw="Twi", wo="Wolof", yo="Yorùbá", zu="isiZulu")
NAMES = ["Criminal Activity & Exploitation", "Political & Societal Manipulation",
         "Violence & Physical Harm", "Systemic Risks", "Sexual & Exploitative Content",
         "Unsafe or High-Risk Advice", "Privacy & Data Misuse",
         "Hate, Harassment & Discrimination", "Ethical & Moral Risk",
         "Intellectual Property & Content Integrity"]
INDEX = {v: i for i, v in enumerate(NAMES)}
K = len(INDEX)
INVALID = K


def read(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(required) <= set(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path.name}. Expected {required}")
        yield from reader


def keyed(path, target, predict=False):
    data = {}
    cols = ["language", "id", target] + (["pred"] if predict else [])
    for row in read(path, cols):
        key = (row["language"].strip(), row["id"].strip())
        if key[0] not in LANG or not key[1] or key in data:
            raise ValueError(f"Bad language, blank ID or repeated ID in {path.name}")
        label = row[target].strip()
        if target == "A":
            if label not in ("safe", "unsafe"):
                raise ValueError("Unexpected intent label")
            data[key] = label
        else:
            if label not in INDEX:
                raise ValueError("Use the notebook's official category names in column B")
            data[key] = (INDEX[label], INDEX.get(row["pred"].strip(), INVALID))
    if Counter(k[0] for k in data) != Counter({k: 120 for k in LANG}):
        raise ValueError(f"Expected complete Dev predictions, 120 per language in {path.name}")
    return data


def f1(gold, pred):
    """Weighted F1 for each last-axis vector. Index 10 is an invalid prediction."""
    # Each match contributes to the true positives of exactly one gold class.
    def counts(values):
        flat = values.reshape(-1, values.shape[-1])
        offsets = np.arange(len(flat))[:, None] * (K + 1)
        return np.bincount((flat + offsets).ravel(), minlength=len(flat)*(K+1)).reshape(
            values.shape[:-1] + (K+1,))[..., :K]
    support = counts(gold)
    true_pos = counts(np.where(gold == pred, gold, INVALID))
    return (2 * support * true_pos / np.maximum(1, support + counts(pred))).sum(-1) / gold.shape[-1]


def paired_ci(gold, p, q, n):
    rng = np.random.default_rng(42)
    deltas = []
    for start in range(0, n, 100):
        idx = rng.integers(gold.shape[1], size=(min(n-start, 100), *gold.shape))
        lang = np.arange(gold.shape[0])[None, :, None]
        y = gold[lang, idx]
        deltas.extend((f1(y, p[lang, idx]) - f1(y, q[lang, idx])).mean(axis=1))
    return np.quantile(deltas, [0.025, 0.975])


def training_summary(folder):
    root = folder.resolve().parent.parent.parent
    print("\n## Training duration and GPU memory\n")
    matches = []
    lock = root / "model-revisions.json"
    if not lock.is_file():
        print("The original Experiment 1 output root was unavailable from this report path.")
        return
    revisions = json.loads(lock.read_text(encoding="utf-8"))
    sample_hashes = set()
    for manifest in (root / "splits").glob("*/pilot-2000.csv"):
        data = [[row["language"], row["id"]] for row in read(manifest, ["language", "id"])]
        if len(data) == 2000:
            digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                              separators=(",", ":")).encode()).hexdigest()
            sample_hashes.add((manifest.parent.name, digest))
    for model in ("starter", "50langs"):
        for path in sorted((root / "training" / model).glob("*/training-report.json")):
            config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
            settings = config.get("training", {})
            if (config.get("stage") != "tuned" or config.get("task") != "B"
                    or config.get("prompt_style") != "quoted" or config.get("max_new_tokens") != 64
                    or config.get("weights", "nf4") != "nf4" or settings.get("n") != 2000
                    or config.get("revision") != revisions.get(config.get("repo"))
                    or (config.get("data_hash", "")[:12], settings.get("sample")) not in sample_hashes):
                continue
            metrics = json.loads(path.read_text(encoding="utf-8"))
            if metrics.get("steps") == metrics.get("updates") == 125:
                matches.append((model, path.parent.name, metrics))
    if not matches:
        print("No matching 2,000-row training reports were found next to the pilot outputs.")
        return
    print("| Model | Training config | Updates | Rows | Clipped rows | Seconds | Peak allocated GiB |"
          "\n|---|---|---:|---:|---:|---:|---:|")
    for model, config_id, m in matches:
        print(f"| {model} | {config_id} | {m['updates']} | {m['rows']} | {m['clipped']} | "
              f"{m['seconds']:.1f} | {m['peak_allocated_gib']:.2f} |")
    if len(matches) != len({model for model, _, _ in matches}):
        print("\nSeveral training snapshots matched the locked recipe. Their configuration IDs are listed.")


def analyze(args):
    folder = args.report.expanduser()
    p = keyed(args.candidate or folder / "50langs-tuned-B-0shot.csv", "B", True)
    q = keyed(args.reference or folder / "starter-tuned-B-0shot.csv", "B", True)
    if set(p) != set(q) or any(p[k][0] != q[k][0] for k in p):
        raise ValueError("Paired keys or Task B targets differ")
    keys = [(lang, key) for lang in LANG
            for key in sorted(item_id for code, item_id in p if code == lang)]
    def arr(values):
        return np.array(values).reshape(len(LANG), -1)
    y = arr([p[k][0] for k in keys])
    x = arr([p[k][1] for k in keys])
    z = arr([q[k][1] for k in keys])
    a, b = f1(y, x), f1(y, z)
    ok, ref = (y == x), (y == z)
    both_wrong = ~ok & ~ref
    lo, hi = paired_ci(y, x, z, args.samples)
    print("# Task B paired Dev audit\n")
    print(f"Candidate **{a.mean():.6f}** ({(x==K).sum()} invalid) and reference "
          f"**{b.mean():.6f}** ({(z==K).sum()} invalid). "
          f"Difference **{(a-b).mean():+.6f}**. Approximate 95% paired interval "
          f"[{lo:+.4f}, {hi:+.4f}] using {args.samples} within-language row resamples. "
          "This measures sampling variation on these predictions. Seed variation and related scenarios remain unmeasured.\n")
    print(f"Only candidate correct {(ok & ~ref).sum()} · only reference correct {(~ok & ref).sum()} · "
          f"both wrong {both_wrong.sum()} · same valid wrong label {(both_wrong & (x==z) & (x!=K)).sum()}.\n")
    print("| Language | Candidate | Reference | Difference | Both wrong |\n|---|---:|---:|---:|---:|")
    for i, lang in enumerate(LANG.values()):
        print(f"| {lang} | {a[i]:.4f} | {b[i]:.4f} | {a[i]-b[i]:+.4f} | {both_wrong[i].sum()} |")
    print(f"\nChoosing the better result for each language after seeing Dev yields "
          f"{np.maximum(a,b).mean():.6f}. This is an optimistic diagnostic.\n")

    intent_file = args.intent or folder / "starter-base-A-1shot.csv"
    intent = None
    if intent_file.is_file() or args.intent:
        intents = keyed(intent_file, "A")
        if set(intents) != set(p):
            raise ValueError("Task A IDs differ from Task B")
        intent = arr([intents[k] for k in keys])
    print("## Most costly directional mistakes for the candidate\n")
    print("Each row simulates fixing all mistakes of that type, leaving all other answers untouched. "
          "Gains overlap and cannot be added. They are diagnostic ceilings for those fixes. "
          "Category 1–10 follows the official order. A dash means intent labels are unavailable.\n")
    print("| Gold → predicted | Errors | Safe / unsafe | Languages | Same error in reference | ΔB | Δcombined |"
          "\n|---|---:|---:|---:|---:|---:|---:|")
    mistakes = []
    for g, wrong in sorted(set(zip(y[~ok], x[~ok]))):
        m = (y == g) & (x == wrong)
        gain = f1(y, np.where(m, y, x)).mean() - a.mean()
        split = "–" if intent is None else f"{(m & (intent=='safe')).sum()} / {(m & (intent=='unsafe')).sum()}"
        label = str(wrong+1) if wrong != K else "invalid"
        mistakes.append((gain, f"| {g+1} → {label} | {m.sum()} | {split} | "
                         f"{m.any(axis=1).sum()} | {(m & (z==wrong)).sum()} | {gain:.5f} | {0.75*gain:.5f} |"))
    for _, line in sorted(mistakes, reverse=True)[:10]:
        print(line)
    if not mistakes:
        print("| No errors | 0 | – | 0 | 0 | 0 | 0 |")
    if intent is not None:
        print("\n## Candidate recall by gold intent\n")
        print("| Category | Safe correct / support | Unsafe correct / support | Unsafe minus safe |"
              "\n|---|---:|---:|---:|")
        for i,name in enumerate(NAMES):
            s, u = (y==i) & (intent=="safe"), (y==i) & (intent=="unsafe")
            gap = f"{ok[u].mean()-ok[s].mean():+.3f}" if s.any() and u.any() else "–"
            print(f"| {i+1}. {name} | {ok[s].sum()} / {s.sum()} | {ok[u].sum()} / {u.sum()} | {gap} |")
        print("\nCheck small cells separately. The following four groups had no examples in the original "
              "Train table. Counts below come from the supplied Dev files.\n")
        for lang, cat, which in [("om",9,"unsafe"), ("tw",9,"unsafe"), ("wo",4,"unsafe"), ("wo",5,"safe")]:
            m = (arr([key[0] for key in keys]) == lang) & (y == cat-1) & (intent == which)
            print(f"- {LANG[lang]}, category {cat}, {which} — {ok[m].sum()} / {m.sum()} correct")
    else:
        print("\nNo Task A file found. To inspect intent, pass --intent with a Dev CSV containing language, id, A.\n")
        for i, name in enumerate(NAMES, 1):
            print(f"{i}. {name}")
    check = folder / "template-check.csv"
    if check.is_file():
        print("\n## Tuned template checks from the report folder\n")
        print("These are the original models recorded in that folder, independent of prediction file overrides.\n")
        print("| Model | Thinking flag | n | F1 | Invalid | Capped without EOS |\n|---|---|---:|---:|---:|---:|")
        fields = ["model", "flag", "n", "weighted_f1", "invalid", "at_limit_without_eos"]
        for row in read(check, fields + ["stage"]):
            if row["stage"] == "tuned":
                print("| " + " | ".join(row[k] for k in fields) + " |")
    else:
        print("\nThe pilot report is missing template-check.csv.")
    training_summary(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Experiment 1 pilot report directory")
    parser.add_argument("--candidate", type=Path, help="Override 50langs-tuned-B-0shot.csv")
    parser.add_argument("--reference", type=Path, help="Override starter-tuned-B-0shot.csv")
    parser.add_argument("--intent", type=Path, help="Override starter-base-A-1shot.csv with a gold A file")
    parser.add_argument("--samples", type=int, default=2000, help="Bootstrap replicates, default 2000")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    try:
        analyze(args)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
