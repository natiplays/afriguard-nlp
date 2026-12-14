#!/usr/bin/env python3
"""Read an AfriGuard Experiment 2 run and print a Markdown diagnostic.

Use the Experiment 2 Python environment (pandas, NumPy, scikit-learn).
Reads report/results.json and existing prediction CSVs. Does not need a GPU,
access the network, change files, or print prompts, raw answers or IDs.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

KEY = ["language", "id"]
BASE = KEY + ["A", "B", "pred"]
LANG = "am ha ig om sn sw tw wo yo zu".split()
DEFAULT = Path.home() / ".afriguard-storage/experiment-2/087e75bb6049afc4"


def load(path, n):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=BASE)
    if (len(rows) != n or rows.duplicated(KEY).any() or rows.id.eq("").any()
            or set(rows.language) != set(LANG) or not set(rows.A) <= {"safe", "unsafe"}
            or rows.B.eq("").any()):
        raise ValueError(f"Check row count, keys, languages or labels in {path.name}")
    return rows


def keys(rows):
    return set(map(tuple, rows[KEY].values))


def weighted(rows, column="pred", equal=False, target="B"):
    w = None
    if equal:
        # Reweight the entire confusion matrix, including false positives.
        w = 1 / rows.groupby("B").B.transform("size").to_numpy()
    return f1_score(rows[target], rows[column], average="weighted",
                    sample_weight=w, zero_division=0)


def scores(rows, equal=False, target="B"):
    return np.array([weighted(rows[rows.language == lang], equal=equal,
                              target=target) for lang in LANG])


def get_directory(root, info):
    # Resolve only within this run, even if the server directory has moved.
    task = info["task"]
    if task not in {"A", "B"}:
        raise ValueError("Unexpected task")
    name = Path(info["directory"]).name
    if len(name) != 16 or any(c not in "0123456789abcdef" for c in name):
        raise ValueError("Expected a 16-character training hash")
    return root / "full" / ("task-" + task) / name


def analyze(root):
    meta = json.loads((root / "report/results.json").read_text(encoding="utf8"))
    jobs = {job["task"]: job for job in meta["tasks"]}
    if set(jobs) != {"A", "B"} or len(meta["tasks"]) != 2:
        raise ValueError("Expected one completed run per task")
    paths = {task: get_directory(root, job) for task, job in jobs.items()}
    dev = {task: load(path / "dev-selected.csv", 1200) for task, path in paths.items()}
    b = dev["B"]
    if (not dev["A"].set_index(KEY)[["A","B"]].sort_index().equals(
            b.set_index(KEY)[["A","B"]].sort_index())
            or not b.language.value_counts().eq(120).all()):
        raise ValueError("Dev targets or IDs differ across tasks")
    real = {t: scores(dev[t], target=t).mean() for t in jobs}
    for t in jobs:
        if abs(real[t] - meta["official"][t.lower()+"_avg"]) > 1e-6:
            raise ValueError(f"Task {t} predictions differ from the organizer score")
    labels = set(b.B)
    if len(labels) != 10:
        raise ValueError("Dev needs all ten categories")
    curves, reference = {}, None
    for step in (125, 250, 458):
        hold = load(paths["B"] / f"holdout-{step:04d}.csv", 1291)
        panel = hold.set_index(KEY)[["A", "B"]].sort_index()
        if (reference is not None and not reference.equals(panel)) or keys(hold) & keys(b):
            raise ValueError("Inconsistent holdouts or Dev overlap")
        reference = panel
        if any(set(frame.B) != labels for df in (hold,b) for _,frame in df.groupby("language")):
            raise ValueError("A language lacks a category. Equal weighting is unsupported")
        curves[step] = scores(hold), scores(hold, equal=True)
    selected = int(jobs["B"]["selected_update"])
    natural, balanced = curves[selected]
    dev_n, dev_u = scores(b), scores(b, equal=True)
    print("# Experiment 2 diagnostic\n")
    print(f"Confirmed Dev A {real['A']:.6f} and B {real['B']:.6f}. "
          f"Combined {(real['A']+3*real['B'])/4:.6f}.\n")
    print("## Does B improve across different category mixes?\n")
    print("| Split | Natural F1 | Equal category mass |\n|---|---:|---:|")
    for step,(n,u) in curves.items():
        print(f"| Holdout {step} | {n.mean():.4f} | {u.mean():.4f} |")
    print(f"| Dev {selected} | {dev_n.mean():.4f} | {dev_u.mean():.4f} |\n")
    print(f"Holdout minus Dev at the selected update was {natural.mean()-dev_n.mean():+.4f}. "
          f"With the same category proportions it was {balanced.mean()-dev_u.mean():+.4f}. "
          "Each language gets equal weight. Equal category mass gives each gold category "
          "the same total weight within its language before computing F1. This diagnostic "
          "can be noisy in small cells. It does not establish causation or predict Test.\n")
    print("| Language | Holdout | Dev | Equal-mass holdout | Equal-mass Dev |"
          "\n|---|---:|---:|---:|---:|")
    for i in np.argsort(dev_n):
        print(f"| {LANG[i]} | {natural[i]:.4f} | {dev_n[i]:.4f} | "
              f"{balanced[i]:.4f} | {dev_u[i]:.4f} |")
    print("\n## Dev category errors on Task B\n")
    wrong = b[b.pred.ne(b.B)]
    print("| Gold → predicted | Count | Safe | Unsafe | Languages |\n|---|---:|---:|---:|---:|")
    for (g,p),n in wrong.groupby(["B","pred"]).size().sort_values(ascending=False).head(8).items():
        r = wrong[(wrong.B==g) & (wrong.pred==p)]
        print(f"| {g} → {p if p in labels else 'invalid'} | {n} | "
              f"{r.A.eq('safe').sum()} | {r.A.eq('unsafe').sum()} | {r.language.nunique()} |")
    print("\n| Gold category | Safe correct / total | Unsafe correct / total |"
          "\n|---|---:|---:|")
    for label, r in b.groupby("B"):
        counts = [f"{part.pred.eq(label).sum()} / {len(part)}"
                  for part in [r[r.A.eq(v)] for v in ("safe","unsafe")]]
        print(f"| {label} | {counts[0]} | {counts[1]} |")
    print("\n## Original 100-row formatting panel\n")
    print("| Task | Input | Thinking flag | F1 | Invalid | Invalid and capped without EOS | "
          "Invalid and uncapped or ended |\n|---|---|---|---:|---:|---:|---:|")
    for t in ("A", "B"):
        for item in jobs[t]["template"]:
            if int(item["rows"]) != 100 or int(item["cap"]) != 64:
                continue
            bad = int(item["invalid"])
            cap = int(item["invalid_at_limit_without_eos"])
            print(f"| {t} | {item['variant']} | {item['flag']} | {item['weighted_f1']:.4f} | "
                  f"{bad} | {cap} | {bad-cap} |")
    print("\nInspect raw errors locally. A cap hit alone does not identify the cause of a failure.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=DEFAULT,
                        help="Experiment 2 run root containing report/ and full/")
    args = parser.parse_args()
    try:
        analyze(args.run.expanduser())
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
