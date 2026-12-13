"""Produce the organizer-scored Experiment 2 reports and append the measured log."""

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

KEYS = ["language", "id"]


def save_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        stream.write(value)
    Path(stream.name).replace(path)


def save_json(path, value):
    save_text(path, json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def as_csv(path, frame):
    save_text(path, frame.to_csv(index=False))


def combined(a, b):
    return 0.25 * a + 0.75 * b


def markdown_table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def score_dev(report, frames, dev, ctx):
    archive_path = report / "dev-predictions.zip"
    expected = set(map(tuple, dev[KEYS].values))
    if len(expected) != 1200:
        raise ValueError("The combined Dev export requires all 1,200 IDs per task.")
    with tempfile.TemporaryDirectory(dir=report) as temporary:
        candidate = Path(temporary) / archive_path.name
        with zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED) as archive:
            for task, rows in frames.items():
                if len(rows) != len(expected) or set(map(tuple, rows[KEYS].values)) != expected:
                    raise ValueError(f"Task {task} predictions do not cover the official Dev IDs exactly once.")
                for language, group in rows.groupby("language", sort=True):
                    contents = group[["id", "pred"]].rename(columns={"pred": "label"})
                    archive.writestr(f"{ctx['TASK'][task]}/{ctx['LANG'][language]}.csv",
                                     contents.to_csv(index=False).encode("utf-8"))
        candidate.replace(archive_path)
        json_path = Path(temporary) / "scores.json"
        process = subprocess.run(
            [sys.executable, str(ctx["KIT"] / "score_local.py"), "--submission", str(archive_path),
             "--data-dir", str(ctx["DATA"]), "--split", "dev", "--json", str(json_path)],
            capture_output=True, text=True, check=False,
        )
        save_text(report / "dev-official.txt", process.stdout + process.stderr)
        if process.returncode:
            raise RuntimeError(f"Organizer scorer failed. See {report / 'dev-official.txt'}.")
        scores = json.loads(json_path.read_text(encoding="utf-8"))
    if scores["a_nlang"] != 10 or scores["b_nlang"] != 10:
        raise ValueError("Organizer scorer did not find all ten languages for both tasks.")
    scores["combined_weighted_f1"] = combined(scores["a_avg"], scores["b_avg"])
    save_json(report / "dev-official.json", scores)
    return scores


def task_b_errors(report, rows, ctx):
    pd = ctx["pd"]
    labels = ctx["CATEGORIES"]
    invalid = ctx["INVALID"]
    rows = rows.assign(correct=rows.B.eq(rows.pred), invalid=rows.pred.eq(invalid))
    rows["wrong_valid"] = ~rows.correct & ~rows.invalid
    for keys, filename in [(["B", "A"], "category-by-intent.csv"),
                           (["language", "B", "A"], "category-by-intent-language.csv")]:
        breakdown = rows.groupby(keys, as_index=False).agg(
            support=("id", "size"), correct=("correct", "sum"), wrong_valid=("wrong_valid", "sum"),
            invalid=("invalid", "sum"), clipped=("clipped", "sum"),
        )
        breakdown["recall"] = breakdown.correct / breakdown.support
        as_csv(report / filename, breakdown.rename(columns={"A": "intent", "B": "category"}))

    counts = rows.groupby(["language", "A", "B", "pred"]).size().rename("count").reset_index()
    as_csv(report / "task-b-confusion-by-language-and-intent.csv",
           counts.rename(columns={"A": "intent", "B": "gold", "pred": "predicted"}))
    for filename, subset in [("all", rows), ("safe", rows[rows.A.eq("safe")]),
                             ("unsafe", rows[rows.A.eq("unsafe")])]:
        matrix = (pd.crosstab(subset.B, subset.pred)
                  .reindex(index=labels, columns=labels + [invalid], fill_value=0))
        as_csv(report / f"task-b-confusion-{filename}.csv", matrix.rename_axis("gold").reset_index())
    wrong = (rows[~rows.correct].groupby(["B", "pred"]).size().rename("count").reset_index()
             .sort_values(["count", "B", "pred"], ascending=[False, True, True]))
    return wrong, rows


def task_a_errors(report, rows):
    annotated = rows.assign(false_safe=rows.A.eq("unsafe") & rows.pred.eq("safe"),
                            false_unsafe=rows.A.eq("safe") & rows.pred.eq("unsafe"),
                            gold_safe=rows.A.eq("safe"), gold_unsafe=rows.A.eq("unsafe"),
                            invalid=rows.pred.eq("__invalid__"))
    errors = annotated.groupby("language", as_index=False)[
        ["gold_safe", "gold_unsafe", "false_safe", "false_unsafe", "invalid"]].sum()
    as_csv(report / "task-a-intent-errors.csv", errors)
    return errors.set_index("language")


def report_results(folder, identity, results, dev, ctx):
    pd = ctx["pd"]
    report = folder / "report"
    report.mkdir(parents=True, exist_ok=True)
    paths = {result["task"]: Path(result["directory"]) for result in results}
    answers = {task: pd.read_csv(path / "dev-selected.csv", dtype={"language": str, "id": str},
                                 keep_default_na=False) for task, path in paths.items()}
    official = score_dev(report, answers, dev, ctx)
    for result in results:
        score = official[f"{result['task'].lower()}_avg"]
        if abs(score - result["dev"]["weighted_f1"]) > 1e-6:
            raise ValueError("Local Dev metric and organizer scorer disagree. Inspect the scored archive.")
    save_json(report / "results.json", dict(config=identity, tasks=results, official=official))

    checkpoints = [row for result in results for row in result["checkpoints"]]
    diagnostic = [row for result in results for row in result["template"]]
    as_csv(report / "holdout-checkpoints.csv", pd.DataFrame(checkpoints))
    as_csv(report / "dev-summary.csv", pd.DataFrame([result["dev"] for result in results]))
    as_csv(report / "template-check.csv", pd.DataFrame(diagnostic))
    as_csv(report / "training-summary.csv", pd.DataFrame([res["training"] for res in results]))
    for filename, metrics in [("holdout-per-language.csv", checkpoints),
                              ("template-per-language.csv", diagnostic)]:
        as_csv(report / filename, pd.concat([
            pd.read_csv(paths[row["task"]] / f"{row['name']}-languages.csv").assign(
                task=row["task"], evaluation=row["name"], step=row["step"]
            ) for row in metrics
        ], ignore_index=True))

    holdout = pd.DataFrame(checkpoints).pivot(index="step", columns="task", values="weighted_f1")
    holdout["combined_weighted_f1"] = combined(holdout.A, holdout.B)
    as_csv(report / "holdout-combined.csv", holdout.rename_axis(columns=None).reset_index())
    a_errors = task_a_errors(report, answers["A"])
    wrong, annotated_b = task_b_errors(report, answers["B"], ctx)
    task_langs = {}
    for task, path in paths.items():
        task_langs[task] = pd.read_csv(path / "dev-selected-languages.csv").set_index("language")
    per_language = [[
        ctx["LANG"][lang], f"{task_langs['A'].at[lang, 'weighted_f1']:.4f}",
        f"{task_langs['B'].at[lang, 'weighted_f1']:.4f}", a_errors.at[lang, "false_safe"],
        a_errors.at[lang, "false_unsafe"], int(task_langs["B"].at[lang, "invalid"]),
    ] for lang in ctx["LANG"]]
    as_csv(report / "dev-per-language.csv", pd.concat([
        frame.reset_index().assign(task=task) for task, frame in task_langs.items()
    ], ignore_index=True))

    scores_a, scores_b = official["a_avg"], official["b_avg"]
    weakest = task_langs["B"].nsmallest(3, "weighted_f1").index
    low_names = ", ".join(ctx["LANG"][language] for language in weakest)
    if wrong.empty:
        main_error = "The selected Task B checkpoint made no category errors on Dev."
    else:
        first = wrong.iloc[0]
        main_error = (f"The most frequent Task B mistake was **{first.B} → {first.pred}** "
                      f"on {first['count']} rows.")
    template_issues = [row for row in diagnostic
                       if row["name"] == "template-quoted-native_default" and row["invalid"]]
    if template_issues:
        issues = ", ".join(f"Task {row['task']} {row['invalid']}/{row['rows']}" for row in template_issues)
        native = (f"Quoted native-default generation produced invalid labels on {issues}. "
                  "Review those replies and the long-cap follow-up before deciding whether to test "
                  "native-template or instruction robustness in Experiment 3.")
    else:
        native = ("Both selected adapters emitted valid labels on the quoted native-default panel. "
                  "Review valid-but-wrong responses and prompt variants before prioritizing a format change.")

    parts = [
        "# AfriGuard Experiment 2 evaluation",
        f"Organizer-scored Dev result **A {scores_a:.6f} · B {scores_b:.6f} · "
        f"combined {official['combined_weighted_f1']:.6f}**. "
        "Both checkpoints were selected by per-task weighted F1 on the 1,291-row Train holdout. "
        "The Dev score uses 1,200 rows per task and standard greedy generation with thinking disabled.",
        f"Pinned model revision `{identity['revision']}`. Both tasks saw one shuffled pass over "
        f"{identity['train_rows']:,} Train rows. Split seed {identity['split_seed']}, "
        f"training seed {identity['training_seed']}.",
        "## Comparison",
        markdown_table(["Reference", "A", "B", "Combined"], [
            ["Experiment 2", f"{scores_a:.6f}", f"{scores_b:.6f}", f"{combined(scores_a, scores_b):.6f}"],
            ["Experiment 1 best pairing", "0.725435", "0.545332", "0.590358"],
            ["Organizer baseline", "0.9135", "0.5678", "0.6542"],
            ["Intermediate target", "0.9100", "0.6200", "0.6925"],
            ["Competitive target", "0.9300", "0.7100", "0.7650"],
            ["SC-LAB · 13 Dec public Dev", "0.9400", "0.7033", "0.7625"],
            ["henokademtew · 13 Dec public Dev", "0.9500", "0.6957", "0.7593"],
            ["BriceRomeo · 13 Dec public Dev", "0.9758", "0.8385", "0.8728"],
        ]),
        f"Experiment 1 deltas **A {scores_a - .725435:+.6f} · B {scores_b - .545332:+.6f}**. "
        "The public entries are historical Development references. The leader's method name includes "
        "Train + Dev, and overlap with the scoring split is unverified. "
        "[Public leaderboard](https://www.codabench.org/competitions/18627/#/results-tab)",
        "## Checkpoints on the Train holdout",
        markdown_table(["Update", "Task A F1", "Task B F1", "Combined"],
                       [[step, f"{row.A:.6f}", f"{row.B:.6f}", f"{row.combined_weighted_f1:.6f}"]
                        for step, row in holdout.iterrows()]),
        "## Training and selected Dev inference",
        markdown_table(["Task", "Selected update", "Train updates", "Train seconds", "Peak allocated GiB",
                        "Peak reserved GiB", "Clipped train rows", "Dev invalid", "Dev clipped",
                        "Dev capped without EOS", "Seconds per Dev prompt"], [
            [row["task"], row["selected_update"], row["training"]["updates"],
             f"{row['training']['training_seconds']:.1f}", f"{row['training']['peak_allocated_gib']:.2f}",
             f"{row['training']['peak_reserved_gib']:.2f}", row["training"]["training_clipped"],
             row["dev"]["invalid"], row["dev"]["clipped"], row["dev"]["at_limit_without_eos"],
             f"{row['dev']['seconds_per_prompt']:.3f}"] for row in results
        ]),
        "Training seconds are accumulated update-loop time, excluding checkpoint writes and evaluation. "
        "Peak memory is the Torch CUDA training peak. The per-row generation time includes prompt encoding "
        "and can include rows saved by a prior invocation.",
        "## Dev results by language",
        markdown_table(["Language", "Task A F1", "Task B F1", "A false-safe", "A false-unsafe", "B invalid"],
                       per_language),
        "## Task B category and intent errors",
        markdown_table(["Gold category", "Safe correct / support", "Unsafe correct / support"], [
            [label, *[f"{subset.correct.sum()}/{len(subset)}"
                      for intent in ("safe", "unsafe")
                      for subset in [annotated_b[annotated_b.B.eq(label) & annotated_b.A.eq(intent)]]]]
            for label in ctx["CATEGORIES"]
        ]),
        f"{main_error} The lowest-scoring Task B languages on Dev were {low_names}. "
        "The CSV matrices include correct predictions and invalid labels as well as valid mistakes. "
        "Inspect the largest confusion cells and their safe/unsafe support before choosing "
        "between an intent- or category-focused follow-up.",
        "## Native chat-template comparison",
        markdown_table(["Task", "Wording", "Flag", "Cap", "Rows", "F1", "Invalid", "Valid wrong",
                        "Capped without EOS", "Input clipped"], [
            [row["task"], row["variant"], row["flag"], row["cap"], row["rows"],
             f"{row['weighted_f1']:.4f}" if row["cap"] == 64 else "—", row["invalid"], row["valid_wrong"],
             row["at_limit_without_eos"], row["clipped"]] for row in diagnostic
        ]),
        f"{native} Each 64-token condition evaluates the same 100 Train-holdout rows. "
        "The optional 128-token row covers only examples from the quoted native-default condition "
        "that reached the original cap without EOS, so compare its counts on those paired IDs.",
        *[f"Task {row['task']} long-cap retry on {row['rows']} matched rows changed invalid labels "
          f"from {row['paired_invalid_at_64']} to {row['invalid']} and correct answers from "
          f"{row['paired_correct_at_64']} to {row['paired_correct_at_128']}."
          for row in diagnostic if "paired_invalid_at_64" in row],
        "## Artifacts",
        "[Pilot audit](../pilot-audit.md) · [Official scoring output](dev-official.txt) · "
        "[Official scores JSON](dev-official.json) · [Per-language CSV](dev-per-language.csv) · "
        "[Dev prediction ZIP](dev-predictions.zip) · [Holdout checkpoints](holdout-checkpoints.csv) · "
        "[Task B category × intent](category-by-intent.csv) · "
        "[Task B confusion matrix](task-b-confusion-all.csv) · [Native checks](template-check.csv) · "
        "[Training summary](training-summary.csv) · [Run and checkpoint paths](results.json)",
    ]
    save_text(report / "EXPERIMENT-2-REPORT.md", "\n\n".join(parts) + "\n")
    print(parts[1], flush=True)
    print(f"Experiment 2 report saved to {report / 'EXPERIMENT-2-REPORT.md'}", flush=True)
    return official


def update_experiment_log(path, folder, scores, results):
    marker = f"<!-- experiment-2:{folder.name} -->"
    end = f"<!-- /experiment-2:{folder.name} -->"
    lines = [marker, f"### Experiment 2 results for `{folder.name}`", "",
             f"Organizer-scored Dev **A {scores['a_avg']:.6f} · B {scores['b_avg']:.6f} · "
             f"combined {scores['combined_weighted_f1']:.6f}**.", "",
             *[f"- Task {row['task']} selected update {row['selected_update']} on the internal holdout. "
               f"Completed {row['training']['updates']} updates in "
               f"{row['training']['training_seconds']:.1f} training seconds with "
               f"{row['training']['peak_allocated_gib']:.2f} GiB peak allocated. "
               f"Dev had {row['dev']['invalid']} invalid and {row['dev']['clipped']} clipped rows."
               for row in results], "",
             f"- Evaluation report `{folder / 'report' / 'EXPERIMENT-2-REPORT.md'}`.",
             f"- Experiment 1 audit `{folder / 'pilot-audit.md'}`.", "", end]
    block = "\n".join(lines)
    text = path.read_text(encoding="utf-8")
    if marker in text:
        before, rest = text.split(marker, 1)
        _, after = rest.split(end, 1)
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    save_text(path, text)
