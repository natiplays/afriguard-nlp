"""Produce aggregate continuation reports without exporting individual prompts or replies."""

import runpy
import tempfile
import zipfile
from pathlib import Path

from experiment2_report import (
    as_csv,
    markdown_table,
    save_json,
    save_text,
    score_dev,
    task_b_errors,
)
from experiment3_reference import REFERENCE, read_series
from run_experiment2 import KEYS, PROJECT


def paired(ctx, candidate, reference, interval, label):
    a = candidate[KEYS + ["B", "pred"]].merge(
        reference[KEYS + ["B", "pred"]], on=KEYS, suffixes=("_new", "_ref"),
        validate="one_to_one", how="outer", indicator=True,
    )
    if not a._merge.eq("both").all() or not a.B_new.eq(a.B_ref).all():
        raise ValueError("Paired candidate and reference differ in IDs or gold labels.")
    a = a.sort_values(KEYS)
    if len(a) != 1200 or not a.groupby("language").size().eq(120).all():
        raise ValueError("A paired comparison requires all 120 Dev rows for each language.")
    labels = {name: index for index, name in enumerate(ctx["CATEGORIES"])}
    codes = [a[column].map(labels).fillna(len(labels)).to_numpy("int64").reshape(10, 120)
             for column in ("B_ref", "pred_new", "pred_ref")]
    lo, hi = interval(*codes, 2000)
    now = a.pred_new.eq(a.B_ref)
    before = a.pred_ref.eq(a.B_ref)
    scores = [ctx["score_by_language"](a, "B_ref", a[column]).weighted_f1.mean()
              for column in ("pred_new", "pred_ref")]
    return dict(comparison=label, delta_f1=float(scores[0] - scores[1]), ci_low=float(lo),
                ci_high=float(hi), corrected=int((now & ~before).sum()), new_errors=int((before & ~now).sum()),
                both_wrong=int((~now & ~before).sum()))


def log_measured(folder, table, report_path):
    log = PROJECT / "EXPERIMENT-LOG.md"
    marker = f"<!-- experiment-3:{folder.name} -->"
    end = f"<!-- /experiment-3:{folder.name} -->"
    block = f"{marker}\n### Experiment 3 measured results for {folder.name}\n\n{table}\n\n"
    block += f"Server report at `{report_path}`.\n\n{end}"
    text = log.read_text(encoding="utf-8")
    if marker in text:
        before, remainder = text.split(marker, 1)
        _, after = remainder.split(end, 1)
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    save_text(log, text)


def archive_aggregates(folder, report):
    sources = [folder / "experiment-2-diagnostic.md",
               folder / "reference-format" / "format-investigation.md",
               folder / "reference-format" / "factorial.csv",
               folder / "reference-format" / "rendered-probe.json"]
    sources += sorted(path for path in report.rglob("*") if path.suffix in {".md", ".csv", ".json"})
    path = folder / "experiment-3-aggregates.zip"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staged = Path(temp) / path.name
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as archive:
            for source in sources:
                archive.write(source, source.relative_to(folder))
        staged.replace(path)
    return path


def report_results(ctx, folder, identity, results, dev, reference, parent_hold, revision):
    pd = ctx["pd"]
    report = folder / "report"
    report.mkdir(parents=True, exist_ok=True)
    if {result["arm"] for result in results} != {"B-control", "B-mixed"}:
        raise ValueError("Both continuation arms are required for the paired report.")
    answers, summary = {}, {}
    base_dir = report / "Experiment-2-update-458"
    base_dir.mkdir(exist_ok=True)
    task_b_errors(base_dir, reference["B"], ctx)
    lang = [ctx["score_by_language"](reference["B"], "B", reference["B"].pred).assign(arm="458")]
    lead_errors, checkpoint_rows, formats, training = [], [], [], []
    for result in results:
        arm = result["arm"]
        arm_path = report / arm
        arm_path.mkdir(exist_ok=True)
        prediction = read_series(ctx, Path(result["directory"]) / "dev-selected.csv", dev)
        answers[arm] = prediction
        official = score_dev(arm_path, {"A": reference["A"], "B": prediction}, dev, ctx)
        if (official["a_avg"] != REFERENCE["a_avg"]
                or abs(official["b_avg"] - result["dev"]["weighted_f1"]) > 1e-6):
            raise ValueError("The official score differs from fixed A or locally scored B.")
        summary[arm] = official
        wrong, _ = task_b_errors(arm_path, prediction, ctx)
        as_csv(arm_path / "leading-confusions.csv", wrong)
        lead_errors.extend([[arm, row.B, row.pred, row.count]
                            for row in wrong.head(5).itertuples(index=False)])
        lang.append(ctx["score_by_language"](prediction, "B", prediction.pred).assign(arm=arm))
        training.extend([dict(meta, arm=arm) for meta in result["checkpoints"]])
        for row in result["curve"]:
            checkpoint_rows.append(dict(row["holdout"], arm=arm))
            formats.extend(dict(check, arm=arm, panel="checkpoint-100") for check in row["robustness"])
        formats.extend(dict(check, arm=arm, panel="final-300") for check in result["robustness"])
    as_csv(report / "dev-summary.csv", pd.DataFrame([
        dict(result["dev"], arm=result["arm"], chosen_step=result["selected_update"],
             A=summary[result["arm"]]["a_avg"], B=summary[result["arm"]]["b_avg"],
             combined=summary[result["arm"]]["combined_weighted_f1"]) for result in results]))
    fixed_a = ctx["score_by_language"](reference["A"], "A", reference["A"].pred)
    fixed_a = fixed_a[["language", "weighted_f1"]].rename(columns={"weighted_f1": "fixed_a_f1"})
    by_lang = pd.concat(lang, ignore_index=True).merge(fixed_a, on="language", validate="many_to_one")
    as_csv(report / "dev-per-language.csv", by_lang)
    as_csv(report / "holdout-checkpoints.csv", pd.DataFrame(checkpoint_rows))
    as_csv(report / "prompt-robustness.csv", pd.DataFrame(formats))
    as_csv(report / "training-checkpoints.csv", pd.DataFrame(training))
    bootstrap = runpy.run_path(str(PROJECT / "iter-2" / "afriguard_audit.py"))["paired_ci"]
    pairs = [
        paired(ctx, answers["B-control"], reference["B"], bootstrap, "Control vs Experiment 2 update 458"),
        paired(ctx, answers["B-mixed"], reference["B"], bootstrap, "Mixed vs Experiment 2 update 458"),
        paired(ctx, answers["B-mixed"], answers["B-control"], bootstrap, "Selected mixed vs selected control"),
    ]
    as_csv(report / "paired-dev.csv", pd.DataFrame(pairs))
    scores = [["Experiment 2 update 458", 458, f"{REFERENCE['a_avg']:.6f}", f"{REFERENCE['b_avg']:.6f}",
               f"{REFERENCE['combined_weighted_f1']:.6f}"]]
    steps = {res["arm"]: res["selected_update"] for res in results}
    scores += [[arm, steps[arm], f"{v['a_avg']:.6f}", f"{v['b_avg']:.6f}",
                f"{v['combined_weighted_f1']:.6f}"] for arm, v in summary.items()]
    leaderboard = markdown_table(["Arm", "Selected update", "A fixed", "B", "Combined"], scores)
    curves = {arm: {row["step"]: row for row in checkpoint_rows if row["arm"] == arm} for arm in steps}
    base = ctx["score_by_language"](parent_hold, "B", parent_hold.pred).weighted_f1.mean()
    final_format_rows = []
    for arm in steps:
        for flag in ("disabled", "native_default"):
            matched = [row for row in formats if row["panel"] == "final-300" and row["arm"] == arm
                       and row["flag"] == flag]
            final_format_rows.append([arm, flag, f"{sum(r['weighted_f1'] for r in matched)/len(matched):.4f}",
                                      f"{min(r['weighted_f1'] for r in matched):.4f}",
                                      sum(r["invalid"] for r in matched), sum(r["ended_with_eos"] for r in matched),
                                      sum(r["clipped"] for r in matched)])
    pivot = pd.concat(lang, ignore_index=True).pivot(index="language", columns="arm", values="weighted_f1")
    fixed_a_scores = fixed_a.set_index("language").fixed_a_f1
    if max(v["b_avg"] for v in summary.values()) < REFERENCE["b_avg"]:
        recommendation = "Both continuation arms regressed on quoted Dev. Retain Experiment 2 update 458."
    else:
        best = max(summary, key=lambda key: summary[key]["b_avg"])
        other = next(arm for arm in steps if arm != best)
        system_invalid = {arm: sum(row["invalid"] for row in formats if row["arm"] == arm
                                  and row["panel"] == "final-300" and row["variant"] == "system")
                          for arm in steps}
        recommendation = f"Retain {best} as the stronger quoted-Dev checkpoint."
        if system_invalid[other] < system_invalid[best]:
            recommendation += f" Keep {other} as the robustness candidate for further verification."
        recommendation += " Confirm a close win with a new training seed before a final choice."
    parts = [
        "# AfriGuard Experiment 3 results",
        "The two arms continued the same Task B update-458 optimizer and trainable adapter state. "
        "Task A predictions are the exact stored Experiment 2 predictions. Scoring was local.",
        leaderboard,
        f"Checkout `{revision}`. Pinned base `{identity['revision']}`. "
        f"Parent adapter SHA-256 `{identity['parent_adapter_sha256']}`. "
        f"Order seed {identity['order_seed']} and format seed {identity['format_seed']}.",
        "## Same-update holdout comparison",
        markdown_table(["Update", "Control official metric", "Mixed official metric", "Control equal-category",
                        "Mixed equal-category", "Mixed minus control"], [
            [step, f"{row['weighted_f1']:.4f}", f"{curves['B-mixed'][step]['weighted_f1']:.4f}",
             f"{row['equal_category_f1']:.4f}", f"{curves['B-mixed'][step]['equal_category_f1']:.4f}",
             f"{curves['B-mixed'][step]['weighted_f1']-row['weighted_f1']:+.4f}"]
            for step, row in curves["B-control"].items()]),
        f"The parent scored {base:.4f} on the same holdout. Control minus the parent measures longer "
        "training in the original format. Matched-step mixed minus control measures the format-mixture "
        "change. Dev compares the independently selected finalists.",
        "## Paired Dev comparison",
        markdown_table(["Comparison", "Δ weighted F1", "95% paired interval", "Corrected", "New errors"], [
            [row["comparison"], f"{row['delta_f1']:+.5f}",
             f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]", row["corrected"], row["new_errors"]]
            for row in pairs]),
        "Intervals use 2,000 within-language paired row resamples. They leave training-seed uncertainty "
        "and any related scenarios unmeasured.",
        "## Dev F1 by language",
        markdown_table(["Language", "A fixed", "B parent", "B control", "B mixed"], [
            [ctx["LANG"][code], f"{fixed_a_scores[code]:.4f}",
             *[f"{pivot.at[code, arm]:.4f}" for arm in ("458", "B-control", "B-mixed")]]
            for code in ctx["LANG"]]),
        "## Largest Dev confusions",
        markdown_table(["Arm", "Gold", "Predicted", "Count"], lead_errors),
        "The report folders contain all-category matrices, separate safe and unsafe matrices, "
        "and recall by category, intent and language.",
        "## Final robustness panel",
        markdown_table(["Arm", "Thinking", "Mean F1", "Worst F1", "Invalid", "With EOS", "Clipped"],
                       final_format_rows),
        "Counts aggregate the four formats across 300 rows each. Compare the 100-row checkpoint "
        "system-role counts against the two-invalid-label goal per format and thinking setting.",
        markdown_table(["Arm", "Update", "Thinking", "System F1", "System invalid / 100"], [
            [row["arm"], row["step"], row["flag"], f"{row['weighted_f1']:.4f}", row["invalid"]]
            for row in formats if row["panel"] == "checkpoint-100" and row["variant"] == "system"]),
        "## Training and inference telemetry",
        markdown_table(["Arm", "Rows in continuation", "Update-loop seconds", "Peak allocated GiB",
                        "Peak reserved GiB", "Dev seconds per prompt", "Dev invalid", "Dev clipped"], [
            [r["arm"], r["checkpoints"][-1]["second_epoch_rows"], f"{r['checkpoints'][-1]['training_seconds']:.1f}",
             f"{r['checkpoints'][-1]['peak_allocated_gib']:.2f}", f"{r['checkpoints'][-1]['peak_reserved_gib']:.2f}",
             f"{r['dev']['seconds_per_prompt']:.3f}", r["dev"]["invalid"], r["dev"]["clipped"]] for r in results]),
        "**Recommendation.** " + recommendation,
        "[Experiment 2 CPU diagnostic](../experiment-2-diagnostic.md) · "
        "[Parent format investigation](../reference-format/format-investigation.md) · "
        "[Full robustness results](prompt-robustness.csv) · [Run and checkpoint metadata](results.json)",
    ]
    report_path = report / "EXPERIMENT-3-REPORT.md"
    save_text(report_path, "\n\n".join(parts) + "\n")
    save_json(report / "results.json", dict(identity=identity, arms=results, scores=summary,
              paired=pairs, checkout=revision, recommendation=recommendation))
    archive = archive_aggregates(folder, report)
    log_measured(folder, leaderboard, report_path)
    print(leaderboard, flush=True)
    print(f"Experiment 3 report saved to {report_path}", flush=True)
    print(f"Aggregate evidence saved to {archive}", flush=True)
