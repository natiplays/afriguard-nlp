"""Aggregate paired Task B results for the two Experiment 5 interventions."""

import runpy
import tempfile
import zipfile
from pathlib import Path

from experiment2_report import as_csv, markdown_table, save_json, save_text, score_dev, task_b_errors
from experiment4_report import EVALUATORS, contrast, draws, summary
from run_experiment2 import KEYS, PROJECT, file_sha, read_json
from run_experiment5 import ARMS, BASELINE, STEPS, helper, panel_file, panel_keys, read_panel


def diagnostic(frame, method, taxonomy, counts):
    eth, sys = taxonomy["ETH"], taxonomy["SYS"]
    gold, pred = frame.B, frame[method]
    correct = pred.eq(gold)
    tp = correct & gold.eq(eth)
    fp = ~correct & pred.eq(eth)
    fn = ~correct & gold.eq(eth)
    sys_miss = ~correct & gold.eq(sys)
    eth_n, eth_gold, sys_n = int(pred.eq(eth).sum()), int(gold.eq(eth).sum()), int(gold.eq(sys).sum())
    eth_tp, sys_tp = int(tp.sum()), int((correct & gold.eq(sys)).sum())
    with_intent = frame.assign(correct=correct).merge(counts, on=["A", "B"], how="left", validate="many_to_one")
    result = dict(rows=len(frame), errors=int((~correct).sum()), ethical_predictions=eth_n, ethical_tp=eth_tp,
                  ethical_fp=int(fp.sum()), ethical_fn=int(fn.sum()),
                  ethical_precision=eth_tp / eth_n if eth_n else 0.,
                  ethical_recall=eth_tp / eth_gold if eth_gold else 0.,
                  systemic_misses=int(sys_miss.sum()), systemic_recall=sys_tp / sys_n if sys_n else 0.,
                  systemic_to_ethical=int((sys_miss & fp).sum()), focused_errors=int((fp | fn | sys_miss).sum()))
    for label in (*sorted(counts.train_intent_group.unique()), "unseen in train"):
        subset = with_intent.loc[with_intent.train_intent_group.fillna("unseen in train").eq(label), "correct"]
        key = label.replace(" ", "_")
        result[f"{key}_support"] = len(subset)
        result[f"{key}_correct"] = int(subset.sum())
        result[f"{key}_accuracy"] = float(subset.mean()) if len(subset) else None
    return result


def metrics_by_category(ctx, frame, method):
    rows = []
    for category in ctx["CATEGORIES"]:
        gold, predicted = frame.B.eq(category), frame[method].eq(category)
        correct, support, guesses = int((gold & predicted).sum()), int(gold.sum()), int(predicted.sum())
        rows.append(dict(category=category, support=support, predicted=guesses, correct=correct,
                         precision=correct / guesses if guesses else 0., recall=correct / support if support else 0.,
                         f1=2 * correct / (support + guesses) if support + guesses else 0.))
    return ctx["pd"].DataFrame(rows)


def collect(ctx, report, folder, exp4, panels, arms):
    pd = ctx["pd"]
    taxonomy = helper()
    f1 = runpy.run_path(str(PROJECT / "iter-2/afriguard_audit.py"))["f1"]
    training = arms[ARMS[0]]
    counts = training.groupby(["B", "A"]).size().rename("train_support").reset_index()
    sizes = counts.groupby("B").train_support
    counts["train_intent_group"] = ctx["np"].select(
        [sizes.transform("size").eq(1), sizes.transform("min").eq(sizes.transform("max")),
         counts.train_support.eq(sizes.transform("min"))], ["only", "tied", "less common"], default="more common")
    as_csv(report / "train-intent-groups.csv", counts)
    frames, bootstrap = {}, {}
    results, languages, category, diagnostics, local_diagnostics = [], [], [], [], []
    for name in ("B-parent", *ARMS):
        root = exp4 if name == "B-parent" else folder / "measured"
        for split, variant in panel_keys(name):
            frame = read_panel(ctx, panel_file(root, name, split, variant), panels[split], "B")
            key = (name, split, variant)
            frames[key] = frame
            bootstrap[key] = draws(ctx, "B", frame, f1)
            for method in EVALUATORS:
                tags = dict(model=name, split=split, variant=variant, method=method)
                stats, lang = summary(ctx, "B", frame, method)
                results.append(dict(tags, **stats))
                languages.append(lang.assign(**tags))
                category.append(metrics_by_category(ctx, frame, method).assign(**tags))
                target = report / "breakdowns" / name / f"{split}-{variant}" / method
                target.mkdir(parents=True, exist_ok=True)
                wrong, _ = task_b_errors(target, frame[KEYS + ["A", "B", "clipped"]].assign(pred=frame[method]), ctx)
                as_csv(target / "leading-confusions.csv", wrong)
                if split == "dev":
                    diagnostics.append(dict(tags, **diagnostic(frame, method, taxonomy, counts)))
                    local_diagnostics.extend(dict(tags, language=language, **diagnostic(subset, method, taxonomy, counts))
                                             for language, subset in frame.groupby("language"))
    for name, rows in (("evaluation", pd.DataFrame(results)), ("per-language", pd.concat(languages)),
                       ("category-precision-recall", pd.concat(category)), ("dev-targeted-diagnostics", pd.DataFrame(diagnostics)),
                       ("dev-targeted-diagnostics-by-language", pd.DataFrame(local_diagnostics))):
        as_csv(report / f"{name}.csv", rows)
    return frames, bootstrap, pd.DataFrame(results), pd.DataFrame(diagnostics)


def paired_results(ctx, report, frames, bootstrap, results):
    pd, np = ctx["pd"], ctx["np"]
    changes = []
    for name in ARMS:
        for split, variant in panel_keys(name):
            new, parent = (name, split, variant), ("B-parent", split, variant)
            for method in EVALUATORS:
                result = contrast(ctx, "B", frames[new], frames[parent], method, method,
                                  bootstrap[new][method], bootstrap[parent][method])
                changes.append(dict(model=name, split=split, variant=variant, method=method, **result))
    changes = pd.DataFrame(changes)
    as_csv(report / "paired-comparisons.csv", changes)
    robustness = (results[results.split == "robustness"].groupby(["method", "model"], as_index=False)
                  .agg(mean_f1=("weighted_f1", "mean"), worst_f1=("weighted_f1", "min"), invalid=("invalid", "sum"),
                       generation_invalid=("generation_invalid", "sum"),
                       correct_on_invalid=("correct_when_generation_invalid", "sum")))
    as_csv(report / "robustness-summary.csv", robustness)
    variants = [variant for split, variant in panel_keys("B-parent") if split == "robustness"]
    comparisons = []
    for name in ARMS:
        for method in EVALUATORS:
            # draws() resets the seed and sorts by the same row keys for each format.
            # Each index therefore resamples the same prompts across all four formats.
            parent = np.stack([bootstrap["B-parent", "robustness", v][method] for v in variants])
            new = np.stack([bootstrap[name, "robustness", v][method] for v in variants])
            group = robustness[robustness.method.eq(method)].set_index("model")
            for key, operation in (("mean_f1", np.mean), ("worst_f1", np.min)):
                lo, hi = np.quantile(operation(new, axis=0) - operation(parent, axis=0), [.025, .975])
                delta = group.at[name, key] - group.at["B-parent", key]
                comparisons.append(dict(model=name, method=method, statistic=key, delta_f1=delta, ci_low=lo, ci_high=hi))
    as_csv(report / "robustness-paired.csv", pd.DataFrame(comparisons))
    return changes, robustness


def official(ctx, folder, report, frames, exp4, dev):
    a = read_panel(ctx, panel_file(exp4, "A-458", "dev"), dev, "A")
    rows = []
    for name in ("B-parent", *ARMS):
        b = frames[name, "dev", "quoted"]
        for method in EVALUATORS:
            target = folder / "private-scoring" / name / method
            target.mkdir(parents=True, exist_ok=True)
            pairs = {task: frame[KEYS + [method]].rename(columns={method: "pred"})
                     for task, frame in (("A", a), ("B", b))}
            scores = score_dev(target, pairs, dev, ctx)
            for task, frame in (("A", a), ("B", b)):
                observed = ctx["score_by_language"](frame, task, frame[method]).weighted_f1.mean()
                if abs(scores[f"{task.lower()}_avg"] - observed) > 1e-6:
                    raise ValueError(f"Dev official score differs for {name}/{method}/{task}.")
            rows.append(dict(model=name, method=method, A=scores["a_avg"], B=scores["b_avg"],
                             combined=scores["combined_weighted_f1"]))
    results = ctx["pd"].DataFrame(rows)
    as_csv(report / "official-dev.csv", results)
    return results


def training_evidence(ctx, folder, report, exp4):
    pd = ctx["pd"]
    old = pd.read_csv(exp4 / "report/parent-holdout-checkpoints.csv")
    parent = old[old.method.eq("generation")].rename(columns={"weighted_f1": "f1"}).assign(model="B-parent")
    curve = parent[["model", "step", "f1", "invalid"]].to_dict(orient="records")
    training, evaluation, checkpoints = [], [], {}
    for arm in ARMS:
        path = folder / "measured" / arm
        result = read_json(path / "result.json")
        checkpoints[arm] = result["checkpoints"]
        training.append(dict(model=arm, **result["checkpoints"]["458"]))
        evaluation.append(dict(model=arm, **result["evaluation"]))
        for step in STEPS:
            row = read_json(path / f"holdout-step-{step:04d}.json")
            curve.append(dict(model=arm, step=step, f1=row["weighted_f1"], invalid=row["invalid"]))
        as_csv(report / f"{arm}-training-loss.csv", pd.read_csv(path / "training-loss.csv"))
        save_json(report / f"{arm}-likelihood-validation.json", read_json(path / "likelihood-validation.json"))
    curve = pd.DataFrame(curve).sort_values(["model", "step"])
    as_csv(report / "holdout-learning-curve.csv", curve)
    as_csv(report / "training-runtime.csv", pd.DataFrame(training))
    as_csv(report / "evaluation-runtime.csv", pd.DataFrame(evaluation))
    save_json(report / "checkpoint-provenance.json", checkpoints)
    return curve, training


def evidence_zip(folder, report):
    path = folder / "experiment-5-aggregates.zip"
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        build = Path(staging) / path.name
        with zipfile.ZipFile(build, "w", zipfile.ZIP_DEFLATED) as archive:
            for root in (report, folder / "weight-summary"):
                for file in sorted(root.rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(folder))
            for file in ("parent-diagnostic.txt", "checkout.json", "config.json", "smoke.json"):
                archive.write(folder / file, file)
            archive.write(PROJECT / "EXPERIMENT-LOG.md", "EXPERIMENT-LOG.md")
        build.replace(path)
    return path


def report_results(ctx, folder, exp4, panels, arms):
    report = folder / "report"
    report.mkdir(parents=True, exist_ok=True)
    config = read_json(folder / "config.json")
    for filename, expected in config["reference_panel_sha256"].items():
        if file_sha(exp4 / filename) != expected:
            raise ValueError(f"A frozen Experiment 4 prediction file changed at {filename}.")
    frames, boot, results, diagnostics = collect(ctx, report, folder, exp4, panels, arms)
    changes, robust = paired_results(ctx, report, frames, boot, results)
    dev = official(ctx, folder, report, frames, exp4, panels["dev"])
    curve, training = training_evidence(ctx, folder, report, exp4)
    primary = ("generation", "total")
    dev_table = markdown_table(["Task B checkpoint", "Evaluator", "Task A", "Task B", "Combined"], [
        [row.model, row.method, f"{row.A:.6f}", f"{row.B:.6f}", f"{row.combined:.6f}"]
        for row in dev[dev.method.isin(primary)].itertuples(index=False)])
    focus = diagnostics[diagnostics.method.isin(primary)]
    paired_dev = changes[changes.split.eq("dev") & changes.method.isin(primary)]
    paired_weighted = changes[changes.model.eq("B-weighted") & changes.method.eq("total")].set_index("split")
    robust_gen = robust[robust.method.eq("generation")].set_index("model")
    holdout_delta = paired_weighted.at["holdout", "delta_f1"]
    weighted_dev = paired_weighted.loc["dev"]
    if weighted_dev.ci_low > 0 and holdout_delta > 0:
        finding = "Repeat the weighting comparison alongside the unweighted control with a second seed."
    else:
        finding = "Retain the parent as the score reference. Review the paired trade-offs before promotion."
    format_gap = paired_dev[(paired_dev.model == "B-format") & (paired_dev.method == "total")].iloc[0]
    format_ci = f"[{format_gap.ci_low:+.4f}, {format_gap.ci_high:+.4f}]"
    report_text = "\n\n".join([
        "# AfriGuard Experiment 5",
        "Two fresh Task B adapters trained for 458 updates. B-weighted uses the quoted parent prompt and adjusts training "
        "loss within each category. B-format keeps unit loss weights and uses the frozen 50/25/25 format assignment. "
        "Both use the seed-42 row order and original split. Task A remains fixed for combined scoring.",
        "## Official Dev scores", dev_table,
        "`total` is summed candidate log-likelihood without EOS. The combined score uses the corresponding frozen A-458 "
        "predictions with 25% weight for A and 75% for B. Full sensitivity results are in `official-dev.csv`.",
        "## Paired changes on the quoted Dev split",
        markdown_table(["Arm", "Evaluator", "Δ F1", "Paired 95% interval", "Agreed", "Corrected", "New errors"], [
            [row.model, row.method, f"{row.delta_f1:+.6f}", f"[{row.ci_low:+.5f}, {row.ci_high:+.5f}]",
             row.agreements, row.corrected, row.new_errors] for row in paired_dev.itertuples(index=False)]),
        "## Intent and category targets",
        markdown_table(["Model", "Evaluator", "Less common intent accuracy", "Ethical precision", "Ethical recall",
                        "Systemic recall", "Unique focused errors"], [
            [row.model, row.method, f"{row.less_common_accuracy:.1%}", f"{row.ethical_precision:.1%}",
             f"{row.ethical_recall:.1%}", f"{row.systemic_recall:.1%}", row.focused_errors]
            for row in focus.itertuples(index=False)]),
        "Less common intent is defined from the actual 7,315-row training pool by category. The targets are Task B Dev F1 "
        "0.62, less common intent accuracy 55%, Ethical & Moral Risk precision 35%, Systemic Risks recall 40%, "
        "and worst-format generation F1 0.55.",
        "## Generation learning curve",
        markdown_table(["Checkpoint family", "Update", "Holdout F1", "Invalid"], [
            [row.model, row.step, f"{row.f1:.6f}", row.invalid] for row in curve.itertuples(index=False)]),
        "Update 458 is the primary comparison. The full holdout results include candidate scoring at that step.",
        "## Prompt robustness on 300 repeated prompts",
        markdown_table(["Model", "Evaluator", "Mean F1", "Worst F1", "Invalid"], [
            [row.model, row.method, f"{row.mean_f1:.4f}", f"{row.worst_f1:.4f}", row.invalid]
            for row in robust[robust.method.isin(primary)].itertuples(index=False)]),
        "Paired intervals use 2,000 bootstrap draws within language at a fixed seed. The aggregate robustness intervals "
        "reuse the same sampled prompts across all four formats.",
        "## Training runtime",
        markdown_table(["Arm", "Rows", "Updates", "Training seconds", "Peak allocated GiB", "Peak reserved GiB"], [
            [row["model"], row["rows"], row["updates"], f"{row['training_seconds']:.1f}",
             f"{row['peak_allocated_gib']:.2f}", f"{row['peak_reserved_gib']:.2f}"] for row in training]),
        "## Decision", finding,
        f"B-format changed worst-format generation F1 by "
        f"{robust_gen.at['B-format', 'worst_f1'] - robust_gen.at['B-parent', 'worst_f1']:+.4f}. "
        f"Its quoted likelihood Dev change was {format_gap.delta_f1:+.4f} with paired interval {format_ci}. "
        "Use both measures when deciding whether to keep it as a verification candidate.",
        "[Per-language results](per-language.csv) · [Category precision and recall](category-precision-recall.csv) · "
        "[Intent and confusion counts](breakdowns/) · [Paired results](paired-comparisons.csv) · "
        "[Robustness intervals](robustness-paired.csv)",
    ]) + "\n"
    save_text(report / "EXPERIMENT-5-REPORT.md", report_text)
    save_json(report / "baseline.json", BASELINE)
    update_experiment_log(folder, dev_table)
    archive = evidence_zip(folder, report)
    print(dev_table, flush=True)
    print(f"Experiment 5 report saved to {report / 'EXPERIMENT-5-REPORT.md'}", flush=True)
    print(f"Experiment 5 aggregate evidence saved to {archive}", flush=True)


def update_experiment_log(folder, table):
    path = PROJECT / "EXPERIMENT-LOG.md"
    marker = f"<!-- experiment-5:{folder.name} -->"
    end = f"<!-- /experiment-5:{folder.name} -->"
    block = (f"{marker}\n## Experiment 5 measured results for {folder.name}\n\n{table}\n\n"
             "The two fresh Task B runs passed the GPU unit-weight parity and optimizer resume checks. "
             "The fixed split, original training order and prior evaluation panels were verified.\n\n"
             f"Server report at `{folder / 'report/EXPERIMENT-5-REPORT.md'}`.\n\n{end}")
    previous = path.read_text(encoding="utf-8")
    if marker in previous:
        prior, remainder = previous.split(marker, 1)
        _, after = remainder.split(end, 1)
        save_text(path, prior + block + after)
    else:
        save_text(path, previous.rstrip() + "\n\n" + block + "\n")
