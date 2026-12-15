"""Aggregate likelihood and generation results with matched-row comparisons."""

import runpy
import tempfile
import zipfile
from pathlib import Path

from experiment2_report import (
    as_csv,
    combined,
    markdown_table,
    save_json,
    save_text,
    score_dev,
    task_a_errors,
    task_b_errors,
)
from experiment4_reference import METHODS
from run_experiment2 import KEYS, PROJECT, file_sha, read_json

EVALUATORS = ("generation",) + METHODS
DRAW_COUNT = 2000


def summary(ctx, task, frame, method):
    per_language = ctx["score_by_language"](frame, task, frame[method])
    valid = frame[method].ne(ctx["INVALID"])
    gen_valid = frame.generation.ne(ctx["INVALID"])
    invalid_generations = int((~gen_valid).sum())
    recovered = int((~gen_valid & frame[method].eq(frame[task])).sum())
    return dict(weighted_f1=float(per_language.weighted_f1.mean()), rows=len(frame),
                invalid=int((~valid).sum()), wrong_valid=int((valid & frame[method].ne(frame[task])).sum()),
                clipped=int(frame.clipped.sum()), generation_invalid=invalid_generations,
                correct_when_generation_invalid=recovered,
                accuracy_when_generation_invalid=recovered / invalid_generations if invalid_generations else None,
                generation_capped_without_eos=int(frame.at_limit_without_eos.sum()),
                generation_ended_with_eos=int(frame.ended_with_eos.sum())), per_language


def draws(ctx, task, frame, f1):
    """Reset the seed for each score so identical panels use shared row draws."""
    labels = ["safe", "unsafe"] if task == "A" else ctx["CATEGORIES"]
    mapping = {label: i for i, label in enumerate(labels)}
    np = ctx["np"]
    rng = np.random.default_rng(42)
    results = {method: np.zeros(DRAW_COUNT) for method in EVALUATORS}
    for _, subset in frame.sort_values(KEYS).groupby("language", sort=True):
        index = rng.integers(len(subset), size=(DRAW_COUNT, len(subset)))
        truth = subset[task].map(mapping).to_numpy("int64")[index]
        for method in EVALUATORS:
            guesses = subset[method].map(mapping).fillna(10).to_numpy("int64")[index]
            results[method] += f1(truth, guesses) / 10
    return results


def contrast(ctx, task, current, base, current_method, base_method, draw_current, draw_base):
    joined = current[KEYS + [task, current_method]].rename(columns={current_method: "current"}).merge(
        base[KEYS + [task, base_method]].rename(columns={base_method: "reference"}),
        on=KEYS, how="outer", suffixes=("", "_gold"), validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all() or not joined[task].eq(joined[f"{task}_gold"]).all():
        raise ValueError("The paired comparison received different IDs or targets.")
    now_correct, before_correct = joined.current.eq(joined[task]), joined.reference.eq(joined[task])
    previously_invalid = joined.reference.eq(ctx["INVALID"])
    lo, hi = ctx["np"].quantile(draw_current - draw_base, [0.025, 0.975])
    new_f1 = ctx["score_by_language"](joined, task, joined.current).weighted_f1.mean()
    old_f1 = ctx["score_by_language"](joined, task, joined.reference).weighted_f1.mean()
    return dict(delta_f1=float(new_f1 - old_f1), ci_low=float(lo), ci_high=float(hi), rows=len(joined),
                agreements=int(joined.current.eq(joined.reference).sum()),
                corrected=int((now_correct & ~before_correct).sum()),
                new_errors=int((~now_correct & before_correct).sum()),
                reference_invalid=int(previously_invalid.sum()),
                correct_on_reference_invalid=int((previously_invalid & now_correct).sum()))


def evaluate_models(ctx, folder, report, models):
    pd = ctx["pd"]
    f1 = runpy.run_path(str(PROJECT / "iter-2" / "afriguard_audit.py"))["f1"]
    metrics, languages, changes, diagnostics = [], [], [], []
    frames, boot = {}, {}
    for name, entry in models.items():
        task = entry["task"]
        root = folder / name
        artifacts = [("holdout", "quoted")]
        if not name.startswith("B-early-"):
            artifacts.append(("dev", "quoted"))
            if task == "B":
                artifacts += [("robustness", label) for label in ("quoted", "plain", "system", "unseen")]
        for split, variant in artifacts:
            filename = root / f"{split}-{variant}-paired.csv"
            frame = pd.read_csv(filename, dtype={"id": str, "language": str}, keep_default_na=False)
            key = (name, split, variant)
            if frame.duplicated(KEYS).any() or len(frame.language.unique()) != 10:
                raise ValueError(f"Invalid evaluation keys in {filename}.")
            labels = {"safe", "unsafe"} if task == "A" else set(ctx["CATEGORIES"])
            if any(not set(frame[method]) <= labels for method in METHODS):
                raise ValueError(f"Unexpected or invalid likelihood label in {filename}.")
            frames[key] = frame
            boot[key] = draws(ctx, task, frame, f1)
            prefix = dict(model=name, task=task, step=entry["step"], split=split, variant=variant)
            diagnostics.append(dict(prefix, rows=len(frame),
                                    **{f"{method}_changes_vs_total": int(frame[method].ne(frame.total).sum())
                                       for method in METHODS[1:]}))
            for method in EVALUATORS:
                result, lang = summary(ctx, task, frame, method)
                measured = dict(prefix, method=method)
                metrics.append(dict(measured, **result))
                languages.append(lang.assign(**measured))
                breakdown = report / "breakdowns" / name / f"{split}-{variant}" / method
                breakdown.mkdir(parents=True, exist_ok=True)
                labels = frame[KEYS + ["A", "B", "clipped"]].assign(pred=frame[method])
                if task == "B":
                    errors, _ = task_b_errors(breakdown, labels, ctx)
                    as_csv(breakdown / "leading-confusions.csv", errors)
                else:
                    task_a_errors(breakdown, labels)
                if method != "generation":
                    changes.append(dict(measured, reference_model=name, reference_method="generation",
                                        **contrast(ctx, task, frame, frame, method, "generation",
                                                   boot[key][method], boot[key]["generation"])))
    for challenger, base in (("B-control", "B-parent"), ("B-mixed", "B-parent"), ("B-mixed", "B-control")):
        for split in ("holdout", "dev", "robustness"):
            variants = ("quoted", "plain", "system", "unseen") if split == "robustness" else ("quoted",)
            for variant in variants:
                a, b = (challenger, split, variant), (base, split, variant)
                for method in EVALUATORS:
                    changes.append(dict(model=challenger, task="B", step=models[challenger]["step"], split=split,
                                        variant=variant, method=method, reference_model=base, reference_method=method,
                                        **contrast(ctx, "B", frames[a], frames[b], method, method,
                                                   boot[a][method], boot[b][method])))
    as_csv(report / "evaluation.csv", pd.DataFrame(metrics))
    as_csv(report / "per-language.csv", pd.concat(languages, ignore_index=True))
    as_csv(report / "paired-comparisons.csv", pd.DataFrame(changes))
    as_csv(report / "scoring-variant-disagreements.csv", pd.DataFrame(diagnostics))
    return frames, boot, pd.DataFrame(metrics), pd.DataFrame(changes)


def official_combinations(ctx, folder, report, dev, frames, boot):
    a_key = ("A-458", "dev", "quoted")
    rows = []
    for name in ("B-parent", "B-control", "B-mixed"):
        b_key = (name, "dev", "quoted")
        for a_method, b_method in [("generation", "generation"),
                                   *(("generation", m) for m in METHODS),
                                   *((m, m) for m in METHODS)]:
            target = folder / "private-scoring" / name / f"{a_method}-{b_method}"
            target.mkdir(parents=True, exist_ok=True)
            data = {
                task: frames[key][KEYS + [method]].rename(columns={method: "pred"})
                for task, key, method in (("A", a_key, a_method), ("B", b_key, b_method))
            }
            official = score_dev(target, data, dev, ctx)
            for task in ("A", "B"):
                predictions = dev.merge(data[task], on=KEYS, validate="one_to_one")
                measured = ctx["score_by_language"](predictions, task, predictions.pred).weighted_f1.mean()
                if abs(measured - official[task.lower() + "_avg"]) > 1e-6:
                    raise ValueError("Local F1 differs from the official scorer.")
            same_model_base = combined(boot[a_key]["generation"], boot[b_key]["generation"])
            current = combined(boot[a_key][a_method], boot[b_key][b_method])
            lo, hi = ctx["np"].quantile(current - same_model_base, [0.025, .975])
            rows.append(dict(model=name, A_method=a_method, B_method=b_method, A=official["a_avg"],
                             B=official["b_avg"], combined=official["combined_weighted_f1"],
                             delta_vs_generation_ci_low=float(lo), delta_vs_generation_ci_high=float(hi)))
    table = ctx["pd"].DataFrame(rows)
    as_csv(report / "official-dev-combinations.csv", table)
    scores = table.set_index(["model", "A_method", "B_method"]).combined
    as_csv(report / "combined-by-method.csv", ctx["pd"].DataFrame([
        dict(model=name, likelihood_method=method,
             generation_A_and_B=scores[name, "generation", "generation"],
             generation_A_likelihood_B=scores[name, "generation", method],
             likelihood_A_and_B=scores[name, method, method])
        for name in ("B-parent", "B-control", "B-mixed") for method in METHODS
    ]))
    return table


def update_log(path, folder, table):
    marker = f"<!-- experiment-4:{folder.name} -->"
    end = f"<!-- /experiment-4:{folder.name} -->"
    block = (f"{marker}\n### Experiment 4 measured results for {folder.name}\n\n{table}\n\n"
             "The inference-only runner reloaded frozen checkpoints and validated candidate token probabilities and "
             "top labels against unbatched full-vocabulary logits before starting bulk inference. It scored the "
             "original holdout and official Dev with explicit thinking off, and compared the same 300 prompts "
             "across four formats for Task B. Candidate caches record completed rows for resumption. Full settings, "
             "GPU telemetry, and validation outcomes are in the aggregate report.\n\n"
             f"Server report at `{folder / 'report' / 'EXPERIMENT-4-REPORT.md'}`.\n\n{end}")
    original = path.read_text(encoding="utf-8")
    if marker in original:
        prior, tail = original.split(marker, 1)
        _, after = tail.split(end, 1)
        updated = prior + block + after
    else:
        updated = original.rstrip() + "\n\n" + block + "\n"
    save_text(path, updated)


def archive_report(folder, report, experiment3):
    target = folder / "experiment-4-aggregates.zip"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        candidate = Path(temp) / target.name
        with zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED) as archive:
            for artifact in sorted(report.rglob("*")):
                if artifact.is_file() and artifact.suffix in {".md", ".json", ".csv"}:
                    archive.write(artifact, artifact.relative_to(folder))
            archive.write(experiment3, "experiment-3-aggregates.zip")
            archive.write(PROJECT / "EXPERIMENT-LOG.md", "EXPERIMENT-LOG.md")
        candidate.replace(target)
    return target


def report_results(ctx, folder, identity, models, dev, experiment3):
    report = folder / "report"
    report.mkdir(parents=True, exist_ok=True)
    frames, boot, metrics, changes = evaluate_models(ctx, folder, report, models)
    original_audit = {name: read_json(folder / name / "validation.json") for name in models}
    if len({row["tokenizer"]["tokenizer_sha256"] for row in original_audit.values()}) != 1:
        raise ValueError("The frozen checkpoints did not share the pinned tokenizer.")
    instrumentation = []
    for name in models:
        per_panel = [frame for (model, _, _), frame in frames.items() if model == name]
        n = sum(len(frame) for frame in per_panel)
        seconds = sum(float(frame.seconds.sum()) for frame in per_panel)
        generation_seconds = sum(float(frame.generation_seconds.sum()) for frame in per_panel)
        instrumentation.append(dict(model=name, scored_prompts=n, likelihood_seconds=seconds,
                                    likelihood_prompts_per_second=n / seconds,
                                    generation_seconds=generation_seconds,
                                    generation_prompts_per_second=n / generation_seconds,
                                    **read_json(folder / name / "runtime.json")))
    as_csv(report / "runtime.csv", ctx["pd"].DataFrame(instrumentation))
    save_json(report / "validation.json", original_audit)
    combined_results = official_combinations(ctx, folder, report, dev, frames, boot)
    ranking_rows = []
    for split in ("holdout", "dev"):
        subset = metrics[(metrics.split == split) & (metrics.task == "B") &
                         ~metrics.model.str.startswith("B-early-")]
        for method, rows in subset.groupby("method", sort=False):
            order = rows.sort_values(["weighted_f1", "model"], ascending=[False, True])
            ranking_rows.append([split, method, " → ".join(f"{r.model} ({r.weighted_f1:.4f})"
                                                           for r in order.itertuples(index=False))])
    as_csv(report / "rankings.csv", ctx["pd"].DataFrame(ranking_rows, columns=["split", "method", "rank"]))
    early = metrics[(metrics.split == "holdout") &
                    (metrics.model.str.startswith("B-early-") | metrics.model.eq("B-parent"))]
    as_csv(report / "parent-holdout-checkpoints.csv",
           early.sort_values(["method", "weighted_f1", "step"], ascending=[True, False, True]))
    robustness = (metrics[metrics.split == "robustness"].groupby(["model", "method"], as_index=False)
                  .agg(mean_f1=("weighted_f1", "mean"), worst_f1=("weighted_f1", "min"),
                       invalid=("invalid", "sum"), clipped=("clipped", "sum"),
                       generation_invalid=("generation_invalid", "sum"),
                       correct_when_generation_invalid=("correct_when_generation_invalid", "sum")))
    robustness["accuracy_when_generation_invalid"] = (
        robustness.correct_when_generation_invalid / robustness.generation_invalid.where(robustness.generation_invalid > 0)
    )
    as_csv(report / "robustness-summary.csv", robustness)
    ranking = markdown_table(["Split", "Evaluator", "Task B ranking"], ranking_rows)
    main = combined_results[(combined_results.B_method.isin(("generation", "total")))]
    combined_table = markdown_table(["B model", "A evaluator", "B evaluator", "Task A", "Task B", "Combined"],
                                    [[r.model, r.A_method, r.B_method, f"{r.A:.6f}", f"{r.B:.6f}",
                                      f"{r.combined:.6f}"] for r in main.itertuples(index=False)])
    primary = metrics[(metrics.split == "dev") & metrics.method.isin(("generation", "total"))]
    dev_comparison = changes[(changes.split == "dev") & (changes.method == "total")]
    robust_main = robustness[robustness.method.isin(("generation", "total"))]
    challenger = dev_comparison[(dev_comparison.reference_model == "B-parent") &
                                (dev_comparison.reference_method == "total") &
                                (dev_comparison.model != "B-parent") & (dev_comparison.ci_low > 0)]
    recommendation = ("Keep B-parent for now. The matched primary likelihood comparison "
                      "did not establish a Dev advantage for a challenger.")
    if not challenger.empty:
        strongest = challenger.sort_values("delta_f1", ascending=False).iloc[0].model
        recommendation = (f"{strongest} showed a positive paired Dev advantage under summed likelihood. "
                          "Review its generation scores and failures before selecting a verification model.")
    archive_hash = file_sha(experiment3)
    save_json(report / "provenance.json", dict(config=identity, evaluated_checkpoints=models,
              experiment3_archive_sha256=archive_hash))
    text = "\n\n".join([
        "# AfriGuard Experiment 4",
        "Inference-only comparison of four frozen prior checkpoints. The primary local likelihood proxy "
        "sums the full-vocabulary conditional log probabilities for each complete canonical label, excluding "
        "EOS. Mean scoring and both EOS variants share those passes. The organizer's exact likelihood procedure "
        "has not been disclosed. All results below use explicit thinking off and the original native template.",
        "## Dev with local organizer scoring", combined_table,
        "The three combined configurations use generation on both tasks, fixed A generation plus B likelihood, "
        "and likelihood on both tasks respectively. Full results for all sensitivity methods are in the CSV.",
        markdown_table(["Checkpoint", "Evaluator", "F1", "Wrong valid", "Invalid"], [
            [r.model, r.method, f"{r.weighted_f1:.6f}", r.wrong_valid, r.invalid]
            for r in primary.itertuples(index=False)]),
        "## Checkpoint ranking", ranking,
        "The earlier updates, when requested, appear separately as `B-early-125` and `B-early-250` "
        "in holdout results. Holdout and Dev remained fixed.",
        "## Paired Dev changes for the primary likelihood method",
        markdown_table(["Model", "Reference", "Reference method", "Δ F1", "95% interval", "Agreement",
                        "Corrected", "New errors"], [
            [row.model, row.reference_model, row.reference_method, f"{row.delta_f1:+.6f}",
             f"[{row.ci_low:+.5f}, {row.ci_high:+.5f}]", row.agreements, row.corrected, row.new_errors]
            for row in dev_comparison.itertuples(index=False)]),
        "Intervals use 2,000 shared row resamples within language. They capture paired row uncertainty under "
        "the fixed checkpoints. They leave seed variation unmeasured.",
        "## Robustness on the same 300 holdout rows",
        markdown_table(["Model", "Evaluator", "Mean F1", "Worst F1", "Invalid",
                        "Correct on invalid generations"], [
            [r.model, r.method, f"{r.mean_f1:.4f}", f"{r.worst_f1:.4f}", r.invalid,
             f"{r.correct_when_generation_invalid}/{r.generation_invalid} ({r.accuracy_when_generation_invalid:.1%})"
             if r.generation_invalid else "—"] for r in robust_main.itertuples(index=False)]),
        "Mean and worst are over quoted, plain, bare system, and unseen wording. Invalid counts sum "
        "over the four presentations of the 300 rows. Forced choice always produces a candidate label.",
        "## Inference throughput",
        markdown_table(["Model", "Scored prompts", "Likelihood prompts/s", "Generation prompts/s", "Peak allocated GiB",
                        "Peak reserved GiB", "Invocation seconds"], [
            [row["model"], row["scored_prompts"], f"{row['likelihood_prompts_per_second']:.3f}",
             f"{row['generation_prompts_per_second']:.3f}",
             f"{row['peak_allocated_gib']:.2f}", f"{row['peak_reserved_gib']:.2f}",
             f"{row['wall_seconds']:.1f}"] for row in instrumentation]),
        "Throughput sums stored per-prompt times, including rendering. Generation can reuse times from prior experiments. "
        "CUDA peak and invocation time cover the worker's most recent execution, including any generation or cache reuse.",
        "## Decision", recommendation + " Preserve the mixed arm as the format-robustness candidate.",
        "## Evidence files",
        "[Per-language results](per-language.csv) · [Scoring convention flips](scoring-variant-disagreements.csv) · "
        "[Combined F1 by evaluator](combined-by-method.csv) · "
        "[Category, intent, and language breakdowns](breakdowns/) · [Format and generation metrics](evaluation.csv) · "
        "[Full-logit validation and tokenization](validation.json) · [GPU runtime and peak VRAM](runtime.csv) · "
        "[Checkpoint and archive hashes](provenance.json)",
    ]) + "\n"
    save_text(report / "EXPERIMENT-4-REPORT.md", text)
    update_log(PROJECT / "EXPERIMENT-LOG.md", folder, combined_table)
    archive = archive_report(folder, report, experiment3)
    print(combined_table, flush=True)
    print(f"Experiment 4 report saved to {report / 'EXPERIMENT-4-REPORT.md'}", flush=True)
    print(f"Aggregate evidence and original Experiment 3 archive saved to {archive}", flush=True)
