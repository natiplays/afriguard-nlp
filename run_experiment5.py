"""Run the two independent fresh Task B interventions from Experiment 5."""

import argparse
import contextlib
import fcntl
import gc
import io
import os
import runpy
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiment2_report import as_csv, save_json, save_text
from experiment3_reference import FINAL_FORMATS
from experiment4_reference import METHODS, prepare as prepare_four
from experiment5_train import train
from run_experiment2 import (
    KEYS, PROJECT, check_gpu_environment, context_for, evaluate, file_sha,
    load_checkpoint, package_versions, read_json, release_ids,
)
from run_experiment4 import (
    PROBE, builder, helper as scorer, inspect_boundary, probe, render, score_panel, tokenizer_spec,
)

ARMS = ("B-weighted", "B-format")
STEPS = (125, 250, 458)
RECIPE = "afriguard-exp5-fresh-v1"
BASELINE = {"A-458": {"generation": .902346, "total": .903186},
            "B-parent": {"generation": .585974, "total": .585562}}


def helper():
    return runpy.run_path(str(PROJECT / "iter-5/afriguard_exp5.py"))


def panel_file(folder, name, split, variant="quoted"):
    return folder / name / f"{split}-{variant}-paired.csv"


def panel_keys(name):
    result = [("holdout", "quoted"), ("dev", "quoted")]
    if name != "A-458":
        result += [("robustness", variant) for variant in FINAL_FORMATS]
    return result


def read_panel(ctx, path, rows, task):
    pd = ctx["pd"]
    columns = KEYS + ["A", "B"]
    frame = pd.read_csv(path, dtype={key: str for key in KEYS}, keep_default_na=False)
    if (len(frame) != len(rows) or frame.duplicated(KEYS).any()
            or not frame[columns].sort_values(KEYS, ignore_index=True).equals(
                rows[columns].sort_values(KEYS, ignore_index=True))):
        raise ValueError(f"Panel membership or targets changed at {path}.")
    labels = {"safe", "unsafe"} if task == "A" else set(ctx["CATEGORIES"])
    if any(not set(frame[method]) <= labels for method in METHODS) or not set(frame.generation) <= labels | {ctx["INVALID"]}:
        raise ValueError(f"Unexpected candidate or generation labels at {path}.")
    return frame


def prepare(exp2, exp3, exp4, pilot):
    ctx, original, frozen, saved, holdout, dev, fresh, _ = prepare_four(exp2, exp3, pilot)
    panels = dict(holdout=holdout, dev=dev, robustness=fresh)
    config = read_json(exp4 / "config.json")
    provenance = read_json(exp4 / "report/provenance.json")
    if (config != provenance["config"] or config["primary"] != "total" or config["thinking"] is not False
            or any(config[key] != original[key] for key in ("model", "revision", "data_sha256", "holdout_sha256", "versions"))
            or config["input_tokens"] != 384 or config["generation_cap"] != 64):
        raise ValueError("Experiment 4 did not evaluate the pinned model and split with the required settings.")
    hashes = {}
    for name, scores in BASELINE.items():
        entry = provenance["evaluated_checkpoints"][name]
        for field in ("training_id", "adapter_sha256", "adapter_config_sha256", "step", "task"):
            if entry[field] != frozen[name][field] or entry[field] != config["primary_checkpoints"][name][field]:
                raise ValueError(f"Experiment 4 checkpoint identity changed for {name}.")
        for split, variant in panel_keys(name):
            path = panel_file(exp4, name, split, variant)
            frame = read_panel(ctx, path, panels[split], entry["task"])
            hashes[str(path.relative_to(exp4))] = file_sha(path)
            prior = saved[name].get(split) if split != "robustness" else None
            if prior is not None:
                aligned = frame.merge(prior[KEYS + ["pred"]], on=KEYS, validate="one_to_one")
                if not aligned.generation.eq(aligned.pred).all():
                    raise ValueError(f"Experiment 4 generation differs from the frozen checkpoint {name}.")
            if split == "dev":
                for method, expected in scores.items():
                    f1 = ctx["score_by_language"](frame, entry["task"], frame[method]).weighted_f1.mean()
                    if abs(f1 - expected) > 1e-6:
                        raise ValueError(f"Experiment 4 Dev score did not reproduce for {name} {method}.")
    e4_validation = read_json(exp4 / "report/validation.json")
    pinned_tok = e4_validation["B-parent"]["tokenizer"]
    for name in BASELINE:
        if e4_validation[name]["tokenizer"]["tokenizer_sha256"] != pinned_tok["tokenizer_sha256"]:
            raise ValueError("Experiment 4 checkpoints used different tokenizers.")
    source = ctx["load_split"](ctx["DATA"], "train")
    pool, _ = release_ids(ctx, source, dev)
    api = helper()
    arms = api["prepare_arms"](pool, exp2, exp3, ctx["digest"])
    order = pool.sample(frac=1, random_state=original["training_seed"])[KEYS].values.tolist()
    if (original["training_seed"] != 42 or ctx["digest"](order) != original["train_order_sha256"]
            or any(rows[KEYS].values.tolist() != order for rows in arms.values())
            or not ctx["np"].array_equal(api["weights"](arms[ARMS[0]], 0), ctx["np"].ones(len(pool)))):
        raise ValueError("Seed-42 row order or unit-weight validation failed.")
    return ctx, original, arms, panels, hashes, pinned_tok


def specification(ctx, identity, rows, arm, gpu, initial, smoke):
    updates = [1, 2] if smoke else list(STEPS)
    mode = "smoke" if smoke else "measured"
    spec = dict(identity, arm=arm, mode=mode, updates=updates, gpu=gpu, initial_adapter_sha256=initial,
                train_order_sha256=ctx["digest"](rows[KEYS].values.tolist()),
                format_sha256=ctx["digest"](rows[KEYS + ["format"]].values.tolist()),
                weight_sha256=ctx["digest"](rows[KEYS + ["loss_weight"]].values.tolist()), train_rows=len(rows))
    return dict(spec, training_id=ctx["digest"](spec))


def smoke_worker(gpu, arm, output, identity, rows):
    ctx = context_for(gpu, identity["revision"])
    rows = rows.iloc[:32]
    spec = specification(ctx, identity, rows, arm, gpu, None, True)
    path = output / arm
    save_json(path / "config.json", spec)
    if not (path / "step-0001/checkpoint.json").is_file():
        train(ctx, path, spec, rows, stop_at=1, parity=True)
    gc.collect()
    ctx["torch"].cuda.empty_cache()
    measured = train(ctx, path, spec, rows)
    first, second = measured[1], measured[2]
    if (second["resume_start"] != 1 or second["rows"] != 32
            or first["initial_adapter_sha256"] != second["initial_adapter_sha256"]
            or first["adapter_sha256"] == second["adapter_sha256"]):
        raise ValueError(f"{arm} did not resume the disposable first update correctly.")
    report = dict(arm=arm, initial_adapter_sha256=first["initial_adapter_sha256"], resumed_from=1,
                  unit_loss=read_json(path / "unit-loss.json"), checkpoints=measured)
    save_json(path / "smoke.json", report)
    return report


def generation(ctx, model, tok, info, rows, target, split, variant="quoted"):
    prompt = builder(ctx, "B", variant)
    stamp = ctx["digest"](prompt([PROBE], "B", None))
    return evaluate(ctx, "B", model, tok, info, rows, target, f"{split}-{variant}", variant,
                    paired_template=split == "robustness", prompt_builder=prompt, prompt_hash=stamp,
                    experiment=RECIPE)


def verify_likelihood(ctx, model, tok, token_info, selected, panels, output, requested):
    path = output / "likelihood-validation.json"
    identity = ctx["digest"]([selected, token_info, requested])
    if path.is_file():
        prior = read_json(path)
        if prior["validation_id"] != identity:
            raise ValueError("Likelihood validation fingerprint changed.")
        return prior["chunk_size"]
    rendered = [render(ctx, tok, "B", prompt, "quoted") for prompt in panels["dev"].groupby(
        "language", sort=True).head(1).prompt]
    cases = [("quoted", *sample) for sample in (min(rendered, key=lambda x: len(x[0])),
                                                   max(rendered, key=lambda x: len(x[0])))]
    cases.extend((variant, *render(ctx, tok, "B", panels["robustness"].prompt.iloc[0], variant, True))
                 for variant in ("system", "unseen"))
    checks = []
    for chunk in dict.fromkeys((requested, 1)):
        audits = [dict(probe(ctx, model, tok, prefix, token_info["labels"], chunk), variant=variant,
                       prompt_tokens=len(prefix), clipped=bool(clipped), boundary=inspect_boundary(
                           tok, prefix, token_info["labels"], token_info["token_ids"]))
                  for variant, prefix, clipped in cases]
        checks.append(dict(chunk_size=chunk, probes=audits))
        if all(audit["passed"] for audit in audits):
            save_json(path, dict(validation_id=identity, chunk_size=chunk, checks=checks, tokenizer=token_info))
            print(f"{selected['name']} likelihood validated at chunk size {chunk}.", flush=True)
            return chunk
    save_json(path.with_name("likelihood-validation-failed.json"), dict(checks=checks, tokenizer=token_info))
    raise ValueError(f"Full-logit validation failed for {selected['name']}.")


def measured_worker(gpu, arm, output, identity, rows, panels, initial, pinned_tok):
    ctx = context_for(gpu, identity["revision"])
    torch = ctx["torch"]
    spec = specification(ctx, identity, rows, arm, gpu, initial, False)
    path = output / arm
    save_json(path / "config.json", spec)
    as_csv(path / "train-assignments.csv", rows[KEYS + ["format", "loss_weight"]])
    checkpoints = train(ctx, path, spec, rows)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model, tok, info = load_checkpoint(ctx, identity["model"], path, 458)
    selected = dict(name=arm, task="B", step=458, adapter_sha256=info["adapter_sha256"],
                    training_id=spec["training_id"],
                    adapter_config_sha256=file_sha(path / "step-0458/adapter_config.json"))
    tokens = tokenizer_spec(ctx, tok, "B")
    tokens["token_ids"] = [list(ids) for ids in tokens["token_ids"]]
    if tokens != pinned_tok:
        raise ValueError(f"{arm} tokenizer, candidate tokens or native template differs from Experiment 4.")
    chunk = verify_likelihood(ctx, model, tok, tokens, selected, panels, path, identity["chunk_size"])
    items = panel_keys(arm)
    generated = {}
    for split, variant in items:
        stats, frame = generation(ctx, model, tok, info, panels[split], path, split, variant)
        generated[split, variant] = frame
        if split == "holdout":
            as_csv(path / "holdout-step-0458.csv", frame)
            save_json(path / "holdout-step-0458.json", stats)
    # The three priority likelihood panels finish before remaining prompt variants.
    for split, variant in sorted(items, key=lambda item: item not in (("dev", "quoted"), ("holdout", "quoted"), ("robustness", "system"))):
        frame = score_panel(ctx, model, tok, spec, selected, panels[split], path, split, variant, tokens, chunk)
        reference = generated[split, variant][KEYS + ["pred", "clipped", "seconds", "at_limit_without_eos", "ended_with_eos"]]
        pair = frame.merge(reference.rename(columns={"pred": "generation", "clipped": "generation_clipped",
                                                     "seconds": "generation_seconds"}),
                           on=KEYS, how="left", validate="one_to_one")
        if pair.generation.isna().any() or not pair.clipped.eq(pair.generation_clipped).all():
            raise ValueError(f"{arm} generation and likelihood saw different rows or clipping.")
        as_csv(panel_file(output, arm, split, variant), pair)
        f1 = ctx["score_by_language"](pair, "B", pair.total).weighted_f1.mean()
        print(f"{arm} {split} {variant} summed likelihood F1 {f1:.6f}.", flush=True)
    evaluation = dict(gpu=gpu, gpu_model=torch.cuda.get_device_name(ctx["device"]),
                      main_invocation_seconds=time.perf_counter() - started,
                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, chunk_size=chunk)
    del model, tok
    for step in STEPS[:-1]:
        gc.collect()
        torch.cuda.empty_cache()
        model, tok, info = load_checkpoint(ctx, identity["model"], path, step)
        stats, _ = generation(ctx, model, tok, info, panels["holdout"], path, f"holdout-step-{step:04d}")
        save_json(path / f"holdout-step-{step:04d}.json", stats)
        del model, tok
    save_json(path / "result.json", dict(arm=arm, checkpoints=checkpoints, evaluation=evaluation))


def dispatch(fn, gpus, output, identity, arms, **settings):
    devices = gpus if len(gpus) == len(ARMS) else gpus * len(ARMS)
    with ProcessPoolExecutor(max_workers=len(gpus), mp_context=get_context("spawn")) as executor:
        jobs = [executor.submit(fn, gpu, arm, output, identity, arms[arm], **settings)
                for gpu, arm in zip(devices, ARMS, strict=True)]
        return [job.result() for job in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment-2", "experiment-3", "experiment-4", "pilot-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1],
                        help="One CUDA index for sequential arms or two for parallel arms")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--mode", choices=("audit", "smoke", "all"), default="all")
    args = parser.parse_args()
    if len(args.gpus) not in (1, 2) or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("Pass one or two distinct nonnegative GPU indices.")
    if args.chunk_size < 1:
        parser.error("Pass a positive candidate chunk size.")
    os.chdir(PROJECT)
    exp2, exp3, exp4, pilot, output = (path.expanduser().resolve() for path in (
        args.experiment_2, args.experiment_3, args.experiment_4, args.pilot_root, args.output_dir))
    if any(output.is_relative_to(old) or old.is_relative_to(output) for old in (exp2, exp3, exp4, pilot)):
        parser.error("Experiment 5 requires a separate output directory.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Experiment 5 already has an active runner.")
        api = helper()
        api["self_test"]()
        scorer()["self_test"]()
        ctx, original, arms, panels, baseline, pinned_tok = prepare(exp2, exp3, exp4, pilot)
        tracked = ("run_experiment2.py", "experiment2_report.py", "experiment3_train.py", "experiment3_reference.py",
                   "run_experiment4.py", "experiment4_reference.py", "experiment4_report.py", "iter-4/afriguard_label_scores.py",
                   "run_experiment5.py", "experiment5_train.py", "experiment5_report.py", "iter-5/afriguard_exp5.py")
        identity = dict(original, recipe=RECIPE, exp2_run=exp2.name, exp3_run=exp3.name, exp4_run=exp4.name,
                        experiment4_config_sha256=file_sha(exp4 / "config.json"), reference_panel_sha256=baseline,
                        source_sha256={name: file_sha(PROJECT / name) for name in tracked},
                        gpus=args.gpus, chunk_size=args.chunk_size, weight_strength=.25, weight_cap=3)
        run = output / ctx["digest"](identity)[:16]
        save_json(run / "config.json", identity)
        def git(*options):
            return subprocess.check_output(["git", *options], text=True).strip()
        save_json(run / "checkout.json", dict(commit=git("rev-parse", "HEAD"), changed_paths=git(
            "status", "--porcelain").splitlines()))
        print(f"Experiment 5 run directory {run}", flush=True)
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            api["audit"](exp4 / "report")
        save_text(run / "parent-diagnostic.txt", capture.getvalue().lstrip())
        print(capture.getvalue(), flush=True)
        for arm, rows in arms.items():
            cells, languages = api["weight_report"](rows)
            as_csv(run / "weight-summary" / arm / "by-category-and-intent.csv", cells)
            as_csv(run / "weight-summary" / arm / "by-language.csv", languages)
            as_csv(run / "weight-summary" / arm / "formats.csv",
                   rows.groupby(["format", "language"]).size().rename("rows").reset_index())
        if args.mode == "audit":
            return
        check_gpu_environment(args.gpus)
        if package_versions() != original["versions"]:
            raise ValueError("Use the original Experiment 2 environment package versions.")
        placement = args.gpus if len(args.gpus) == len(ARMS) else args.gpus * len(ARMS)
        print("Experiment 5 GPU assignment " + ", ".join(
            f"{arm} → cuda:{gpu}" for arm, gpu in zip(ARMS, placement, strict=True)), flush=True)
        smoke = dispatch(smoke_worker, args.gpus, run / "smoke", identity, arms)
        initial = {record["initial_adapter_sha256"] for record in smoke}
        if len(initial) != 1:
            raise ValueError("The two GPUs initialized different fresh adapter tensors.")
        save_json(run / "smoke.json", dict(arms=smoke, initial_adapter_sha256=next(iter(initial))))
        print("Both GPU smoke arms passed the unit-loss, fresh adapter and optimizer resume checks.", flush=True)
        if args.mode == "smoke":
            return
        dispatch(measured_worker, args.gpus, run / "measured", identity, arms,
                 panels=panels, initial=next(iter(initial)), pinned_tok=pinned_tok)
        from experiment5_report import report_results

        report_results(ctx, run, exp4, panels, arms)


if __name__ == "__main__":
    main()
