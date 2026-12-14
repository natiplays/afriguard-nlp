"""Validate Experiment 2 and run two matched Task B continuations."""

import argparse
import contextlib
import fcntl
import gc
import io
import multiprocessing
import os
import runpy
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from experiment2_report import as_csv, markdown_table, save_json, save_text
from experiment3_reference import (
    FINAL_FORMATS,
    FLAGS,
    FORMATS,
    keyed,
    messages,
    read_series,
    reference_inputs,
    system_failures,
)
from experiment3_train import (
    MILESTONES,
    START,
    encode_rows,
    initialize_training,
    read_bundle,
    train_continuation,
)
from run_experiment2 import (
    KEYS,
    PROJECT,
    check_gpu_environment,
    context_for,
    evaluate,
    file_sha,
    load_checkpoint,
    package_versions,
    read_json,
)

RECIPE = "afriguard-exp3-continuation-v1"
ORDER_SEED = 43
FORMAT_SEED = 314
PANEL_SEED = 144
ARMS = ("B-control", "B-mixed")
CHECK_FORMATS = ("quoted", "plain", "system")
INPUT_PROBE = "EXPERIMENT THREE PROMPT CHECK"


def diagnostic(root, output, ctx, paths, panel):
    script = runpy.run_path(str(PROJECT / "iter-3" / "afriguard_exp2_check.py"))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        script["analyze"](root)
    content = printed.getvalue() + "\n" + system_failures(ctx, paths, panel) + "\n"
    save_text(output / "experiment-2-diagnostic.md", content)
    print(f"Experiment 2 CPU diagnostic saved to {output / 'experiment-2-diagnostic.md'}", flush=True)


def plan_rows(ctx, pool, holdout, panel):
    ordered = pool.sample(frac=1, random_state=ORDER_SEED).reset_index(drop=True)
    rng = ctx["np"].random.default_rng(FORMAT_SEED)
    allocation = ["quoted", "system", "quoted", "plain"]
    assigned = [""] * len(ordered)
    counter = 0
    for _, group in ordered.groupby(["language", "B"], sort=True):
        for index in rng.permutation(group.index.to_numpy()):
            assigned[index] = allocation[counter % len(allocation)]
            counter += 1
    if counter != 7315 or len(holdout) != 1291:
        raise ValueError("Experiment 3 requires the original 7,315-row pool and 1,291-row holdout.")
    remain = holdout.merge(panel[KEYS], on=KEYS, how="left", indicator=True, validate="one_to_one")
    fresh = (remain[remain._merge.eq("left_only")].drop(columns="_merge")
             .groupby("language", sort=False).sample(n=30, random_state=PANEL_SEED)
             .sort_values(KEYS).reset_index(drop=True))
    return ordered.assign(format=assigned), fresh


def evaluate_format(ctx, model, tok, info, rows, folder, name, variant="quoted",
                    flag="disabled", cap=64, paired=True):
    builder = messages(ctx, variant)
    messages_hash = ctx["digest"](builder([INPUT_PROBE], "B", None))
    return evaluate(ctx, "B", model, tok, info, rows, folder, name, variant, flag, cap,
                    paired_template=paired, prompt_builder=builder, prompt_hash=messages_hash,
                    experiment=RECIPE)


def verify_rendering(ctx, tok):
    """Inspect native role boundaries and the existing generation-input construction."""
    conditions = [{"enable_thinking": False}, {}]
    original = ctx["prompt_messages"]
    compare = {}
    try:
        for variant in FORMATS + ("unseen",):
            builder = messages(ctx, variant)
            ctx["prompt_messages"] = builder
            body = builder([INPUT_PROBE], "B", None)
            ids, clipped = ctx["render_variants"](tok, INPUT_PROBE, "B", None, conditions)
            renders = [tok.apply_chat_template(body, tokenize=False, add_generation_prompt=True, **flags)
                       for flags in conditions]
            if clipped or any(render.count(INPUT_PROBE) != 1 for render in renders):
                raise ValueError(f"Native template did not preserve the format probe for {variant}.")
            if any(tokens != tok.encode(render, add_special_tokens=False)
                   for tokens, render in zip(ids, renders, strict=True)):
                raise ValueError("Rendered token IDs differ from native template encoding.")
            compare[variant] = dict(roles=[part["role"] for part in body], token_lengths=list(map(len, ids)),
                                    identical_inputs=ids[0] == ids[1], prefix_hashes=list(map(ctx["digest"], ids)))
            ctx["prompt_messages"] = original
    finally:
        ctx["prompt_messages"] = original
    return compare


def check_parent_reloads(ctx, model, tok, info, panel, old, output):
    sample = panel.groupby("language", sort=False).head(1)
    _, got = evaluate_format(ctx, model, tok, info, sample, output, "parent-reload")
    matched = got.merge(old[KEYS + ["pred"]], on=KEYS, suffixes=("", "_original"), validate="one_to_one")
    if len(matched) != len(sample) or not matched.pred.eq(matched.pred_original).all():
        raise RuntimeError("Resumed parent predictions differ from the saved Experiment 2 format panel.")
    return len(matched)


def verify_generation_slice(ctx, model, tok):
    torch = ctx["torch"]
    observations = []

    def inspect(**options):
        tokens, mask = options["input_ids"], options["attention_mask"]
        if tokens.shape != mask.shape or not torch.equal(mask, torch.ones_like(tokens)):
            raise ValueError("The native generation probe received an unexpected attention mask.")
        sequence = model.generate(**options)
        if not torch.equal(sequence[:, :tokens.shape[-1]], tokens):
            raise ValueError("The generated sequence does not preserve the input prefix.")
        observations.append(sequence[0, tokens.shape[-1]:].tolist())
        return sequence

    probe = SimpleNamespace(generate=inspect, generation_config=model.generation_config)
    original = ctx["prompt_messages"]
    try:
        ctx["prompt_messages"] = messages(ctx, "system-cue")
        ids, _ = ctx["request_ids"](tok, INPUT_PROBE, "B")
        answer = ctx["generate_reply"](probe, tok, ids, "B", max_new_tokens=64)
    finally:
        ctx["prompt_messages"] = original
    suffix = observations[0]
    if (len(suffix) != answer["generated_tokens"]
            or tok.decode(suffix, skip_special_tokens=True).strip() != answer["raw"]):
        raise ValueError("Generation suffix extraction did not reproduce for the native probe.")
    return dict(input_tokens=len(ids), generated_tokens=len(suffix), ended_with_eos=answer["ended_with_eos"])


def reference_gpu(gpu, output, original, parent, paths, panel):
    ctx = context_for(gpu, original["revision"])
    pd = ctx["pd"]
    output.mkdir(parents=True, exist_ok=True)
    model, tok, info = load_checkpoint(ctx, original["model"], paths["B"], START)
    rendering = verify_rendering(ctx, tok)
    generation = verify_generation_slice(ctx, model, tok)
    old = read_series(ctx, paths["B"] / "template-quoted-disabled.csv", panel)
    reload_rows = check_parent_reloads(ctx, model, tok, info, panel, old, output)
    measurements, recovered = [], []
    for variant in FORMATS:
        for flag in FLAGS:
            stem = f"template-{variant}-{flag}"
            if variant in CHECK_FORMATS:
                predictions = read_series(ctx, paths["B"] / f"{stem}.csv", panel)
                f1 = ctx["score_by_language"](predictions, "B", predictions.pred).weighted_f1.mean()
                stats = dict(weighted_f1=float(f1), invalid=int(predictions.pred.eq(ctx["INVALID"]).sum()),
                             clipped=int(predictions.clipped.sum()), rows=len(predictions),
                             at_limit_without_eos=int(predictions.at_limit_without_eos.sum()))
            else:
                stats, predictions = evaluate_format(ctx, model, tok, info, panel, output, stem, variant, flag)
            measurements.append(dict(stats, variant=variant, flag=flag, source=(
                "Experiment 2" if variant in CHECK_FORMATS else "Experiment 3 probe")))
            capped = predictions.loc[predictions.pred.eq(ctx["INVALID"])
                                     & predictions.at_limit_without_eos.astype(bool), KEYS]
            if not capped.empty:
                subset = panel.merge(capped, on=KEYS, validate="one_to_one")
                retry = None
                previous = paths["B"] / f"{stem}-128.csv"
                if previous.is_file():
                    prior = pd.read_csv(previous, dtype={"language": str, "id": str}, keep_default_na=False)
                    if keyed(subset) <= keyed(prior):
                        retry = prior.merge(subset[KEYS], on=KEYS, validate="one_to_one")
                if retry is None:
                    _, retry = evaluate_format(ctx, model, tok, info, subset, output, f"{stem}-128",
                                               variant, flag, 128)
                recovered.append([variant, flag, len(capped), int(retry.pred.ne(ctx["INVALID"]).sum()),
                                  int(retry.pred.eq(retry.B).sum())])
    as_csv(output / "factorial.csv", pd.DataFrame(measurements))
    save_json(output / "rendered-probe.json", dict(results=rendering, generation=generation,
              reload_rows=reload_rows, parent_sha256=parent["adapter_sha256"],
              extraction="Native token IDs, all-ones unpadded attention mask, decode only generated suffix."))
    conditions = {(item["variant"], item["flag"]): item for item in measurements}
    contrasts = []
    for flag in FLAGS:
        for label, new, old in (("Add cue in user role", "plain", "user-bare"),
                                ("Add cue in system role", "system-cue", "system"),
                                ("Move instruction to system with cue", "system-cue", "plain"),
                                ("Move instruction to system without cue", "system", "user-bare")):
            a, b = conditions[(new, flag)], conditions[(old, flag)]
            contrasts.append([label, flag, f"{a['weighted_f1']-b['weighted_f1']:+.4f}",
                              a["invalid"]-b["invalid"]])
    parts = [
        "# Experiment 2 Task B format investigation",
        "This factorial comparison holds the instruction and label order fixed across the four plain and "
        "system conditions. The original quoted reference uses its original wording.",
        markdown_table(["Wording", "Thinking", "F1", "Invalid", "Capped without EOS", "Clipped", "Source"],
                       [[s["variant"], s["flag"], f"{s['weighted_f1']:.4f}", s["invalid"],
                         s["at_limit_without_eos"], s["clipped"], s["source"]] for s in measurements]),
        markdown_table(["Controlled change", "Thinking", "Δ F1", "Δ invalid"], contrasts),
        f"The pinned adapter reproduced the stored quoted labels on {reload_rows} rows. "
        "The unchanged native template preserved the input probe, and its rendered token IDs matched "
        "the standard tokenization path. A live generation probe confirmed the all-ones mask on a single "
        "unpadded input, retention of the input prefix, and extraction of the generated suffix. "
        "See rendered-probe.json for aggregate checks.",
        "Only invalid replies that reached the 64-token cap without EOS were retried.",
        markdown_table(["Wording", "Thinking", "Retried", "Valid at 128", "Correct at 128"], recovered),
    ]
    save_text(output / "format-investigation.md", "\n\n".join(parts) + "\n")
    del model, tok
    gc.collect()
    ctx["torch"].cuda.empty_cache()


def robustness(ctx, model, tok, info, panel, folder, prefix, variants):
    checks = []
    for variant in variants:
        for flag in FLAGS:
            name = f"{prefix}-{variant}-{flag}"
            summary, rows = evaluate_format(ctx, model, tok, info, panel, folder, name, variant, flag)
            checks.append(dict(summary, ended_with_eos=int(rows.ended_with_eos.sum())))
    return checks


def worker(arm, gpu, folder, identity, rows, holdout, dev, panel, fresh, paths, parent, smoke):
    ctx = context_for(gpu, identity["revision"])
    torch = ctx["torch"]
    if arm == ARMS[0]:
        rows = rows.assign(format="quoted")
    if smoke:
        rows = rows.iloc[:16]
    milestones = (459,) if smoke else MILESTONES
    spec = dict(identity, arm=arm, mode="smoke" if smoke else "measured", gpu=torch.cuda.get_device_name(),
                gpu_index=gpu, prompt_assignment_sha256=ctx["digest"](rows[KEYS + ["format"]].values.tolist()),
                milestones=list(milestones))
    spec["training_id"] = ctx["digest"](spec)
    folder = folder / arm / spec["training_id"][:16]
    save_json(folder / "config.json", spec)
    as_csv(folder / "train-assignments.csv", rows[KEYS + ["format"]])
    parent_dir = paths["B"] / "step-0458"
    if smoke:
        base, tok, info = load_checkpoint(ctx, identity["model"], paths["B"], START)
        verify_rendering(ctx, tok)
        old = read_series(ctx, paths["B"] / "template-quoted-disabled.csv", panel)
        matched = check_parent_reloads(ctx, base, tok, info, panel, old, folder)
        del base, tok

    def on_step(step, info, model, tok):
        path = folder / f"evaluation-{step:04d}.json"
        if path.is_file():
            ready = read_json(path)
            if ready["checkpoint_sha256"] != info["adapter_sha256"]:
                raise ValueError(f"Checkpoint changed after evaluation at {path}")
            return
        if model is None:
            model, tok, _ = load_checkpoint(ctx, identity["model"], folder, step)
        summary, predictions = evaluate_format(ctx, model, tok, info, holdout, folder,
                                                f"holdout-{step:04d}", paired=False)
        checker = runpy.run_path(str(PROJECT / "iter-3" / "afriguard_exp2_check.py"))
        summary["equal_category_f1"] = float(checker["scores"](predictions, equal=True).mean())
        checks = robustness(ctx, model, tok, info, panel, folder, f"step-{step:04d}", CHECK_FORMATS)
        system = [row for row in checks if row["variant"] == "system"]
        if step == 573 and any(row["invalid"] > 2 for row in system):
            sampled = rows.groupby("format", sort=False).head(4)
            encoded = encode_rows(ctx, tok, sampled, spec)
            inspection = {"rendering": verify_rendering(ctx, tok), "examples": len(encoded),
                          "clipped": sum(clipped for _, _, _, clipped in encoded),
                          "all_answer_eos": all(target[-1] == tok.eos_token_id for _, target, _, _ in encoded)}
            if not inspection["all_answer_eos"]:
                raise RuntimeError("The 573-update check found a training target rendering defect.")
            save_json(folder / "step-0573-training-inspection.json", inspection)
            print(f"{arm} update 573 has system-role failures. Training render and EOS checks passed.", flush=True)
        save_json(path, dict(checkpoint_sha256=info["adapter_sha256"], holdout=summary, robustness=checks))

    trained = train_continuation(ctx, folder, spec, rows, milestones, parent_dir, parent,
                                 on_step=None if smoke else on_step)
    if smoke:
        info = trained[459]
        if info["adapter_sha256"] == parent["adapter_sha256"] or info["gradient_norm"] <= 0:
            raise RuntimeError(f"{arm} smoke did not update the adapter.")
        state = read_bundle(ctx, folder / "step-0459", info)
        # Exercise the same adapter, AdamW and RNG restore path used by interrupted runs.
        model, tok, _, optimizer = initialize_training(ctx, spec, state)
        model.eval()
        sample = panel.groupby("language", sort=False).head(1)
        stats, _ = evaluate_format(ctx, model, tok, info, sample, folder, "restored-child")
        if len(optimizer.state) != len(state["optimizer"]["state"]) or stats["invalid"] == len(sample):
            raise RuntimeError(f"{arm} couldn't restore a usable smoke checkpoint.")
        result = dict(arm=arm, parent_matches=matched, adapter_sha256=info["adapter_sha256"],
                      updates=info["updates"], gradient_norm=info["gradient_norm"])
        save_json(folder / "smoke-result.json", result)
        return result

    curve = [read_json(folder / f"evaluation-{step:04d}.json") for step in milestones]
    chosen = max(curve, key=lambda entry: (entry["holdout"]["weighted_f1"], -entry["holdout"]["step"]))
    step = chosen["holdout"]["step"]
    gc.collect()
    torch.cuda.empty_cache()
    model, tok, info = load_checkpoint(ctx, identity["model"], folder, step)
    final_checks = robustness(ctx, model, tok, info, fresh, folder, "final-300", FINAL_FORMATS)
    dev_summary, _ = evaluate_format(ctx, model, tok, info, dev, folder, "dev-selected", paired=False)
    result = dict(arm=arm, directory=str(folder), selected_update=step, checkpoints=list(trained.values()),
                  curve=curve, robustness=final_checks, dev=dev_summary, gpu=gpu)
    save_json(folder / "result.json", result)
    return result


def parallel_workers(gpus, **kwargs):
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(worker, arm, gpu, **kwargs) for arm, gpu in zip(ARMS, gpus, strict=True)]
        return [job.result() for job in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs=2, type=int, default=[0, 1])
    parser.add_argument("--mode", choices=("cpu", "reference", "smoke", "all"), default="all")
    args = parser.parse_args()
    if len(set(args.gpus)) != 2 or min(args.gpus) < 0:
        parser.error("Expected two distinct nonnegative GPU indices.")
    os.chdir(PROJECT)
    root, pilot, output = [p.expanduser().resolve() for p in
                           (args.reference, args.pilot_root, args.output_dir)]
    if any(output.is_relative_to(old) or old.is_relative_to(output) for old in (root, pilot)):
        parser.error("Experiment 3 requires its own directory, outside prior outputs.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An Experiment 3 process already owns this output directory.")
        prepared = reference_inputs(root, pilot)
        ctx, original, paths, pool, holdout, dev, panel, reference, parent_hold, parent = prepared
        rows, fresh = plan_rows(ctx, pool, holdout, panel)
        source = ["run_experiment3.py", "experiment3_train.py", "experiment3_reference.py", "run_experiment2.py"]
        identity = dict(original, recipe=RECIPE, parent_run=root.name, starting_update=START,
                        parent_adapter_sha256=parent["adapter_sha256"],
                        parent_state_sha256=parent["state_sha256"], order_seed=ORDER_SEED,
                        format_seed=FORMAT_SEED, panel_seed=PANEL_SEED, versions=package_versions(),
                        source_sha256={name: file_sha(PROJECT / name) for name in source},
                        continuation_order_sha256=ctx["digest"](rows[KEYS].values.tolist()),
                        mixed_assignment_sha256=ctx["digest"](rows[KEYS + ["format"]].values.tolist()),
                        robustness_ids_sha256=ctx["digest"](fresh[KEYS].values.tolist()))
        folder = output / ctx["digest"](identity)[:16]
        save_json(folder / "config.json", identity)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain"], text=True).splitlines()
        save_json(folder / "checkout.json", dict(revision=revision, changed_paths=changes))
        if rows.format.value_counts().to_dict() != {"quoted": 3658, "system": 1829, "plain": 1828}:
            raise ValueError("The format allocation did not meet the declared mixture.")
        as_csv(folder / "train-assignments.csv", rows[KEYS + ["format"]])
        as_csv(folder / "robustness-ids.csv", fresh[KEYS])
        print(f"Experiment 3 run directory {folder}", flush=True)
        diagnostic(root, folder, ctx, paths, panel)
        if args.mode == "cpu":
            return
        check_gpu_environment(args.gpus)
        if identity["versions"] != original["versions"]:
            raise ValueError("Restore the Experiment 2 package versions before the paired continuations.")
        formats = folder / "reference-format"
        if args.mode == "reference" or not (formats / "format-investigation.md").is_file():
            # Exit the CUDA process before the two training workers claim the GPUs.
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
                executor.submit(reference_gpu, args.gpus[0], formats, original, parent, paths, panel).result()
        if args.mode == "reference":
            return
        work = dict(identity=identity, rows=rows, holdout=holdout, dev=dev, panel=panel, fresh=fresh,
                    paths=paths, parent=parent)
        smoke_path = folder / "smoke" / "passed.json"
        if args.mode == "smoke" or not smoke_path.is_file():
            smokes = parallel_workers(args.gpus, folder=smoke_path.parent, smoke=True, **work)
            if len({r["adapter_sha256"] for r in smokes}) != 2:
                raise RuntimeError("Smoke adapter hashes did not separate the two formats.")
            save_json(smoke_path, smokes)
            print("Both continuation smoke updates and optimizer reloads passed.", flush=True)
        if args.mode == "smoke":
            return
        results = parallel_workers(args.gpus, folder=folder / "measured", smoke=False, **work)
        from experiment3_report import report_results

        report_results(ctx, folder, identity, results, dev, reference, parent_hold, revision)


if __name__ == "__main__":
    main()
