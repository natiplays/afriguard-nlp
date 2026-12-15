"""Compare candidate likelihood and greedy generation on frozen AfriGuard adapters."""

import argparse
import fcntl
import gc
import json
import os
import runpy
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from experiment2_report import as_csv, save_json
from experiment3_reference import FINAL_FORMATS, messages
from experiment4_reference import METHODS, MODELS, prepare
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

RECIPE = "afriguard-exp4-likelihood-v1"
TOLERANCE = 0.10
LANES = (("B-parent", "A-458", "B-early-125"), ("B-mixed", "B-control", "B-early-250"))
PROBE = "AfriGuard evaluation boundary probe."


@lru_cache(maxsize=1)
def helper():
    return runpy.run_path(str(PROJECT / "iter-4" / "afriguard_label_scores.py"))


def builder(ctx, task, variant):
    return ctx["prompt_messages"] if task == "A" else messages(ctx, variant)


def render(ctx, tok, task, prompt, variant, paired=False):
    previous = ctx["prompt_messages"]
    try:
        ctx["prompt_messages"] = builder(ctx, task, variant)
        flags = [{"enable_thinking": False}, {}] if paired else [{"enable_thinking": False}]
        prefixes, clipped = ctx["render_variants"](tok, prompt, task, None, flags)
        return prefixes[0], clipped
    finally:
        ctx["prompt_messages"] = previous


def tokenizer_spec(ctx, tok, task):
    labels = ["safe", "unsafe"] if task == "A" else list(ctx["CATEGORIES"])
    tokens = helper()["_tokens"](tok, labels)
    return dict(chat_template_sha256=ctx["digest"](tok.chat_template),
                tokenizer_sha256=ctx["digest"](tok.backend_tokenizer.to_str()),
                assistant_eos_id=tok.eos_token_id, labels=labels, token_ids=tokens)


def inspect_boundary(tok, prefix, labels, candidates):
    decode = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    prefix_text = tok.decode(prefix, **decode)
    boundary = []
    for label, ids in zip(labels, candidates, strict=True):
        separate = prefix + list(ids)
        joined = tok.encode(prefix_text + label, add_special_tokens=False)
        boundary.append(dict(label=label, token_count=len(ids), first_token=ids[0],
                             separate_decodes_to_expected=tok.decode(separate, **decode) == prefix_text + label,
                             same_as_joint_tokenization=joined == separate))
    return boundary


def probe(ctx, model, tok, prefix, labels, chunk):
    api = helper()
    options = dict(device=ctx["device"], chunk_size=chunk)
    audit = api["check_one"](model, tok, prefix, labels, **options)
    saved = api["score_labels"](model, tok, prefix, labels, **options)
    reversed_rows = api["score_labels"](model, tok, prefix, labels[::-1], **options)
    reorder = {row.label: row for row in reversed_rows}
    aligned = [reorder[label] for label in labels]
    delta = max(abs(x - y)
                for a, b in zip(saved, aligned, strict=True)
                for x, y in zip(a.token_logp + (a.eos_logp,), b.token_logp + (b.eos_logp,), strict=True))
    reverse_rank = {m: [api["ranking"](rows, m)[0].label for rows in (saved, aligned)] for m in METHODS}
    passed = (max(audit["max_token_logp_difference"], delta) <= TOLERANCE
              and all(a == b for a, b in audit["top_labels"].values())
              and all(a == b for a, b in reverse_rank.values()))
    return dict(audit, reverse_max_difference=delta, reverse_top_labels=reverse_rank, passed=passed)


def save_generation(ctx, model, tok, info, task, panel, target, variant):
    prompt = builder(ctx, task, variant)
    prompt_hash = ctx["digest"](prompt([PROBE], task, None))
    _, predictions = evaluate(ctx, task, model, tok, info, panel, target, f"generation-{variant}", variant,
                              paired_template=True, prompt_builder=prompt, prompt_hash=prompt_hash,
                              experiment=RECIPE)
    return predictions


def validate(ctx, model, tok, task, saved, panel, token_info, requested_chunk):
    data = saved.get("dev", saved["holdout"])
    sample = data.groupby("language", sort=True).head(1)
    reference = panel["dev"] if "dev" in saved else panel["holdout"]
    observed = sample[KEYS + ["pred"]].merge(reference[KEYS + ["prompt"]], on=KEYS, validate="one_to_one")
    if len(observed) != 10:
        raise ValueError("The reload check requires one original prediction per language.")
    reload_prefixes = []
    for row in observed.itertuples(index=False):
        prefix, clipped = render(ctx, tok, task, row.prompt, "quoted")
        answer = ctx["generate_reply"](model, tok, prefix, task, max_new_tokens=64)
        if answer["pred"] != row.pred:
            raise ValueError(f"The ten-row greedy generation reload did not reproduce ({row.language}).")
        reload_prefixes.append((prefix, clipped))
    cases = [("quoted", prefix, clipped) for prefix, clipped in
             (min(reload_prefixes, key=lambda row: len(row[0])),
              max(reload_prefixes, key=lambda row: len(row[0])))]
    if task == "B":
        sample_prompt = panel["robustness"].prompt.iloc[0]
        cases.extend((variant, *render(ctx, tok, task, sample_prompt, variant, True))
                     for variant in ("system", "unseen"))
    labels = token_info["labels"]
    details = []
    for chunk in dict.fromkeys((requested_chunk, 1)):
        checks = []
        for variant, prefix, clipped in cases:
            row = probe(ctx, model, tok, prefix, labels, chunk)
            checks.append(dict(row, variant=variant, prompt_tokens=len(prefix), clipped=bool(clipped),
                               boundary=inspect_boundary(tok, prefix, labels, token_info["token_ids"])))
        details.append(dict(chunk_size=chunk, probes=checks))
        if all(check["passed"] for check in checks):
            return dict(reload_exact_labels=len(observed), chunk_size=chunk, tolerance=TOLERANCE,
                        candidate_checks=details, tokenizer=token_info)
    raise ValueError("Candidate scores failed the unbatched full-logit check even at chunk size 1. "
                     + json.dumps(details, ensure_ascii=False))


def score_panel(ctx, model, tok, spec, selected, rows, folder, split, variant, token_info, chunk):
    pd = ctx["pd"]
    task = selected["task"]
    paired = split == "robustness"
    cache_spec = dict(spec, checkpoint=selected, tokenizer=token_info, task=task,
                      split=split, rows_sha256=ctx["digest"](rows[KEYS].values.tolist()),
                      variant=variant, paired_render=paired, thinking=False, chunk_size=chunk,
                      messages_sha256=ctx["digest"](builder(ctx, task, variant)([PROBE], task, None)))
    target = folder / "cache" / ctx["digest"](cache_spec)
    save_json(target / "config.json", cache_spec)
    scorer = helper()
    labels = token_info["labels"]
    with sqlite3.connect(target / "likelihood.sqlite") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS scores (
            language TEXT, id TEXT, prefix_hash TEXT, clipped INTEGER, seconds REAL, candidates TEXT,
            PRIMARY KEY (language, id))""")
        present = {(lang, row_id): prefix_hash for lang, row_id, prefix_hash in
                   db.execute("SELECT language,id,prefix_hash FROM scores")}
        for row in ctx["tqdm"](rows.itertuples(index=False), total=len(rows),
                               desc=f"{selected['name']} {split} {variant}", leave=False):
            start = time.perf_counter()
            prefix, clipped = render(ctx, tok, task, row.prompt, variant, paired)
            key = (row.language, row.id)
            prefix_hash = ctx["digest"](prefix)
            if key in present:
                if present[key] != prefix_hash:
                    raise ValueError("A cached prefix differs from the exact rendered token IDs.")
                continue
            scores = scorer["score_labels"](model, tok, prefix, labels, device=ctx["device"], chunk_size=chunk)
            payload = json.dumps([dict(label=s.label, tokens=s.n_tokens, token_logp=s.token_logp,
                                       eos_logp=s.eos_logp, **{m: getattr(s, m) for m in METHODS})
                                  for s in scores], ensure_ascii=False)
            with db:
                db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?)",
                           (*key, prefix_hash, int(clipped), time.perf_counter() - start, payload))
        rows_scored = pd.read_sql_query("SELECT * FROM scores", db)
    result = rows[KEYS + ["A", "B"]].merge(rows_scored, on=KEYS, validate="one_to_one", how="left")
    if len(rows_scored) != len(rows) or result.candidates.isna().any():
        raise ValueError("Candidate cache does not cover this evaluation panel.")
    scores_by_row = result.candidates.map(json.loads)
    for method in METHODS:
        result[method] = scores_by_row.map(lambda items: max(items, key=lambda item: item[method])["label"])
    return result.drop(columns="candidates")


def worker(gpu, names, output, identity, models, saved, panels, validation_only, chunk_size):
    ctx = context_for(gpu, identity["revision"])
    torch = ctx["torch"]
    for name in names:
        selected = models[name]
        task, step = selected["task"], selected["step"]
        directory = Path(selected["directory"])
        bundle = directory / f"step-{step:04d}"
        if file_sha(bundle / "adapter_config.json") != selected["adapter_config_sha256"]:
            raise ValueError(f"Adapter config changed for {name}.")
        target = output / name
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model, tok, info = load_checkpoint(ctx, identity["model"], directory, step)
        if info["adapter_sha256"] != selected["adapter_sha256"]:
            raise ValueError(f"Wrong loaded checkpoint for {name}.")
        tokens = tokenizer_spec(ctx, tok, task)
        tokens["token_ids"] = [list(ids) for ids in tokens["token_ids"]]
        validation_file = target / "validation.json"
        validation_id = ctx["digest"]([identity, selected, tokens, chunk_size, gpu])
        if validation_file.is_file():
            checked = read_json(validation_file)
            if checked["validation_id"] != validation_id:
                raise ValueError(f"Validation fingerprint differs for {name}. Use a new evaluation output root.")
        elif validation_only:
            checked = validate(ctx, model, tok, task, saved[name], panels, tokens, chunk_size)
            save_json(validation_file, dict(checked, validation_id=validation_id, model=selected))
        else:
            raise ValueError("Validated model scores are required before bulk inference.")
        print(f"{name} scorer checked against full logits, chunk size {checked['chunk_size']}.", flush=True)
        if validation_only:
            del model, tok
            continue
        jobs = [(split, "quoted", saved[name][split]) for split in ("holdout", "dev") if split in saved[name]]
        if task == "B" and "dev" in saved[name]:
            for variant in FINAL_FORMATS:
                generation = saved[name].get(variant)
                if generation is None:
                    generation = save_generation(ctx, model, tok, info, task, panels["robustness"], target, variant)
                jobs.append(("robustness", variant, generation))
        for split, variant, generation in jobs:
            frame = score_panel(ctx, model, tok, identity, selected, panels[split], target, split, variant,
                                tokens, checked["chunk_size"])
            frame = frame.merge(
                generation[KEYS + ["pred", "clipped", "at_limit_without_eos", "ended_with_eos", "seconds"]].rename(
                    columns={"pred": "generation", "clipped": "generation_clipped", "seconds": "generation_seconds"}),
                on=KEYS, how="left", validate="one_to_one")
            if frame.generation.isna().any() or not frame.clipped.eq(frame.generation_clipped).all():
                raise ValueError(f"Generation and candidate evaluation had different input clipping for {name}.")
            as_csv(target / f"{split}-{variant}-paired.csv", frame)
        save_json(target / "runtime.json", dict(gpu=gpu, gpu_model=torch.cuda.get_device_name(),
                  wall_seconds=time.perf_counter() - started,
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
        del model, tok


def run_parallel(gpus, models, **settings):
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        workers = [pool.submit(worker, gpu, [name for name in lane if name in models], models=models, **settings)
                   for gpu, lane in zip(gpus, LANES, strict=True)]
        for job in workers:
            job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("experiment-2", "experiment-3", "pilot-root", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--early", action="store_true", help="Add B-125/B-250 holdout only")
    parser.add_argument("--mode", choices=("validate", "all"), default="all")
    args = parser.parse_args()
    if len(set(args.gpus)) != 2 or min(args.gpus) < 0 or args.chunk_size < 1:
        parser.error("Pass distinct nonnegative GPUs and a positive candidate chunk size.")
    os.chdir(PROJECT)
    exp2, exp3, pilot, output = [path.expanduser().resolve() for path in
                                (args.experiment_2, args.experiment_3, args.pilot_root, args.output_dir)]
    if any(output.is_relative_to(old) or old.is_relative_to(output) for old in (exp2, exp3, pilot)):
        parser.error("Experiment 4 needs a separate output directory.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Experiment 4 already has an active runner.")
        helper()["self_test"]()
        ctx, original, models, saved, holdout, dev, fresh, archive = prepare(exp2, exp3, pilot, args.early)
        if package_versions() != original["versions"]:
            raise ValueError("Use the same dependency versions as the saved Experiment 2 run.")
        check_gpu_environment(args.gpus)
        source = ["run_experiment2.py", "run_experiment3.py", "experiment3_reference.py",
                  "run_experiment4.py", "experiment4_reference.py", "iter-4/afriguard_label_scores.py"]
        identity = dict(recipe=RECIPE, model=original["model"], revision=original["revision"],
                        versions=package_versions(), data_sha256=original["data_sha256"],
                        holdout_sha256=original["holdout_sha256"], input_tokens=384, generation_cap=64,
                        thinking=False, precision="NF4 weights/BF16 compute", gpus=args.gpus,
                        primary="total", requested_chunk=args.chunk_size, tolerance=TOLERANCE,
                        primary_checkpoints={key: models[key] for key in MODELS},
                        source_sha256={name: file_sha(PROJECT / name) for name in source})
        folder = output / ctx["digest"](identity)[:16]
        save_json(folder / "config.json", identity)
        print(f"Experiment 4 run directory {folder}", flush=True)
        settings = dict(output=folder, identity=identity, models=models, saved=saved,
                        panels={"dev": dev, "holdout": holdout, "robustness": fresh}, chunk_size=args.chunk_size)
        run_parallel(args.gpus, validation_only=True, **settings)
        if args.mode == "validate":
            return
        run_parallel(args.gpus, validation_only=False, **settings)
        from experiment4_report import report_results

        report_results(ctx, folder, identity, models, dev, archive)


if __name__ == "__main__":
    main()
