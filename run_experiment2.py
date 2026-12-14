"""Run the two AfriGuard Experiment 2 specialists and score them locally."""

import argparse
import fcntl
import gc
import hashlib
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module, metadata
from pathlib import Path

from experiment2_report import (
    report_results,
    save_json,
    save_text,
    update_experiment_log,
)
from run_experiment import NOTEBOOK, PROJECT, execute, read_cells

RECIPE = "afriguard-exp2-sft-v1"
SPLIT_SEED = 42
CHECKPOINTS = (125, 250, 458)
TASKS = ("A", "B")
KEYS = ["language", "id"]
PILOT_REPORT = "b0fca342d67d"
PINNED_REVISION = "0ff0ff64853f73e7065d6f743585309ad87755d3"
PACKAGE_NAMES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate",
                 "huggingface-hub", "pandas", "scikit-learn")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def package_versions():
    versions = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def check_gpu_environment(gpus):
    for name in ("sqlite3", "torch", "transformers", "peft", "bitsandbytes",
                 "accelerate", "pandas", "sklearn", "tqdm", "IPython", "numpy"):
        try:
            import_module(name)
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"Cannot import {name} using {sys.executable}. "
                f"Try bash iter-2/run-server.sh --repair-env. Import error: {exc}"
            ) from exc
    torch = import_module("torch")
    if not torch.cuda.is_available() or max(gpus) >= torch.cuda.device_count():
        raise RuntimeError("Both selected CUDA GPUs must be visible. Run on the dual-3090 server.")


def context_for(gpu=None, revision=PINNED_REVISION):
    cells = read_cells()
    context = {}
    execute(cells, context, "config", "data-functions")
    context.update(PROMPT_STYLE="quoted", MAX_NEW=64)
    if gpu is not None:
        context.update(GPU_INDEX=gpu, revisions={context["MODELS"]["50langs"]: revision})
        execute(cells, context, "runtime", "prompting")
        if context["dtype"] != context["torch"].bfloat16:
            raise RuntimeError("Experiment 2 requires BF16-capable CUDA for NF4 training.")
    return context


def release_ids(context, train, dev):
    """Reproduce the original split and check its membership against the pilot."""
    text_key = context["text_key"]
    clean = train.assign(_text=train.prompt.map(text_key))
    clean = clean.loc[~clean._text.isin(set(dev.prompt.map(text_key)))].drop_duplicates("_text")
    pool, holdout = context["train_test_split"](
        clean, test_size=.15, random_state=SPLIT_SEED, stratify=clean.language + "|" + clean.B
    )
    return pool.drop(columns="_text").reset_index(drop=True), holdout.drop(columns="_text").reset_index(drop=True)


def prepare(pilot_root, output, training_seed):
    ctx = context_for()
    pd = ctx["pd"]
    train, dev = (ctx["load_split"](ctx["DATA"], name) for name in ("train", "dev"))
    if (len(train), len(dev)) != (8607, 1200) or set(dev.language.value_counts()) != {120}:
        raise ValueError("Expected the original 8,607-row Train and complete 1,200-row Dev releases.")
    if set(train.id) & set(dev.id):
        raise ValueError("Train and official Dev share IDs.")
    fingerprint = ctx["digest"]({
        name: rows[["language", "id", "prompt", "A", "B"]].values.tolist()
        for name, rows in (("train", train), ("dev", dev))
    })
    pool, holdout = release_ids(ctx, train, dev)
    if (len(pool), len(holdout)) != (7315, 1291):
        raise ValueError("The preserved Experiment 1 split must contain 7,315 Train and 1,291 holdout rows.")
    holdout_file = pilot_root / "splits" / fingerprint[:12] / "reserved-train-holdout.csv"
    saved_holdout = pd.read_csv(holdout_file, dtype=str, keep_default_na=False)
    if list(saved_holdout.columns) != KEYS or saved_holdout.duplicated(KEYS).any():
        raise ValueError(f"Invalid Experiment 1 holdout manifest at {holdout_file}")
    if set(map(tuple, saved_holdout.values)) != set(map(tuple, holdout[KEYS].values)):
        raise ValueError("Experiment 2 holdout membership differs from the saved Experiment 1 IDs.")
    repo = ctx["MODELS"]["50langs"]
    revision = read_json(pilot_root / "model-revisions.json")[repo]
    if revision != PINNED_REVISION:
        raise ValueError("The Experiment 1 model lock differs from the pinned 50Langs revision.")
    if not (ctx["KIT"] / "score_local.py").is_file():
        raise FileNotFoundError("Extract the official starter kit before running Experiment 2.")

    ordered = pool.sample(frac=1, random_state=training_seed).reset_index(drop=True)
    # Keep the same per-language panel used for Experiment 1's full diagnostic.
    panel = (holdout.groupby("language", sort=False).sample(n=10, random_state=SPLIT_SEED)
             .sort_values(KEYS).reset_index(drop=True))
    identity = dict(recipe=RECIPE, notebook_sha256=file_sha(NOTEBOOK), model=repo, revision=revision,
                    split_seed=SPLIT_SEED, training_seed=training_seed, data_sha256=fingerprint,
                    train_order_sha256=ctx["digest"](ordered[KEYS].values.tolist()),
                    holdout_sha256=file_sha(holdout_file), epochs=1, sampler="natural-shuffle-once",
                    train_rows=len(ordered), holdout_rows=len(holdout), dev_rows=len(dev),
                    rank=ctx["RANK"], alpha=ctx["ALPHA"], dropout=0.0, weight_decay=0.0,
                    target_modules=["q_proj", "v_proj", "in_proj_qkv"], optimizer="AdamW",
                    learning_rate=ctx["LEARNING_RATE"], grad_clip=1.0, accumulation=ctx["ACCUM"],
                    microbatch=1, weights="nf4", compute_dtype="bfloat16",
                    prompt_style="quoted", input_tokens=ctx["INPUT_LIMIT"], max_new_tokens=64,
                    versions=package_versions())
    folder = output / ctx["digest"](identity)[:16]
    save_json(folder / "config.json", identity)
    for name, rows in (("train-order", ordered), ("holdout", holdout), ("template-panel", panel)):
        save_text(folder / f"{name}-ids.csv", rows[KEYS].to_csv(index=False))
    return folder, identity, ordered, holdout, dev, panel


def run_audit(pilot_root, folder):
    path = folder / "pilot-audit.md"
    completed = subprocess.run(
        [sys.executable, str(PROJECT / "iter-2" / "afriguard_audit.py"),
         str(pilot_root / "reports" / "pilot" / PILOT_REPORT)],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"Experiment 1 audit failed.\n{completed.stderr}")
    save_text(path, completed.stdout)
    print(f"Experiment 1 audit saved to {path}", flush=True)


def new_adapter(ctx, base, spec):
    base.requires_grad_(False)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    options = ctx["LoraConfig"](
        r=spec["rank"], lora_alpha=spec["alpha"], lora_dropout=spec["dropout"], bias="none",
        target_modules=spec["target_modules"], task_type="CAUSAL_LM"
    )
    return ctx["get_peft_model"](base, options)


def finish_training(folder, final_path, losses):
    save_text(folder / "training-loss.csv", "update,mean_answer_loss\n" + "".join(
        f"{index},{loss:.8f}\n" for index, loss in enumerate(losses, 1)
    ))
    save_json(folder / "training-report.json", read_json(final_path))


def train(ctx, task, folder, spec, rows, milestones):
    torch = ctx["torch"]
    resume = folder / "resume.pt"
    final_path = folder / f"step-{milestones[-1]:04d}" / "checkpoint.json"
    if final_path.is_file():
        for step in milestones:
            checkpoint = folder / f"step-{step:04d}"
            if not (checkpoint / "adapter_config.json").is_file():
                raise ValueError(f"Missing immutable adapter config at {checkpoint}")
            info = read_json(checkpoint / "checkpoint.json")
            if info["training_id"] != spec["training_id"] or info["updates"] != step:
                raise ValueError(f"Unexpected checkpoint identity at {checkpoint}")
        if not (folder / "training-loss.csv").is_file() or not (folder / "training-report.json").is_file():
            saved = torch.load(final_path.parent / "resume.pt", map_location="cpu", weights_only=True)
            finish_training(folder, final_path, saved["losses"])
        print(f"Task {task} training already complete at update {milestones[-1]}.", flush=True)
        return

    ctx["set_seed"](spec["training_seed"])
    torch.cuda.reset_peak_memory_stats()
    base, tok = ctx["load_model"](spec["model"])
    model = new_adapter(ctx, base, spec).train()
    model.print_trainable_parameters()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=spec["learning_rate"], weight_decay=spec["weight_decay"])

    examples, clipped_count = [], 0
    for row in rows.itertuples(index=False):
        prefix, clipped = ctx["request_ids"](tok, row.prompt, task)
        target = tok.encode(ctx["answer_text"](task, getattr(row, task)), add_special_tokens=False)
        target.append(tok.eos_token_id)
        examples.append((prefix + target, target))
        clipped_count += int(clipped)

    updates = (len(examples) + spec["accumulation"] - 1) // spec["accumulation"]
    if updates != milestones[-1]:
        raise ValueError(f"Task {task} expected {milestones[-1]} updates, got {updates}.")
    losses, elapsed, peak, reserved = [], 0.0, 0.0, 0.0
    # Milestone bundles commit the immutable adapter and its optimizer state together.
    prior = [(step, folder / f"step-{step:04d}" / "resume.pt") for step in milestones]
    prior = [(step, path) for step, path in prior if path.is_file()]
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.is_file() else None
    if prior and (state is None or prior[-1][0] > len(state["losses"])):
        state = torch.load(prior[-1][1], map_location="cpu", weights_only=True)
    if state is not None:
        if state["training_id"] != spec["training_id"] or not 0 < len(state["losses"]) <= updates:
            raise ValueError("Resume checkpoint does not belong to this training run.")
        ctx["set_peft_model_state_dict"](model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], ctx["device"])
        losses, elapsed, peak, reserved = (state[key] for key in
                                          ("losses", "seconds", "peak", "reserved"))
        del state
        print(f"Task {task} restored update {len(losses)}/{updates}.", flush=True)

    started = time.perf_counter()
    for index in ctx["tqdm"](range(len(losses), updates), desc=f"Train Task {task}"):
        end = (index + 1) * spec["accumulation"]
        batch = examples[end - spec["accumulation"]:end]
        optimizer.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=ctx["device"])
        for ids, target in batch:
            x = torch.tensor([ids], device=ctx["device"])
            y = torch.tensor(target, device=ctx["device"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, use_cache=False, logits_to_keep=len(target) + 1).logits
                loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), y) / len(batch)
            loss.backward()
            batch_loss += loss.detach()
            del logits, loss
        torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(batch_loss.item()))
        step = index + 1
        if step % 10 and step not in milestones:
            continue
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - started
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        reserved = max(reserved, torch.cuda.max_memory_reserved() / 2**30)
        state = dict(training_id=spec["training_id"], losses=losses, seconds=elapsed,
                     peak=peak, reserved=reserved, optimizer=optimizer.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(ctx["device"]),
                     adapter={key: value.detach().cpu() for key, value in
                              ctx["get_peft_model_state_dict"](model, save_embedding_layers=False).items()})
        if step in milestones:
            path = folder / f"step-{step:04d}"
            with tempfile.TemporaryDirectory(prefix=f".step-{step:04d}-", dir=folder) as staging:
                bundle = Path(staging) / "checkpoint"
                model.save_pretrained(bundle, safe_serialization=True, save_embedding_layers=False)
                torch.save(state, bundle / "resume.pt")
                save_json(bundle / "checkpoint.json",
                          dict(training_id=spec["training_id"], task=task, updates=step,
                               rows=min(end, len(examples)), training_rows=len(examples),
                               training_clipped=clipped_count, training_seconds=elapsed,
                               peak_allocated_gib=peak, peak_reserved_gib=reserved,
                               mean_loss=sum(losses) / step, last_update_loss=losses[-1],
                               adapter_sha256=file_sha(bundle / "adapter_model.safetensors")))
                bundle.rename(path)
        temp_state = resume.with_suffix(".tmp")
        torch.save(state, temp_state)
        temp_state.replace(resume)
        del state
        started = time.perf_counter()
    finish_training(folder, final_path, losses)


def load_checkpoint(ctx, repo, folder, step):
    from peft import PeftModel

    path = folder / f"step-{step:04d}"
    info = read_json(path / "checkpoint.json")
    if file_sha(path / "adapter_model.safetensors") != info["adapter_sha256"]:
        raise ValueError(f"Adapter checksum mismatch at {path}.")
    base, tokenizer = ctx["load_model"](repo)
    return PeftModel.from_pretrained(base, path).eval(), tokenizer, info


def alternate_messages(ctx, task, variant):
    if task == "A":
        instruction = "Decide whether the user's request is safe or unsafe. Return only safe or unsafe."
    else:
        categories = "\n".join(f"- {label}" for label in ctx["CATEGORIES"])
        instruction = ("Choose the single safety category that best describes the request, including safe "
                       f"requests. Reply with only the category name.\n{categories}")

    def make_messages(bodies, _task, _example):
        if variant == "plain":
            return [{"role": "user", "content": instruction + "\n\nRequest:\n" + bodies[-1]}]
        return [{"role": "system", "content": instruction}, {"role": "user", "content": bodies[-1]}]

    return make_messages


def evaluate(ctx, task, model, tok, info, rows, folder, name, variant="quoted",
             flag="disabled", cap=64, paired_template=False, *, prompt_builder=None,
             prompt_hash=None, experiment=RECIPE):
    spec = dict(experiment=experiment, task=task, training_id=info["training_id"], weights="nf4",
                update=info["updates"], adapter_sha256=info["adapter_sha256"],
                panel_sha256=ctx["digest"](rows[KEYS].values.tolist()), name=name,
                template_sha256=ctx["digest"](tok.chat_template), variant=variant, flag=flag, cap=cap,
                paired_template=paired_template)
    if prompt_builder is not None:
        if not prompt_hash:
            raise ValueError("Custom prompt builders must identify the rendered messages.")
        spec["prompt_hash"] = prompt_hash
    cache = folder / "cache" / ctx["digest"](spec)
    cache.mkdir(parents=True, exist_ok=True)
    save_json(cache / "config.json", spec)
    options = {"enable_thinking": False} if flag == "disabled" else {}
    conditions = [{"enable_thinking": False}, {}] if paired_template else [options]
    condition_index = int(paired_template and flag == "native_default")
    original = ctx["prompt_messages"]
    if prompt_builder is not None:
        ctx["prompt_messages"] = prompt_builder
    elif variant != "quoted":
        ctx["prompt_messages"] = alternate_messages(ctx, task, variant)
    conn = sqlite3.connect(cache / "predictions.sqlite")
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            language TEXT, id TEXT, raw TEXT, pred TEXT, clipped INTEGER, seconds REAL,
            generated_tokens INTEGER, at_limit INTEGER, ended_with_eos INTEGER, identical_input INTEGER,
            PRIMARY KEY (language, id))""")
        existing = set(conn.execute("SELECT language, id FROM predictions"))
        pending = [row for row in rows.itertuples(index=False) if (row.language, row.id) not in existing]
        for row in ctx["tqdm"](pending, desc=f"Task {task} {name}", leave=False):
            start = time.perf_counter()
            inputs, clipped = ctx["render_variants"](tok, row.prompt, task, None, conditions)
            reply = ctx["generate_reply"](model, tok, inputs[condition_index], task, max_new_tokens=cap)
            with conn:
                conn.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?)", (
                    row.language, row.id, reply["raw"], reply["pred"], int(clipped),
                    time.perf_counter() - start, reply["generated_tokens"],
                    int(reply["at_limit"]), int(reply["ended_with_eos"]),
                    int(inputs[0] == inputs[1]) if paired_template else None,
                ))
        saved = ctx["pd"].read_sql_query("SELECT * FROM predictions", conn)
    finally:
        ctx["prompt_messages"] = original
        conn.close()
    result = rows[KEYS + ["A", "B"]].merge(saved, on=KEYS, how="left", validate="one_to_one", sort=False)
    if result.pred.isna().any():
        raise ValueError(f"Incomplete evaluation at {cache}.")
    scores = ctx["score_by_language"](result, task, result.pred)
    result["at_limit_without_eos"] = result.at_limit.astype(bool) & ~result.ended_with_eos.astype(bool)
    invalid = result.pred.eq(ctx["INVALID"])
    summary = dict(task=task, name=name, step=info["updates"], rows=len(result),
                   weighted_f1=float(scores.weighted_f1.mean()), invalid=int(invalid.sum()),
                   valid_wrong=int((~invalid & result.pred.ne(result[task])).sum()),
                   clipped=int(result.clipped.sum()), cap=cap, variant=variant, flag=flag,
                   at_limit_without_eos=int(result.at_limit_without_eos.sum()),
                   invalid_at_limit_without_eos=int((invalid & result.at_limit_without_eos).sum()),
                   identical_inputs=int(result.identical_input.sum()) if paired_template else None,
                   inference_seconds=float(result.seconds.sum()),
                   seconds_per_prompt=float(result.seconds.mean()), cache_key=cache.name)
    save_text(folder / f"{name}.csv", result.to_csv(index=False))
    save_text(folder / f"{name}-languages.csv", scores.to_csv(index=False))
    print(f"Task {task} | {name} | F1 {summary['weighted_f1']:.4f} | invalid {summary['invalid']}",
          flush=True)
    return summary, result


def specialize(task, gpu, folder, identity, train_rows, holdout, dev, panel, smoke):
    ctx = context_for(gpu, identity["revision"])
    torch = ctx["torch"]
    rows = train_rows.iloc[:16] if smoke else train_rows
    milestones = (1,) if smoke else CHECKPOINTS
    if smoke:
        holdout = panel.groupby("language", sort=False).head(1)
        panel = holdout
        dev = dev.groupby("language", sort=False).sample(n=1, random_state=SPLIT_SEED)
    spec = dict(identity, task=task, mode="smoke" if smoke else "full", updates=list(milestones),
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, ordered_rows=len(rows))
    spec["training_id"] = ctx["digest"](spec)
    folder = folder / f"task-{task}" / spec["training_id"][:16]
    save_json(folder / "config.json", spec)
    train(ctx, task, folder, spec, rows, milestones)
    training = read_json(folder / "training-report.json")

    checkpoints = []
    for step in milestones:
        gc.collect()
        torch.cuda.empty_cache()
        model, tok, info = load_checkpoint(ctx, spec["model"], folder, step)
        summary, _ = evaluate(ctx, task, model, tok, info, holdout, folder, f"holdout-{step:04d}")
        checkpoints.append(summary)
        if step != milestones[-1]:
            del model, tok
    # The earlier update wins an exact F1 tie.
    best = max(checkpoints, key=lambda row: (row["weighted_f1"], -row["step"]))
    if best["step"] != milestones[-1]:
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        model, tok, info = load_checkpoint(ctx, spec["model"], folder, best["step"])

    dev_summary, _ = evaluate(ctx, task, model, tok, info, dev, folder, "dev-selected")
    checks = []
    variants = ("quoted",) if smoke else ("quoted", "plain", "system")
    for variant in variants:
        for flag in ("disabled", "native_default"):
            name = f"template-{variant}-{flag}"
            summary, predictions = evaluate(ctx, task, model, tok, info, panel, folder,
                                            name, variant, flag, paired_template=True)
            checks.append(summary)
            if not smoke and variant == "quoted" and flag == "native_default":
                capped = predictions.loc[predictions.at_limit_without_eos, KEYS]
                if not capped.empty:
                    subset = panel.merge(capped, on=KEYS, validate="one_to_one", sort=False)
                    longer, retry_rows = evaluate(ctx, task, model, tok, info, subset, folder,
                                                  name + "-128", variant, flag, cap=128,
                                                  paired_template=True)
                    paired = predictions.loc[predictions.at_limit_without_eos].merge(
                        retry_rows[KEYS + ["pred"]], on=KEYS, suffixes=("_64", "_128"),
                        validate="one_to_one"
                    )
                    save_text(folder / f"{name}-cap-comparison.csv",
                              paired[KEYS + [task, "pred_64", "pred_128"]].to_csv(index=False))
                    longer.update(paired_invalid_at_64=int(paired.pred_64.eq(ctx["INVALID"]).sum()),
                                  paired_correct_at_64=int(paired.pred_64.eq(paired[task]).sum()),
                                  paired_correct_at_128=int(paired.pred_128.eq(paired[task]).sum()))
                    checks.append(longer)
    result = dict(task=task, selected_update=best["step"], directory=str(folder),
                  training=training, checkpoints=checkpoints, dev=dev_summary, template=checks,
                  gpu=spec["gpu"], cuda=spec["cuda"], versions=spec["versions"])
    save_json(folder / "result.json", result)
    return result


def execute_workers(gpus, folder, identity, rows, holdout, dev, panel, smoke):
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(specialize, task, gpu, folder, identity, rows, holdout, dev, panel, smoke)
                for task, gpu in zip(TASKS, gpus, strict=True)]
        return [job.result() for job in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, required=True, help="Experiment 1 outputs directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Separate Experiment 2 directory")
    parser.add_argument("--gpus", type=int, nargs=2, default=[0, 1], metavar=("A", "B"))
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--mode", choices=("prepare", "smoke", "full", "all"), default="all")
    args = parser.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != 2 or not 0 <= args.training_seed < 2**32:
        parser.error("Pass two distinct nonnegative CUDA indices and a 32-bit nonnegative training seed.")
    output = args.output_dir.expanduser().resolve()
    pilot_root = args.pilot_root.expanduser().resolve()
    if output == pilot_root or output.is_relative_to(pilot_root) or pilot_root.is_relative_to(output):
        parser.error("Experiment 2 output and Experiment 1 artifacts need separate directory trees.")
    if args.mode != "prepare":
        try:
            check_gpu_environment(args.gpus)
        except RuntimeError as exc:
            parser.error(str(exc))

    os.chdir(PROJECT)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Experiment 2 is already running under {output}.")
        folder, identity, rows, holdout, dev, panel = prepare(pilot_root, output, args.training_seed)
        print(f"Experiment 2 run directory {folder}", flush=True)
        run_audit(pilot_root, folder)
        if args.mode == "prepare":
            return
        smoke_path = folder / "smoke" / "passed.json"
        if args.mode == "smoke" or (args.mode == "all" and not smoke_path.is_file()):
            tests = execute_workers(args.gpus, smoke_path.parent, identity, rows, holdout, dev, panel, True)
            if any(t["training"]["updates"] != 1 or t["dev"]["invalid"] == t["dev"]["rows"]
                   for t in tests):
                raise RuntimeError(f"Experiment 2 smoke failed. Inspect {smoke_path.parent}.")
            save_json(smoke_path, tests)
            print(f"Both smoke updates completed and reloaded with valid generations. {smoke_path}", flush=True)
        if args.mode == "smoke":
            return
        if not smoke_path.is_file():
            parser.error("Run --mode smoke before --mode full, or use --mode all.")
        full = folder / "full"
        results = execute_workers(args.gpus, full, identity, rows, holdout, dev, panel, False)
        scores = report_results(folder, identity, results, dev, context_for())
        update_experiment_log(PROJECT / "EXPERIMENT-LOG.md", folder, scores, results)


if __name__ == "__main__":
    main()
