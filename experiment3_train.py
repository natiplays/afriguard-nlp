"""Continue the frozen Experiment 2 LoRA and AdamW state in a separate run."""

import gc
import tempfile
import time
from pathlib import Path

from experiment2_report import save_json, save_text
from experiment3_reference import messages
from run_experiment2 import file_sha, new_adapter, read_json

START = 458
MILESTONES = (573, 687, 916)


def batches(length, accumulation):
    return [(start, min(start + accumulation, length)) for start in range(0, length, accumulation)]


def read_bundle(ctx, path, info, *, parent=False):
    from safetensors.torch import load_file

    weights = path / "adapter_model.safetensors"
    if file_sha(weights) != info["adapter_sha256"]:
        raise ValueError(f"Adapter hash mismatch in {path}")
    if parent and file_sha(path / "resume.pt") != info["state_sha256"]:
        raise ValueError("Experiment 2 optimizer state changed since validation.")
    state = ctx["torch"].load(path / "resume.pt", map_location="cpu", weights_only=True)
    tensors = load_file(weights)
    torch = ctx["torch"]
    if tensors.keys() != state["adapter"].keys() or not all(
        torch.equal(tensors[key], state["adapter"][key]) for key in tensors
    ):
        raise ValueError(f"Resume adapter and PEFT adapter differ in {path}")
    expected = info["updates"]
    if parent:
        valid = state["training_id"] == info["training_id"] and len(state["losses"]) == expected == START
    else:
        valid = state["training_id"] == info["training_id"] and state["updates"] == expected
    adam = state["optimizer"]["state"]
    if not valid or not adam or any(int(param["step"]) != expected for param in adam.values()):
        raise ValueError(f"AdamW moments or checkpoint counters do not match update {expected}.")
    return state


def save_bundle(ctx, folder, spec, model, state, consumed, clipped, gradient):
    step = state["updates"]
    path = folder / f"step-{step:04d}"
    with tempfile.TemporaryDirectory(prefix=f".step-{step:04d}-", dir=folder) as temp:
        bundle = Path(temp) / "checkpoint"
        model.save_pretrained(bundle, safe_serialization=True, save_embedding_layers=False)
        ctx["torch"].save(state, bundle / "resume.pt")
        info = dict(training_id=spec["training_id"], arm=spec["arm"], updates=step,
                    second_epoch_rows=consumed, train_clipped_by_format=clipped,
                    training_seconds=state["seconds"], peak_allocated_gib=state["peak"],
                    peak_reserved_gib=state["reserved"], last_loss=state["losses"][-1],
                    gradient_norm=gradient, parent_adapter_sha256=spec["parent_adapter_sha256"],
                    adapter_sha256=file_sha(bundle / "adapter_model.safetensors"))
        save_json(bundle / "checkpoint.json", info)
        bundle.rename(path)
    return info


def initialize_training(ctx, spec, state):
    torch = ctx["torch"]
    ctx["set_seed"](spec["training_seed"])
    base, tok = ctx["load_model"](spec["model"])
    model = new_adapter(ctx, base, spec).train()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("LoRA was loaded without trainable parameters.")
    result = ctx["set_peft_model_state_dict"](model, state["adapter"])
    if result is not None and getattr(result, "unexpected_keys", []):
        raise ValueError(f"Unexpected adapter keys: {result.unexpected_keys}")
    loaded = ctx["get_peft_model_state_dict"](model, save_embedding_layers=False)
    if loaded.keys() != state["adapter"].keys() or not all(
        torch.equal(tensor.detach().cpu(), state["adapter"][key]) for key, tensor in loaded.items()
    ):
        raise ValueError("Trainable LoRA state did not load exactly.")
    optimizer = torch.optim.AdamW(params, lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], ctx["device"])
    return model, tok, params, optimizer


def encode_rows(ctx, tok, rows, spec):
    encoded = []
    original = ctx["prompt_messages"]
    builders = {variant: messages(ctx, variant) for variant in rows.format.unique()}
    try:
        for row in rows.itertuples(index=False):
            ctx["prompt_messages"] = builders[row.format]
            ids, clipped = ctx["request_ids"](tok, row.prompt, "B")
            target = tok.encode(row.B, add_special_tokens=False) + [tok.eos_token_id]
            if (not ids or not target or not isinstance(tok.eos_token_id, int)
                    or len(ids) > spec["input_tokens"] or any(t is None for t in target)):
                raise ValueError("A rendered training example violates the token or target policy.")
            encoded.append((ids + target, target, row.format, clipped))
    finally:
        ctx["prompt_messages"] = original
    return encoded


def train_continuation(ctx, folder, spec, rows, milestones, parent_dir, parent, on_step=None):
    torch = ctx["torch"]
    indexes = batches(len(rows), spec["accumulation"])
    if len(indexes) != milestones[-1] - START:
        raise ValueError("Continuation row count does not match its update budget.")
    completed = {}
    for step in milestones:
        path = folder / f"step-{step:04d}" / "checkpoint.json"
        if path.exists():
            info = read_json(path)
            if (info["training_id"] != spec["training_id"] or info["updates"] != step
                    or info["parent_adapter_sha256"] != spec["parent_adapter_sha256"]
                    or file_sha(path.parent / "adapter_model.safetensors") != info["adapter_sha256"]):
                raise ValueError(f"Checkpoint validation failed for {path}")
            completed[step] = info
        elif any((folder / f"step-{later:04d}").exists() for later in milestones if later > step):
            raise ValueError("A continuation milestone is missing before an existing later checkpoint.")
    # Consume or recreate checkpoint evaluations before advancing the same arm.
    if on_step:
        for step, info in completed.items():
            on_step(step, info, None, None)
    rolling = folder / "resume.pt"
    last = max(completed, default=START)
    if last == milestones[-1]:
        state = read_bundle(ctx, folder / f"step-{last:04d}", completed[last])
        save_losses(folder, state)
        return completed
    state = torch.load(rolling, map_location="cpu", weights_only=True) if rolling.exists() else None
    if state is not None and (state["training_id"] != spec["training_id"]
                              or state["parent_adapter_sha256"] != spec["parent_adapter_sha256"]
                              or not START < state["updates"] < milestones[-1]
                              or len(state["losses"]) != state["updates"] - START):
        raise ValueError("Rolling state does not belong to this continuation.")
    if state is None or state["updates"] <= last:
        if last == START:
            state = read_bundle(ctx, parent_dir, parent, parent=True)
            state.update(updates=START, losses=[], seconds=0.0, peak=0.0, reserved=0.0)
        else:
            state = read_bundle(ctx, folder / f"step-{last:04d}", completed[last])
    if state["updates"] > START and any(step <= state["updates"] and step not in completed for step in milestones):
        raise ValueError("Rolling optimizer state is ahead of a missing immutable milestone.")
    step, losses = state["updates"], state["losses"]
    elapsed, peak, reserved = (state[key] for key in ("seconds", "peak", "reserved"))
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, tok, params, optimizer = initialize_training(ctx, spec, state)
    del state
    encoded = encode_rows(ctx, tok, rows, spec)
    print(f"{spec['arm']} resumes from cumulative update {step}.", flush=True)
    started = time.perf_counter()
    for index in ctx["tqdm"](range(step - START, len(indexes)), desc=spec["arm"]):
        begin, end = indexes[index]
        optimizer.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=ctx["device"])
        for ids, target, _, _ in encoded[begin:end]:
            x = torch.tensor([ids], device=ctx["device"])
            y = torch.tensor(target, device=ctx["device"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(input_ids=x, use_cache=False, logits_to_keep=len(target) + 1).logits
                loss = torch.nn.functional.cross_entropy(output[0, :-1].float(), y) / (end - begin)
            loss.backward()
            batch_loss += loss.detach()
            del output, loss
        grad_norm = torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"], error_if_nonfinite=True)
        if grad_norm.item() <= 0:
            raise RuntimeError("The trainable continuation adapter received no nonzero gradients.")
        optimizer.step()
        losses.append(float(batch_loss.item()))
        step = START + index + 1
        if step % 10 and step not in milestones:
            continue
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - started
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        reserved = max(reserved, torch.cuda.max_memory_reserved() / 2**30)
        state = dict(training_id=spec["training_id"], parent_adapter_sha256=spec["parent_adapter_sha256"],
                     updates=step, losses=losses, seconds=elapsed, peak=peak, reserved=reserved,
                     optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(ctx["device"]),
                     adapter={key: value.detach().cpu() for key, value in
                              ctx["get_peft_model_state_dict"](model, save_embedding_layers=False).items()})
        if step in milestones:
            clipped = {}
            for _, _, variant, was_clipped in encoded[:end]:
                clipped[variant] = clipped.get(variant, 0) + int(was_clipped)
            info = save_bundle(ctx, folder, spec, model, state, end, clipped, float(grad_norm.item()))
            completed[step] = info
        temp = rolling.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(rolling)
        if step in milestones and on_step:
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            model.gradient_checkpointing_disable()
            on_step(step, info, model, tok)
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"], ctx["device"])
            torch.cuda.reset_peak_memory_stats()
        if step == milestones[-1]:
            save_losses(folder, state)
        del state
        started = time.perf_counter()
    return completed


def save_losses(folder, state):
    save_text(folder / "training-loss.csv", "cumulative_update,mean_answer_loss\n" + "".join(
        f"{step},{loss:.8f}\n" for step, loss in enumerate(state["losses"], START + 1)
    ))
