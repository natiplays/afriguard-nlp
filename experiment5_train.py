"""Train a fresh Experiment 2 adapter with Experiment 5's single intervention."""

import hashlib
import tempfile
import time
from pathlib import Path

from experiment2_report import save_json
from experiment3_train import batches, encode_rows
from run_experiment2 import file_sha, finish_training, new_adapter, read_json


def adapter_state(ctx, model):
    return {key: tensor.detach().cpu() for key, tensor in
            ctx["get_peft_model_state_dict"](model, save_embedding_layers=False).items()}


def tensor_digest(torch, tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        digest.update(repr((name, str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def row_loss(torch, logits, target, weight, count):
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), target) * weight / count


def check_unit_loss(ctx, model, tok, row, spec, params):
    """Compare both objectives on the exact same parent-style forward pass."""
    torch = ctx["torch"]
    quoted = ctx["pd"].DataFrame([dict(prompt=row.prompt, B=row.B, format="quoted")])
    ids, target, _, clipped = encode_rows(ctx, tok, quoted, spec)[0]
    prefix, parent_clipped = ctx["request_ids"](tok, row.prompt, "B")
    parent_target = tok.encode(ctx["answer_text"]("B", row.B), add_special_tokens=False) + [tok.eos_token_id]
    if target != parent_target or ids != prefix + parent_target or clipped != parent_clipped:
        raise ValueError("Quoted training tokens differ from Experiment 2.")
    x = torch.tensor([ids], device=ctx["device"])
    y = torch.tensor(target, device=ctx["device"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x, use_cache=False, logits_to_keep=len(target) + 1).logits
        parent = torch.nn.functional.cross_entropy(logits[0, :-1].float(), y) / spec["accumulation"]
        measured = row_loss(torch, logits, y, 1.0, spec["accumulation"])
    if not torch.equal(parent, measured) or not torch.isfinite(parent):
        raise ValueError("Unit-weighted loss differs from Experiment 2.")
    reference = torch.autograd.grad(parent, params, retain_graph=True)
    if not all(torch.isfinite(gradient).all() for gradient in reference) or not any(
        torch.count_nonzero(gradient) for gradient in reference
    ):
        raise ValueError("The quoted reference produced non-finite or all-zero adapter gradients.")
    # The two paths share the forward graph. Differentiate the difference in
    # one backward pass so CUDA reduction order cannot perturb two copies of
    # the gradient after the objective derivatives have already matched.
    differences = torch.autograd.grad(parent - measured, (logits, *params))
    if any(torch.count_nonzero(gradient) for gradient in differences):
        raise ValueError("Unit-weighted gradient differences did not cancel against Experiment 2.")
    return float(parent.detach())


def checkpoints(folder, spec, milestones):
    completed = {}
    for step in milestones:
        bundle = folder / f"step-{step:04d}"
        path = bundle / "checkpoint.json"
        if not path.is_file():
            continue
        info = read_json(path)
        initial = spec["initial_adapter_sha256"] or info["initial_adapter_sha256"]
        if (info["training_id"] != spec["training_id"] or info["updates"] != step
                or info["initial_adapter_sha256"] != initial
                or not (bundle / "adapter_config.json").is_file()
                or file_sha(bundle / "adapter_model.safetensors") != info["adapter_sha256"]):
            raise ValueError(f"Immutable checkpoint validation failed at {bundle}.")
        completed[step] = info
    if len({info["initial_adapter_sha256"] for info in completed.values()}) > 1:
        raise ValueError("Milestone bundles disagree on initial adapter tensors.")
    return completed


def resume_state(ctx, folder, spec, initial_hash, completed):
    """Recover the latest committed update even after a milestone-only write."""
    torch = ctx["torch"]
    latest = folder / "resume.pt"
    state = torch.load(latest, map_location="cpu", weights_only=True) if latest.is_file() else None
    if completed and (state is None or max(completed) > state["updates"]):
        bundle = folder / f"step-{max(completed):04d}"
        state = torch.load(bundle / "resume.pt", map_location="cpu", weights_only=True)
    if state is not None and (state["training_id"] != spec["training_id"]
                             or state["initial_adapter_sha256"] != initial_hash
                             or not 0 < state["updates"] == len(state["losses"]) <= spec["updates"][-1]
                             or not state["optimizer"]["state"]
                             or any(int(p["step"]) != state["updates"] for p in state["optimizer"]["state"].values())):
        raise ValueError("Resume state does not match this run or its optimizer updates.")
    return state


def train(ctx, folder, spec, rows, *, stop_at=None, parity=False):
    torch = ctx["torch"]
    milestones = spec["updates"]
    final_step = milestones[-1]
    completed = checkpoints(folder, spec, milestones)
    if final_step in completed:
        if set(completed) != set(milestones):
            raise ValueError("A finished run is missing earlier immutable checkpoints.")
        if not (folder / "training-report.json").is_file() or not (folder / "training-loss.csv").is_file():
            state = resume_state(ctx, folder, spec, completed[final_step]["initial_adapter_sha256"], completed)
            finish_training(folder, folder / f"step-{final_step:04d}" / "checkpoint.json", state["losses"])
        return completed

    indexes = batches(len(rows), spec["accumulation"])
    if len(indexes) != final_step:
        raise ValueError("Training row count and update budget do not match.")
    ctx["set_seed"](spec["training_seed"])
    torch.cuda.reset_peak_memory_stats()
    base, tok = ctx["load_model"](spec["model"])
    model = new_adapter(ctx, base, spec).train()
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("The fresh adapter has no trainable tensors.")
    initial_hash = tensor_digest(torch, adapter_state(ctx, model))
    if spec["initial_adapter_sha256"] and initial_hash != spec["initial_adapter_sha256"]:
        raise ValueError("The measured run initialized different adapter tensors from smoke.")
    state = resume_state(ctx, folder, spec, initial_hash, completed)
    optimizer = torch.optim.AdamW(params, lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    examples = list(zip(encode_rows(ctx, tok, rows, spec), rows.loss_weight.to_list(), strict=True))
    clipped = {name: sum(was_clipped for (_, _, fmt, was_clipped), _ in examples if fmt == name)
               for name in rows.format.unique()}
    losses, elapsed, peak, reserved = [], 0.0, 0.0, 0.0
    if parity:
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(ctx["device"])
        loss = check_unit_loss(ctx, model, tok, next(rows.itertuples(index=False)), spec, params)
        save_json(folder / "unit-loss.json", dict(loss=loss, gradients_match=True,
                                                 check="zero-gradient-of-loss-difference"))
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state(cuda_rng, ctx["device"])
    if state is not None:
        ctx["set_peft_model_state_dict"](model, state["adapter"])
        if tensor_digest(torch, adapter_state(ctx, model)) != tensor_digest(torch, state["adapter"]):
            raise ValueError("The adapter did not restore exactly.")
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], ctx["device"])
        losses, elapsed, peak, reserved = (state[key] for key in ("losses", "seconds", "peak", "reserved"))
        print(f"{spec['arm']} restored training update {len(losses)}/{final_step}.", flush=True)
        del state

    restored = len(losses)
    started = time.perf_counter()
    for index in ctx["tqdm"](range(restored, stop_at or final_step), desc=f"Train {spec['arm']}"):
        begin, end = indexes[index]
        batch = examples[begin:end]
        optimizer.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=ctx["device"])
        for (ids, target, _, _), weight in batch:
            x = torch.tensor([ids], device=ctx["device"])
            y = torch.tensor(target, device=ctx["device"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, use_cache=False, logits_to_keep=len(target) + 1).logits
                loss = row_loss(torch, logits, y, float(weight), len(batch))
            loss.backward()
            batch_loss += loss.detach()
            del logits, loss
        gradient = float(torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"], error_if_nonfinite=True))
        optimizer.step()
        losses.append(float(batch_loss.item()))
        step = index + 1
        if step % 10 and step not in milestones and step != stop_at:
            continue
        torch.cuda.synchronize(ctx["device"])
        elapsed += time.perf_counter() - started
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        reserved = max(reserved, torch.cuda.max_memory_reserved() / 2**30)
        state = dict(training_id=spec["training_id"], initial_adapter_sha256=initial_hash,
                     updates=step, losses=losses, seconds=elapsed, peak=peak, reserved=reserved,
                     optimizer=optimizer.state_dict(), adapter=adapter_state(ctx, model),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(ctx["device"]))
        if step in milestones:
            path = folder / f"step-{step:04d}"
            with tempfile.TemporaryDirectory(prefix=f".step-{step:04d}-", dir=folder) as staging:
                bundle = Path(staging) / "checkpoint"
                model.save_pretrained(bundle, safe_serialization=True, save_embedding_layers=False)
                torch.save(state, bundle / "resume.pt")
                info = dict(training_id=spec["training_id"], task="B", arm=spec["arm"], updates=step,
                            rows=end, training_rows=len(rows), training_clipped_by_format=clipped,
                            last_batch_rows=len(batch), gradient_norm=gradient, resume_start=restored,
                            initial_adapter_sha256=initial_hash, training_seconds=elapsed,
                            peak_allocated_gib=peak, peak_reserved_gib=reserved,
                            mean_loss=sum(losses) / step, last_update_loss=losses[-1],
                            adapter_sha256=file_sha(bundle / "adapter_model.safetensors"))
                save_json(bundle / "checkpoint.json", info)
                bundle.rename(path)
            completed[step] = info
        latest = folder / "resume.pt"
        staged = latest.with_suffix(".tmp")
        torch.save(state, staged)
        staged.replace(latest)
        del state
        started = time.perf_counter()
    if final_step in completed:
        finish_training(folder, folder / f"step-{final_step:04d}" / "checkpoint.json", losses)
    return completed
