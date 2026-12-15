"""Read and verify the frozen Experiment 2 and 3 inference references."""

from pathlib import Path

from experiment3_reference import FINAL_FORMATS, keyed, read_series, reference_inputs
from run_experiment2 import KEYS, file_sha, read_json
from run_experiment3 import plan_rows

MODELS = ("B-parent", "A-458", "B-mixed", "B-control")
EXPECTED = {"A-458": .902346, "B-parent": .585974, "B-control": .567773, "B-mixed": .561279}
METHODS = ("total", "mean", "total_eos", "mean_eos")


def checkpoint(ctx, name, task, folder, step, original, record=None, parent=None):
    cfg = read_json(folder / "config.json")
    bundle = folder / f"step-{step:04d}"
    info = read_json(bundle / "checkpoint.json")
    if (cfg["training_id"] != ctx["digest"]({k: v for k, v in cfg.items() if k != "training_id"})
            or info["training_id"] != cfg["training_id"] or info["updates"] != step
            or any(cfg.get(k) != original[k] for k in
                   ("model", "revision", "data_sha256", "holdout_sha256", "notebook_sha256", "versions"))
            or file_sha(bundle / "adapter_model.safetensors") != info["adapter_sha256"]):
        raise ValueError(f"Checkpoint identity or checksum mismatch for {name}.")
    if record is None:
        if cfg["task"] != task or info["task"] != task:
            raise ValueError(f"Task mismatch for {name}.")
    elif (info != record or cfg.get("arm") != name or info.get("arm") != name
          or cfg.get("mode") != "measured"
          or cfg.get("parent_adapter_sha256") != parent["adapter_sha256"]
          or info.get("parent_adapter_sha256") != parent["adapter_sha256"]
          or cfg.get("parent_state_sha256") != parent["state_sha256"]):
        raise ValueError(f"Continuation provenance mismatch for {name}.")
    return dict(name=name, task=task, directory=str(folder), step=step,
                adapter_sha256=info["adapter_sha256"], training_id=info["training_id"],
                adapter_config_sha256=file_sha(bundle / "adapter_config.json"))


def prepare(exp2, exp3, pilot, early=False):
    ctx, original, paths, pool, holdout, dev, panel, exp2_preds, parent_hold, parent = reference_inputs(exp2, pilot)
    meta = read_json(exp3 / "report" / "results.json")
    _, fresh = plan_rows(ctx, pool, holdout, panel)
    fresh_ids = ctx["pd"].read_csv(exp3 / "robustness-ids.csv", dtype=str, keep_default_na=False)
    archive = exp3 / "experiment-3-aggregates.zip"
    if not archive.is_file() or not (exp3 / "report" / "EXPERIMENT-3-REPORT.md").is_file():
        raise ValueError("The completed Experiment 3 report and aggregate archive are required.")
    identity = meta["identity"]
    if (identity != read_json(exp3 / "config.json")
            or identity["parent_run"] != exp2.name
            or any(identity.get(k) != original[k] for k in
                   ("model", "revision", "data_sha256", "holdout_sha256", "notebook_sha256", "versions"))
            or identity["parent_adapter_sha256"] != parent["adapter_sha256"]
            or identity["parent_state_sha256"] != parent["state_sha256"]
            or not fresh_ids.equals(fresh[KEYS])
            or ctx["digest"](fresh_ids.values.tolist()) != identity["robustness_ids_sha256"]
            or keyed(fresh) & keyed(panel)):
        raise ValueError("Experiment 3 split, parentage, or exact final robustness panel differs.")
    models = {name: checkpoint(ctx, name, task, paths[task], 458, original)
              for name, task in (("A-458", "A"), ("B-parent", "B"))}
    children = {item["arm"]: item for item in meta["arms"]}
    if set(children) != {"B-control", "B-mixed"} or len(meta["arms"]) != 2:
        raise ValueError("Both measured Experiment 3 arms are required.")
    saved = {"A-458": {"dev": exp2_preds["A"],
                       "holdout": read_series(ctx, paths["A"] / "holdout-0458.csv", holdout)},
             "B-parent": {"dev": exp2_preds["B"], "holdout": parent_hold}}
    for name, child in children.items():
        if child["selected_update"] != 573:
            raise ValueError(f"Unexpected selected update for {name}.")
        folder = exp3 / "measured" / name / Path(child["directory"]).name
        records = [info for info in child["checkpoints"] if info["updates"] == 573]
        if len(records) != 1 or read_json(folder / "result.json") != child:
            raise ValueError(f"Unverified selected run for {name}.")
        models[name] = checkpoint(ctx, name, "B", folder, 573, original, records[0], parent)
        if abs(meta["scores"][name]["b_avg"] - EXPECTED[name]) > 1e-6:
            raise ValueError(f"Experiment 3 reference score changed for {name}.")
        saved[name] = {"dev": read_series(ctx, folder / "dev-selected.csv", dev),
                       "holdout": read_series(ctx, folder / "holdout-0573.csv", holdout)}
        for variant in FINAL_FORMATS:
            artifact = folder / f"final-300-{variant}-disabled.csv"
            if artifact.is_file():
                saved[name][variant] = read_series(ctx, artifact, fresh)
    for name, frames in saved.items():
        task = models[name]["task"]
        for label, frameset in frames.items():
            if not frameset.raw.map(lambda raw: ctx["parse_label"](raw, task)).eq(frameset.pred).all():
                raise ValueError(f"Saved generation output failed parser reproduction for {name} {label}.")
        dev_f1 = ctx["score_by_language"](frames["dev"], task, frames["dev"].pred).weighted_f1.mean()
        if abs(dev_f1 - EXPECTED[name]) > 1e-6:
            raise ValueError(f"Saved generation predictions failed F1 reproduction for {name}.")
    if early:
        for step in (125, 250):
            name = f"B-early-{step}"
            models[name] = checkpoint(ctx, name, "B", paths["B"], step, original)
            saved[name] = {"holdout": read_series(ctx, paths["B"] / f"holdout-{step:04d}.csv", holdout)}
    return ctx, original, models, saved, holdout, dev, fresh, archive
