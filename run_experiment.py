"""Run the Experiment 1 notebook headlessly on one or two CUDA GPUs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
NOTEBOOK = PROJECT / "AfriGuard-RTX4060-Experiment-1.ipynb"
DEFAULT_OUTPUT = PROJECT / "outputs" / "afriguard-exp1"
GPU_CELLS = (
    "runtime", "prompting", "storage", "template-check", "training", "run-functions"
)


def read_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}


def execute(cells, context, *names):
    for name in names:
        code = compile(cells[name], f"{NOTEBOOK.name}:{name}", "exec")
        exec(code, context)


def prepare(cells, mode, output):
    context = {}
    execute(cells, context, "config")
    context.update(MODE=mode, OUT=output)
    execute(cells, context, "data-functions", "prepare")
    return context


def run_worker(name, gpu, mode, output):
    print(f"{name} assigned to cuda:{gpu}", flush=True)
    cells = read_cells()
    context = prepare(cells, mode, output)
    context["GPU_INDEX"] = gpu
    execute(cells, context, "revisions", *GPU_CELLS)
    runs, diagnostics, specs = context["run_models"]([name])
    # The parent can build the reports from labels and predictions alone.
    runs = [(summary, scores, rows.drop(columns="prompt")) for summary, scores, rows in runs]
    return runs, diagnostics, specs


def run_experiment(mode, gpus, output):
    cells = read_cells()
    context = prepare(cells, mode, output)
    execute(cells, context, "manifests", "revisions")
    if len(gpus) == 1:
        context["GPU_INDEX"] = gpus[0]
        execute(cells, context, *GPU_CELLS, "run")
    else:
        runs, diagnostics, specs = [], [], {}
        # Start a fresh interpreter per worker so each selects CUDA independently.
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [
                pool.submit(run_worker, name, gpu, mode, output)
                for name, gpu in zip(context["MODELS"], gpus, strict=True)
            ]
            for job in jobs:
                model_runs, model_checks, model_specs = job.result()
                runs.extend(model_runs)
                diagnostics.extend(model_checks)
                specs.update(model_specs)
        context.update(runs=runs, diagnostics=diagnostics, run_specs=specs)
    execute(cells, context, "reporting")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "baseline", "pilot"), default="smoke")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], metavar="CUDA_INDEX",
                        help="one GPU for serial runs or two distinct GPUs for parallel runs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    gpus = args.gpus
    if len(gpus) > 2 or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        parser.error("--gpus requires one or two distinct, nonnegative CUDA indices")

    try:
        import torch
    except ImportError:
        parser.error("Install CUDA-enabled PyTorch and the experiment requirements first.")
    visible = torch.cuda.device_count()
    if not torch.cuda.is_available() or max(gpus) >= visible:
        parser.error(f"Requested CUDA indices {gpus} with {visible} visible GPUs. "
                     "Check nvidia-smi, the PyTorch CUDA build, and CUDA_VISIBLE_DEVICES.")

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(PROJECT)
    with (output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A runner is already using {output}. Use a different --output-dir.")
        run_experiment(args.mode, gpus, output)


if __name__ == "__main__":
    main()
