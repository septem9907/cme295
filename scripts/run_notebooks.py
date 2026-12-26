"""Run notebooks from top to bottom and report errors and timings.

uv run python scripts/run_notebooks.py                      run every notebook
uv run python scripts/run_notebooks.py notebooks/01*/*.ipynb   run some of them
uv run python scripts/run_notebooks.py --write ...          also save the new outputs
"""

import argparse
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]


def run_notebook(path: Path, threads: int, write: bool, timeout: int = 900) -> dict:
    """Execute one notebook in a fresh kernel."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=timeout, kernel_name="python3", record_timing=True,
                            extra_arguments=["--IPKernelApp.log_level=40"],  # errors only
                            resources={"metadata": {"path": str(path.parent)}})
    started, error = time.time(), None
    try:
        client.execute()
    except CellExecutionError as failure:
        error = str(failure)[-2500:]
    seconds = time.time() - started

    slowest = []
    for index, cell in enumerate(notebook.cells):
        timing = cell.metadata.pop("execution", {})
        if "iopub.status.busy" in timing and "iopub.status.idle" in timing:
            begin, end = (_seconds(timing[f"iopub.status.{k}"]) for k in ("busy", "idle"))
            slowest.append((round(end - begin, 1), index))
    if write and error is None:
        nbformat.write(notebook, path)
    memory_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    return {"path": path, "seconds": seconds, "error": error, "memory_gb": memory_gb,
            "slowest": sorted(slowest, reverse=True)[:4]}


def _seconds(stamp) -> float:
    from datetime import datetime

    return (stamp if isinstance(stamp, datetime) else datetime.fromisoformat(stamp)).timestamp()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="notebooks (default: all)")
    parser.add_argument("--jobs", type=int, default=3, help="notebooks to run at once (default 3)")
    parser.add_argument("--write", action="store_true", help="save the outputs into the notebooks")
    args = parser.parse_args()

    paths = [p.resolve() for p in args.paths] or sorted((ROOT / "notebooks").rglob("[0-9]*.ipynb"))
    threads = max(1, (os.cpu_count() or 4) // args.jobs)
    failures = 0
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as pool:
        for job in as_completed([pool.submit(run_notebook, p, threads, args.write) for p in paths]):
            result = job.result()
            failures += result["error"] is not None
            status = "FAILED" if result["error"] else "ok"
            print(f"{status:6} {result['seconds']:6.0f}s {result['memory_gb']:4.1f} GB  {result['path'].name}", flush=True)
            if result["error"]:
                print(result["error"], flush=True)
    print(f"{len(paths) - failures} of {len(paths)} notebooks ran without errors")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
