"""Run the coverage analyses in a disposable copy of the frozen data."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STAGES = (
    "audit.py",
    "robust.py",
    "intervals.py",
    "extend.py",
    "revision/mmlu_detect.py",
    "revision/rematch_analyze.py",
    "wild.py",
)


def reproduce(quick: bool) -> Path:
    """Keep the checkout immutable and publish each run in its own directory."""
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="audit-" if quick else "full-", dir=build))
    print(f"Results directory: {work}", flush=True)
    shutil.copytree(
        ROOT / "evaluation",
        work,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.log", "*.csv"),
    )
    for stage in STAGES[:1] if quick else STAGES:
        print(f"Running {stage}", flush=True)
        with (work / Path(stage).with_suffix(".log")).open("w") as log:
            subprocess.run(
                [sys.executable, "-B", stage], cwd=work, stdout=log, check=True
            )
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Compute primary estimates only"
    )
    reproduce(parser.parse_args().quick)
