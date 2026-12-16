# Calibration provenance and conformal prediction

How does training on calibration answers affect prediction sets? This project holds the fine-tuned model and test questions fixed, then changes which examples determine the conformal threshold.

## Quick start

From the repository root on macOS or Linux, create a Python environment and run the primary analysis. Python 3.9 was used for the recorded evaluation.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements.txt
python reproduce.py --quick
```

The analysis uses saved predictions from [48 checkpoints](evaluation/snapshot.txt). After installing dependencies, you can run it offline on a CPU. Each invocation prints a fresh output directory under `build/`.

## Expected results

For Qwen2.5-1.5B-Instruct on MMLU after two epochs of answer-letter supervision, the target is 90% coverage. The last line of `audit.log` gives mean test coverage over three seeds, in the order shown below.

| Calibration rows used for fine-tuning | Test coverage |
| ---: | ---: |
| 0% | 90.0% |
| 10% | 89.1% |
| 30% | 86.6% |
| 50% | 81.1% |
| 75% | 72.3% |
| 100% | 59.1% |

In `audit.csv`, `covE` and `covU` are test coverage percentages using exposed and reserved calibration rows. The `did` column subtracts the pre-intervention coverage gap from the post-intervention gap, in percentage points. The primary analysis uses the 901st smallest score for 1,000 calibration rows.

## Full evaluation

```sh
python reproduce.py
```

| Output | Contents |
| --- | --- |
| `audit.csv`, `audit.log` | Per-checkpoint estimates, bootstrap summaries and partial overlap |
| `robust.log` | Alternative coverage targets and cumulative scores |
| `intervals.csv`, `intervals.pdf` | Paired bootstrap intervals |
| `groups.csv`, `mmlu_q15.csv`, `medmcqa_q15.csv` | Confidence groups and subject-level results |
| `tr.csv`, `cross.csv` | Calibration transfer within and across model families |
| `revision/mmlu_detect.log`, `revision/rematch_analyze.log`, `wild.log` | Membership detection and historical overlap analyses |

## Project layout

- [reproduce.py](reproduce.py) runs the analyses in a separate working directory.
- [evaluation/](evaluation/) contains the CPU analysis code, frozen model outputs and split metadata. Preserve the order of the checkpoint manifest when reproducing the reported aggregates.
- [astar/realdose/](astar/realdose/) and [astar/breadth/](astar/breadth/) contain the original fine-tuning and scoring scripts. These use `astar/` as their working directory and require [GPU dependencies](astar/requirements-gpu.txt), model access and external datasets.

The CPU workflow starts from saved predictions. Training, corpus searches and hidden-state extraction are separate experiments. Seed counts vary by setting, and checkpoints from the same training trajectory share data.
