# Reproducing Dual-Certificate Verification for Integer SSE Image-Patch Assignment

Run the verification commands in a Linux checkout with Python 3.10 or later. They use the release inputs.

## Setup

From the repository root, create an environment and install the verification dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/configs/requirements-verification.txt
```

Download the ZIP files from [the release](https://github.com/Hqa77880011/dualmatch-sivp/releases/tag/reproduction-v1) into a directory named downloads. The installer verifies each ZIP and the SHA-256 of every member, then restores it at the path expected by the experiment code.

| Asset | Entries | Download size |
| --- | ---: | ---: |
| [reproduction-data](https://github.com/Hqa77880011/dualmatch-sivp/releases/download/reproduction-v1/dualmatch-sivp-reproduction-data.zip) | 30 | 2.89 MiB |

```sh
mkdir -p downloads
gh release download reproduction-v1 -R Hqa77880011/dualmatch-sivp --pattern '*.zip' --dir downloads
python experiments/tools/install_assets.py downloads
```

## Verification

Verify the recorded optimized Full SSE comparison, integer equality and paired timing summaries. A generated patch case exercises assignment and certificate verification.

```sh
cd experiments
mkdir -p .replay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/optimized-full-sse/verify_logs.py
python code/DualMatch/run.py --synthetic --max-cases 1 --patch-counts 16 --seeds 29 --output .replay/assignment
```

## Running the study

The benchmarks directory contains the optimized baseline and independent native checker. The code directory provides assignment, while plans and provenance identify the panels. Pass published patch strips or stereo images to the matching runner and use a C++17 compiler for native comparisons.

The [configuration index](../experiments/configs/README.md) lists the bundled protocols, seeds and dependency files. The [paper](../paper/main.pdf) specifies the reported comparison and measurement conditions.

## Data and backbone sources

- [HPatches](https://github.com/hpatches/hpatches-dataset)
- [Middlebury Stereo](https://vision.middlebury.edu/stereo/data/)
