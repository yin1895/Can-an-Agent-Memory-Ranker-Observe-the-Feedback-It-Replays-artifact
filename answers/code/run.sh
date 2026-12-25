#!/usr/bin/env bash
# Run from a fresh, separate working directory containing the audit code and transfer/ files.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=none
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=3 PYTHONUTF8=1
python prepare.py
python transfer/fetch.py
python transfer/encode.py
python loco.py
for i in 0 1 2 3 4 5; do python loco.py "$i" 6 4; done
for i in 0 1 2 3; do python repeat.py "$i" 4 4; done
for i in 0 1 2 3 4 5 6 7; do python cold.py "$i" 8 4; done
for i in 0 1 2 3 4 5 6 7 8 9; do python reward.py "$i"; done
for i in 0 1 2 3 4 5 6 7 8 9; do python matched.py "$i"; done
python summarize.py
python witness.py
