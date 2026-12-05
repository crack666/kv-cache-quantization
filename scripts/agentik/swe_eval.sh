#!/bin/bash
# Laeuft in WSL: bewertet die Patches eines Modells mit der offiziellen SWE-bench-Harness
# (Tests der Aufgabe im Docker-Abbild, nur CPU).
#   swe_eval.sh <ausgabeverzeichnis> <run_id>
set -u
OUT=$1 RUN=$2
cd "$OUT"
~/.venvs/swe/bin/python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Verified --split test \
    --predictions_path preds.json --max_workers 4 --run_id "$RUN" --cache_level instance
