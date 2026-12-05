#!/bin/bash
# Laeuft in WSL: bewertet die Patches eines Modells mit der offiziellen SWE-bench-Harness
# (Tests der Aufgabe im Docker-Abbild, nur CPU).
# swebench 5 braucht den Datensatz unter SWE-bench/ (mit Feldern image, eval_script,
# log_parser); princeton-nlp/ hat sie nicht (KeyError 'image'). Die Abbilder sind dieselben,
# die mini-swe-agent schon gezogen hat. Bereits bewertete Aufgaben ueberspringt die Harness
# je run_id, die Bewertung ist also inkrementell.
#   swe_eval.sh <ausgabeverzeichnis> <run_id>
set -u
OUT=$1 RUN=$2
cd "$OUT"
~/.venvs/swe/bin/python -m swebench.harness.run_evaluation \
    --dataset_name SWE-bench/SWE-bench_Verified --split test \
    --predictions_path preds.json --max_workers 4 --run_id "$RUN"
# Der Bericht heisst <modell>.<run_id>.json, mit Doppelpunkt aus dem Ollama-Tag; den
# vertraegt NTFS nicht (WSL schreibt ein Ersatzzeichen, Git unter Windows scheitert daran).
for f in ./*."$RUN".json; do [ -e "$f" ] && mv -f "$f" "bericht_$RUN.json"; done
