#!/bin/bash
# Laeuft in WSL: SWE-bench-Aufgaben mit mini-swe-agent gegen die Bench-Instanz.
#   swe_block.sh <ollama-tag> <ausgabeverzeichnis> <regex der instance_ids> [--redo-existing] [--cfg <datei>]
# Fertige Aufgaben (Eintrag in preds.json) ueberspringt mini-swe-agent; mit --redo-existing
# laeuft die Aufgabe trotzdem neu (swe_lauf.sh entscheidet das per status.py).
# --cfg laedt eine weitere Konfiguration aus diesem Ordner nach swe_qwen.yaml, etwa
# swe_denken_q4.yaml fuer den Lauf mit Denken.
set -u
TAG=$1 OUT=$2 RE=$3
shift 3
cd "$(dirname "$0")"
REDO=() CFG=()
while [ $# -gt 0 ]; do
    case $1 in
        --redo-existing) REDO=(--redo-existing) ;;
        --cfg) CFG=(-c "$PWD/$2"); shift ;;
        *) echo "unbekanntes Argument: $1" >&2; exit 2 ;;
    esac
    shift
done
export MSWEA_COST_TRACKING=ignore_errors
exec ~/.venvs/swe/bin/mini-extra swebench --subset verified --split test \
    --filter "$RE" -m "ollama_chat/$TAG" \
    -c swebench.yaml -c "$PWD/swe_qwen.yaml" "${CFG[@]}" -o "$OUT" -w 1 "${REDO[@]}"
