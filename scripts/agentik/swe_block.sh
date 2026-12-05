#!/bin/bash
# Laeuft in WSL: ein Block SWE-bench-Aufgaben mit mini-swe-agent gegen die Bench-Instanz.
#   swe_block.sh <ollama-tag> <ausgabeverzeichnis> <regex der instance_ids>
# Fertige Aufgaben (Eintrag in preds.json) ueberspringt mini-swe-agent; ein abgebrochener
# Block laesst sich also einfach noch einmal starten.
set -u
TAG=$1 OUT=$2 RE=$3
export MSWEA_COST_TRACKING=ignore_errors
cd "$(dirname "$0")"
exec ~/.venvs/swe/bin/mini-extra swebench --subset verified --split test \
    --filter "$RE" -m "ollama_chat/$TAG" \
    -c swebench.yaml -c "$PWD/swe_qwen.yaml" -o "$OUT" -w 1
