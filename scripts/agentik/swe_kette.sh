#!/bin/bash
# Kette fuer ai-stack#206: die Laeufe mit Denken nacheinander, ohne dass jemand dazwischen
# starten muss (Entscheidung des Menschen im Chat, 06.12.2026).
#
#   swe_kette.sh                 denken, dann xhigh, dann kontext
#   swe_kette.sh xhigh kontext   nur diese Schritte
#
#   denken   beide Modelle mit Denken nach Karte, alle 50 Aufgaben (q4, q38)
#   xhigh    Qwen4 mit Denkstufe xhigh, alle 50 Aufgaben (q4x)
#   kontext  beide Modelle mit 262k auf den Aufgaben an der 131k-Decke (q4k, q38k, decke.py)
#
# Alle Schritte schreiben nach results/qwen4_probe/agentik_denken. Pausieren wie bei
# swe_lauf.sh: Datei PAUSE dort anlegen. Der laufende Schritt endet sauber, die Kette
# danach auch. Fortsetzen: die Kette noch einmal starten; fertige Aufgaben ueberspringt
# swe_lauf.sh, ein schon fertiger Schritt kostet nur ein paar Minuten.
#
# Start ohne Fenster per WMI wie in scripts/ollama/README.md, mit swe_kette.sh statt
# swe_lauf.sh.
set -u
cd "$(dirname "$0")"
PAUSE=../../results/qwen4_probe/agentik_denken/PAUSE
SCHRITTE=("$@")
[ ${#SCHRITTE[@]} -eq 0 ] && SCHRITTE=(denken xhigh kontext)
for s in "${SCHRITTE[@]}"; do
    case $s in
        denken|xhigh|kontext) ;;
        *) echo "Schritt denken, xhigh oder kontext, nicht $s"; exit 2 ;;
    esac
done
for s in "${SCHRITTE[@]}"; do
    bash swe_lauf.sh haupt "$s" || exit 1
    [ -f "$PAUSE" ] && exit 0
done
