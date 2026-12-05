#!/bin/bash
# Agentik-Vergleich Qwen4-35B-A3B gegen Qwen3.8-27B (ai-stack#206): echte Repo-Aufgaben aus
# SWE-bench Verified mit mini-swe-agent, beide Modelle in Q4 und so eingestellt wie der
# LiteLLM-Pool local (KV q8_0, ein Slot, kein Denken, gleiches Sampling).
#
#   swe_lauf.sh probe    die ersten 3 Aufgaben aus instanzen.txt, danach Bewertung
#   swe_lauf.sh haupt    alle 50, in Bloecken zu 10 abwechselnd je Modell, danach Bewertung
#
# Abwechselnde Bloecke halten den Vergleich gepaart, auch wenn die Zeit nicht fuer alle 50
# reicht. Fertige Aufgaben ueberspringt mini-swe-agent; die Aufgaben der Probe zaehlen im
# Hauptlauf mit.
#
# GPU-Tor wie in scripts/ollama/nacht_qwen4.sh: vor jedem Block pruefen, im Lauf jede
# Minute ohne GPU-Auslastung. Schliesst es, wird der Block abgebrochen, die Bench-Instanz
# gestoppt und der Block nach dem Oeffnen wiederholt. Produktions-Ollama ist waehrend des
# Laufs aus und kommt am Ende zurueck (auch bei Abbruch des Skripts, per trap).
#
# Start ohne Fenster per WMI wie in scripts/ollama/README.md, Argument anhaengen.
set -u
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
LAUF=${1:-probe}
case $LAUF in
    probe) N=3;  BLOCK=3  ;;
    haupt) N=50; BLOCK=10 ;;
    *) echo "Lauf probe oder haupt"; exit 2 ;;
esac
OUT=../../results/qwen4_probe/agentik
WOUT=/mnt/d/ai/kv-cache-quantization/results/qwen4_probe/agentik
WDIR=/mnt/d/ai/kv-cache-quantization/scripts/agentik
LOG=$OUT/lauf_${LAUF}_$(date +%Y%m%d_%H%M).log
VON=claude-qwen4-agentik
TOR=(powershell -NoProfile -File D:/ai/CrackAgent/gpu-tor.ps1)
BENCH=../ollama/compose.bench.yml
# Label = Unterverzeichnis; Tags entstehen unten aus den Tags des Nachtlaufs.
declare -A TAGS=([q4]=qwen4-ud:35b-a3b-swe [q38]=qwen3.8:27b-swe)
MODELLE=(q4 q38)

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
tor_offen() { "${TOR[@]}" pruefen -Von "$VON" >/dev/null 2>&1; }
tor_offen_im_lauf() { "${TOR[@]}" pruefen -Von "$VON" -GpuQuelle keine >/dev/null 2>&1; }
images() { docker system df --format '{{.Type}} {{.Size}}' 2>/dev/null | head -1; }

bench_an() {
    curl -s -m 3 http://127.0.0.1:11435/api/version >/dev/null && return 0
    OLLAMA_KV_CACHE_TYPE=q8_0 docker compose -f "$BENCH" up -d >>"$LOG" 2>&1
    for _ in $(seq 1 60); do
        curl -s -m 3 http://127.0.0.1:11435/api/version >/dev/null && break
        sleep 2
    done
    docker exec ollama-bench printenv OLLAMA_KV_CACHE_TYPE | grep -qx q8_0 \
        || { log "FEHLER: Bench-Instanz laeuft nicht mit KV q8_0"; return 1; }
}

warte_tor() {
    until tor_offen; do
        log "Tor zu ($("${TOR[@]}" pruefen -Von "$VON" 2>&1 | tail -1)), Bench-Instanz aus, warte 5 min"
        docker stop ollama-bench >/dev/null 2>&1
        sleep 300
    done
}

# Test-Tags: Kontext 131k fuer beide; Qwen3.8 erbt Sampling und MTP von der Produktion,
# Qwen4 bekommt dasselbe Sampling (zugleich Qwens Empfehlung ohne Denken) und behaelt sein MTP.
tags_anlegen() {
    docker exec ollama-bench sh -c 'printf "FROM qwen3.8:27b-ctx256k\nPARAMETER num_ctx 131072\n" > /tmp/Mf38 && ollama create qwen3.8:27b-swe -f /tmp/Mf38' >>"$LOG" 2>&1
    docker exec ollama-bench sh -c 'printf "FROM qwen4-ud:35b-a3b-q4_K_XL\nPARAMETER num_ctx 131072\nPARAMETER temperature 0.7\nPARAMETER top_p 0.8\nPARAMETER top_k 20\nPARAMETER min_p 0\nPARAMETER presence_penalty 1.5\n" > /tmp/Mf4 && ollama create qwen4-ud:35b-a3b-swe -f /tmp/Mf4' >>"$LOG" 2>&1
    for m in "${MODELLE[@]}"; do
        log "Tag ${TAGS[$m]}: $(docker exec ollama-bench ollama show "${TAGS[$m]}" --parameters 2>&1 | tr -s ' ' | tr '\n' ';')"
    done
}

block() {
    local m=$1 re=$2 tag=${TAGS[$1]}
    while true; do
        warte_tor
        bench_an || return 1
        log "START $m ($tag): $re"
        local t0=$(date +%s)
        # -e statt --: ohne Linux-Shell, sonst wird | im Regex zur Pipe
        wsl.exe -d Ubuntu -e bash "$WDIR/swe_block.sh" "$tag" "$WOUT/$m" "$re" >>"$LOG" 2>&1 &
        local pid=$! abgebrochen=0
        while kill -0 "$pid" 2>/dev/null; do
            sleep 60
            if ! tor_offen_im_lauf; then
                log "Tor im Lauf zu ($("${TOR[@]}" pruefen -Von "$VON" -GpuQuelle keine 2>&1 | tail -1)), breche $m ab"
                wsl.exe -d Ubuntu -- pkill -f mini-extra >/dev/null 2>&1
                kill "$pid" 2>/dev/null
                docker stop ollama-bench >/dev/null 2>&1
                abgebrochen=1
                break
            fi
        done
        wait "$pid" 2>/dev/null
        if [ $abgebrochen -eq 0 ]; then
            log "ENDE $m nach $(( ($(date +%s) - t0) / 60 )) min, Docker-Abbilder: $(images)"
            return 0
        fi
    done
}

aufraeumen() {
    docker compose -f "$BENCH" down >>"$LOG" 2>&1
    docker start ollama-container >>"$LOG" 2>&1
    for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
    log "Produktions-Ollama zurueck: $(docker exec ollama-container ollama list 2>/dev/null | tail -n +2 | wc -l) Modelle"
    "${TOR[@]}" freigeben -Von "$VON" >>"$LOG" 2>&1
}

mapfile -t IDS < <(head -n "$N" "$OUT/instanzen.txt" | tr -d '\r')
log "Lauf $LAUF: ${#IDS[@]} Aufgaben, Bloecke zu $BLOCK, Docker-Abbilder: $(images)"
"${TOR[@]}" reservieren -Von "$VON" -Grund "Agentik-Test Qwen4 vs Qwen3.8 (ai-stack#206)" -Minuten 900 >>"$LOG" 2>&1
trap aufraeumen EXIT
docker stop ollama-container >>"$LOG" 2>&1 && log "Produktions-Ollama gestoppt"
bench_an || exit 1
tags_anlegen
for ((i = 0; i < ${#IDS[@]}; i += BLOCK)); do
    re="^($(IFS='|'; echo "${IDS[*]:i:BLOCK}"))\$"
    for m in "${MODELLE[@]}"; do block "$m" "$re"; done
done
# Produktion zurueck, bevor die Bewertung laeuft: die braucht nur CPU und Docker.
trap - EXIT
aufraeumen
log "Agent fertig, Bewertung beginnt (nur CPU)"
for m in "${MODELLE[@]}"; do
    wsl.exe -d Ubuntu -e bash "$WDIR/swe_eval.sh" "$WOUT/$m" "$LAUF-$m" >>"$LOG" 2>&1
    log "Bewertung $m fertig"
done
log "Lauf $LAUF fertig, Docker-Abbilder: $(images)"
