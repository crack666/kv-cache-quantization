#!/bin/bash
# Nachtlauf Qwen3.8 gegen Qwen4 (ai-stack#206): Langkontext plus Standard-Benchmarks
# je Konfiguration, ein Ergebnis-JSON je Konfiguration (Schema 2.1).
#
#   1. qwen4-ud:35b-a3b-q4_K_XL, KV q8_0  (so wuerde es in Produktion laufen)
#   2. qwen3.8:27b,              KV q8_0  (heutige Produktion), nur Benchmarks; Durchsatz
#      bis 131k liegt vor (FINDINGS). Bis 05.12.2026 stand hier, 262k passe nicht in 32 GB
#      (29,4 GB bei 131k plus 4,3 GB KV). Falsch: 29,4 GB war die ganze Karte samt Desktop,
#      Ollama selbst belegt 23,1 GB bei 131k, also etwa 27,5 GB bei 262k. Produktion laeuft
#      so (qwen3.8:27b-ctx256k). Die 262k-Messung fuer Qwen3.8 ist am 08.12.2026 einzeln
#      nachgeholt (raw/*q38-262k*, kv-cache-quantization#3): 29 530 MiB, 2 GiB ueber der
#      Hochrechnung. Bis dahin stand hier: "Die 262k-Messung fuer Qwen3.8 fehlt deshalb noch."
#   3. qwen4-ud:35b-a3b-q4_K_XL, KV f16   (zeigt sich die KLD von 0,015 in Aufgaben?)
#   4. AIME25 mit Denken fuer 1 und 2, falls bis ENDE_UHR Zeit bleibt
#
# GPU-Tor: vor jedem Schritt pruefen; ein Waechter fragt im Lauf jede Minute. Schliesst
# das Tor (Spiel im Vordergrund, fremde Reservierung), wird der Schritt abgebrochen, die
# Bench-Instanz gestoppt (gibt den VRAM frei) und der Schritt nach Oeffnen wiederholt.
# Der Waechter fragt mit -GpuQuelle keine: Die Auslastung im Lauf ist die eigene, und das
# Tor kann sie nicht von fremder unterscheiden (gpu-tor.ps1, "pruefen gehoert VOR den
# Start"). Bis 04.12.2026 fragte er mit Auslastung; der erste Lauf brach so jeden Warmup
# nach etwa 70 s ab und startete ihn neu, 67-mal in 81 Minuten ohne ein Ergebnis.
# Produktions-Ollama ist waehrend des Laufs aus und kommt am Ende zurueck.
#
# Start ohne Fenster (endet nicht mit der Sitzung), siehe README.
set -u
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
export LM_EVAL_CMD="wsl.exe -d Ubuntu -- /home/crack/.venvs/kvq/bin/lm_eval"
OUT=../../results/qwen4_probe/raw
LOG=$OUT/nacht_$(date +%Y%m%d_%H%M).log
VON=claude-qwen4-bench
ENDE_UHR=${ENDE_UHR:-0730}   # danach keine neuen Schritte mehr
NUR=${NUR:-}                 # z. B. NUR="q38-q8 q4-f16": nur diese Schritte (Neustart nach Pause)
TOR=(powershell -NoProfile -File D:/ai/CrackAgent/gpu-tor.ps1)
Q4=qwen4-ud:35b-a3b-q4_K_XL
Q38=qwen3.8:27b
EVALS=(ifeval mmlu_pro:40 global_mmlu_de_gen:285 mgsm_native_cot_de bbh_cot_zeroshot:20)

# Frist fuer neue Schritte: ENDE_UHR am naechsten Morgen (bei Start vor 12 Uhr: heute).
TAG=$([ "$(date +%-H)" -ge 12 ] && echo tomorrow || echo today)
FRIST=$(date -d "$TAG ${ENDE_UHR:0:2}:${ENDE_UHR:2:2}" +%s)

# Direkt in die Datei: Unter conhost --headless scheitert tee an der Konsole und schreibt
# dann auch die Datei nicht (gemessen 04.12.2026, die Zeilen fehlten im ersten Lauf).
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
tor_offen() { "${TOR[@]}" pruefen -Von "$VON" >/dev/null 2>&1; }
tor_offen_im_lauf() { "${TOR[@]}" pruefen -Von "$VON" -GpuQuelle keine >/dev/null 2>&1; }
spaet() { [ "$(date +%s)" -ge "$FRIST" ]; }

warte_tor() {
    until tor_offen; do
        log "Tor zu ($("${TOR[@]}" pruefen -Von "$VON" 2>&1 | tail -1)), Bench-Instanz aus, warte 5 min"
        docker stop ollama-bench >/dev/null 2>&1
        sleep 300
    done
}

bench_mit_kv() {
    OLLAMA_KV_CACHE_TYPE=$1 docker compose -f compose.bench.yml up -d >>"$LOG" 2>&1
    for _ in $(seq 1 60); do
        curl -s -m 3 http://127.0.0.1:11435/api/version >/dev/null && break
        sleep 2
    done
    docker exec ollama-bench printenv OLLAMA_KV_CACHE_TYPE | grep -qx "$1" \
        || { log "FEHLER: Bench-Instanz laeuft nicht mit KV $1"; return 1; }
}

# Ein Schritt = ein bench_ollama-Aufruf. Laeuft im Hintergrund, der Waechter bricht ihn
# bei geschlossenem Tor ab; dann wird er wiederholt.
schritt() {
    local name=$1 kv=$2; shift 2
    if [ -n "$NUR" ] && [[ " $NUR " != *" $name "* ]]; then
        log "SKIP $name: nicht in NUR"
        return 0
    fi
    while true; do
        spaet && { log "SKIP $name: nach $ENDE_UHR"; return 0; }
        warte_tor
        bench_mit_kv "$kv" || return 1
        log "START $name (KV $kv): $*"
        python bench_ollama.py --kv-cache-type "$kv" --output-dir "$OUT" --container ollama-bench \
            --tag "nacht-$name" "$@" >>"$LOG" 2>&1 &
        local pid=$! abgebrochen=0
        while kill -0 "$pid" 2>/dev/null; do
            sleep 60
            if ! tor_offen_im_lauf; then
                log "Tor im Lauf zu ($("${TOR[@]}" pruefen -Von "$VON" -GpuQuelle keine 2>&1 | tail -1)), breche $name ab"
                # MSYS_NO_PATHCONV=1 ist gesetzt, also einfache Schraegstriche
                taskkill /PID "$(cat /proc/$pid/winpid 2>/dev/null)" /T /F >/dev/null 2>&1
                kill "$pid" 2>/dev/null
                wsl.exe -d Ubuntu -- pkill -f lm_eval >/dev/null 2>&1
                docker stop ollama-bench >/dev/null 2>&1
                abgebrochen=1
                break
            fi
        done
        wait "$pid" 2>/dev/null
        [ $abgebrochen -eq 0 ] && { log "ENDE $name"; return 0; }
    done
}

log "Nachtlauf beginnt, Ende fuer neue Schritte $ENDE_UHR${NUR:+, nur: $NUR}"
"${TOR[@]}" reservieren -Von "$VON" -Grund "Nachtlauf Qwen3.8 vs Qwen4 (ai-stack#206)" -Minuten 840 >>"$LOG" 2>&1
docker stop ollama-container >>"$LOG" 2>&1 && log "Produktions-Ollama gestoppt"

schritt q4-q8  q8_0 --model "$Q4"  --contexts 262144 --decode-tokens 256 --warmup-runs 1 --measure-runs 2 \
    --evals "${EVALS[@]}" --eval-think off --eval-ctx 32768 --eval-max-tokens 4096
schritt q38-q8 q8_0 --model "$Q38" \
    --evals "${EVALS[@]}" --eval-think off --eval-ctx 32768 --eval-max-tokens 4096
schritt q4-f16 f16  --model "$Q4"  --contexts 131072 262144 --decode-tokens 256 --warmup-runs 1 --measure-runs 2 \
    --evals "${EVALS[@]}" --eval-think off --eval-ctx 32768 --eval-max-tokens 4096
schritt q4-q8-aime  q8_0 --model "$Q4"  --evals aime25 --eval-think on --eval-ctx 40960 --eval-max-tokens 32768
schritt q38-q8-aime q8_0 --model "$Q38" --evals aime25 --eval-think on --eval-ctx 40960 --eval-max-tokens 32768

docker compose -f compose.bench.yml down >>"$LOG" 2>&1
docker start ollama-container >>"$LOG" 2>&1
for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
n=$(docker exec ollama-container ollama list 2>/dev/null | tail -n +2 | wc -l)
log "Produktions-Ollama zurueck, $n Modelle in ollama list"
"${TOR[@]}" freigeben -Von "$VON" >>"$LOG" 2>&1
log "Nachtlauf fertig"
