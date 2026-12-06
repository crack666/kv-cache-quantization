#!/bin/bash
# Agentik-Vergleich Qwen4-35B-A3B gegen Qwen3.8-27B (ai-stack#206): echte Repo-Aufgaben aus
# SWE-bench Verified mit mini-swe-agent, beide Modelle in Q4 und so eingestellt wie der
# LiteLLM-Pool local (KV q8_0, ein Slot, kein Denken, gleiches Sampling).
#
#   swe_lauf.sh probe    die ersten 3 Aufgaben aus instanzen.txt
#   swe_lauf.sh haupt    alle 50, in Bloecken zu 10 abwechselnd je Modell
#   swe_lauf.sh haupt denken    dasselbe mit Denken (Pool agent), eigener Ordner agentik_denken
#   swe_lauf.sh haupt xhigh     Nachtrag: nur Qwen4, Denkstufe xhigh statt high (Label q4x)
#   swe_lauf.sh haupt kontext   Nachtrag: beide mit 262k Kontext, nur die Aufgaben, die im
#                               Lauf mit Denken an der 131k-Decke waren (decke.py; q4k, q38k)
#
# Die drei Modi mit Denken schreiben alle nach agentik_denken, je Label ein Unterordner, run_id
# denken-<label>. swe_kette.sh ruft sie nacheinander auf.
#
# Mit Denken gilt fuer beide Qwens das Preset der Modellkarten (gelesen 06.12.2026): T 1.0,
# top_p 0.95, top_k 20, min_p 0, presence 0, repetition 1.0. Die Denkstufe ist je Karte der
# Standard, Qwen4 high, Qwen3.8 xhigh (swe_denken_<modell>.yaml). Fruehere Denkbloecke bleiben
# im Verlauf (preserve_thinking, Standard beider Karten; Ollama rendert sie, gemessen).
#
# Pausieren: Datei PAUSE im Ausgabeordner anlegen (results/qwen4_probe/agentik bzw.
# agentik_denken). Der Lauf beendet die laufende Aufgabe, holt die Produktions-Ollama zurueck, gibt das GPU-Tor frei, bewertet
# das Fertige und endet. Fortsetzen: denselben Befehl noch einmal starten; die Pause-Datei
# wird dabei entfernt. Fertige Aufgaben stehen in preds.json und werden uebersprungen
# (status.py), die Bewertung ist je Modell inkrementell (run_id agentik-<modell>).
#
# Je Block: erst alle Aufgaben mit Qwen4, dann mit Qwen3.8 (so bleibt jedes Modell im
# Block geladen), dann Bewertung beider. Abwechselnde Bloecke halten den Vergleich gepaart,
# auch wenn der Lauf vor dem Ende pausiert.
#
# Docker-Abbilder (etwa 3,4 GB je Aufgabe, gemessen in der Probe 05.12.2026) bleiben liegen,
# damit Nachtraege sie nicht neu laden (Entscheidung des Menschen im Chat, 06.12.2026: auf D:
# ueber 300 GB frei). Die Docker-Platte liegt auf D: (D:\WSL\DockerDesktopWSL\disk\
# docker_data.vhdx, gemessen 06.12.2026). Erst wenn D: unter MIN_FREI_GB faellt, werden die
# Abbilder des Blocks am Blockende geloescht; dann waechst die vhdx nicht weiter, weil neue
# Abbilder den frei gewordenen Platz darin nutzen (kleiner wird sie dadurch nicht).
#
# GPU-Tor wie in scripts/ollama/nacht_qwen4.sh: vor jeder Aufgabe pruefen, im Lauf jede
# Minute ohne GPU-Auslastung. Schliesst es, wird die Aufgabe abgebrochen (nur sie geht
# verloren), die Bench-Instanz gestoppt und die Aufgabe nach dem Oeffnen wiederholt.
# Produktions-Ollama ist waehrend des Laufs aus und kommt bei Ende, Pause oder Abbruch des
# Skripts zurueck (trap). Nur taskkill /F umgeht den trap; dann von Hand:
#   docker compose -f ../ollama/compose.bench.yml down; docker start ollama-container
#   powershell -NoProfile -File D:/ai/CrackAgent/gpu-tor.ps1 freigeben -Von claude-qwen4-agentik
#
# Start ohne Fenster per WMI wie in scripts/ollama/README.md, Argument anhaengen.
set -u
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
LAUF=${1:-probe}
MODUS=${2:-ohne}
case $LAUF in
    probe) N=3;  BLOCK=3  ;;
    haupt) N=50; BLOCK=10 ;;
    *) echo "Lauf probe oder haupt"; exit 2 ;;
esac
# Ordner, run_id, Labels und Vergleiche je Modus. Labels: q4/q38 nach Karte, q4x Qwen4 mit
# xhigh, q4k/q38k mit 262k. Ein Vergleich ist ein Paar fuer vergleich.py --modelle.
INST=../../results/qwen4_probe/agentik/instanzen.txt
MODELLE=(q4 q38) VERGLEICHE=("q4 q38")
case $MODUS in
    ohne)    ORDNER=agentik;        RUN=agentik; MINUTEN=900  ;;
    denken)  ORDNER=agentik_denken; RUN=denken;  MINUTEN=1440 ;;
    xhigh)   ORDNER=agentik_denken; RUN=denken;  MINUTEN=480
             MODELLE=(q4x) VERGLEICHE=("q4x q4" "q4x q38") ;;
    kontext) ORDNER=agentik_denken; RUN=denken;  MINUTEN=300
             MODELLE=(q4k q38k) VERGLEICHE=("q4k q38k" "q4k q4" "q38k q38")
             INST=../../results/qwen4_probe/agentik_denken/instanzen_kontext.txt ;;
    *) echo "Modus ohne, denken, xhigh oder kontext"; exit 2 ;;
esac
# Unter diesem Wert auf D: werden die Abbilder eines Blocks am Blockende geloescht. Ein
# Block bringt etwa 34 GB neue Abbilder (10 x 3,4 GB); 60 GB lassen einen Block und Reserve.
MIN_FREI_GB=${MIN_FREI_GB:-60}
OUT=../../results/qwen4_probe/$ORDNER
WOUT=/mnt/d/ai/kv-cache-quantization/results/qwen4_probe/$ORDNER
WDIR=/mnt/d/ai/kv-cache-quantization/scripts/agentik
mkdir -p "$OUT"
LOG=$OUT/lauf_${LAUF}_$(date +%Y%m%d_%H%M).log
PAUSE=$OUT/PAUSE
VON=claude-qwen4-agentik
TOR=(powershell -NoProfile -File D:/ai/CrackAgent/gpu-tor.ps1)
BENCH=../ollama/compose.bench.yml
GRENZE=$(awk '/^ *step_limit:/ {print $2}' swe_qwen.yaml)
# Label = Unterverzeichnis; die Tags legt tags_anlegen aus den Tags des Nachtlaufs an.
if [ "$MODUS" = ohne ]; then
    declare -A TAGS=([q4]=qwen4-ud:35b-a3b-swe [q38]=qwen3.8:27b-swe)
else
    declare -A TAGS=([q4]=qwen4-ud:35b-a3b-swe-denken [q38]=qwen3.8:27b-swe-denken
                     [q4x]=qwen4-ud:35b-a3b-swe-denken
                     [q4k]=qwen4-ud:35b-a3b-swe-denken-262k [q38k]=qwen3.8:27b-swe-denken-262k)
    # Denkstufe je Label; q4k/q38k wie q4/q38, nur mit mehr Kontext.
    declare -A CFG=([q4]=swe_denken_q4.yaml [q38]=swe_denken_q38.yaml [q4x]=swe_denken_q4x.yaml
                    [q4k]=swe_denken_q4.yaml [q38k]=swe_denken_q38.yaml)
fi

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
tor_offen() { "${TOR[@]}" pruefen -Von "$VON" >/dev/null 2>&1; }
tor_offen_im_lauf() { "${TOR[@]}" pruefen -Von "$VON" -GpuQuelle keine >/dev/null 2>&1; }
images() { docker system df --format '{{.Type}} {{.Size}}' 2>/dev/null | head -1; }
frei_gb() { df -BG /d | awk 'NR == 2 {print $4 + 0}'; }
pausiert() { [ -f "$PAUSE" ]; }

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
    if [ "$MODUS" != ohne ]; then
        # Preset fuer Denken laut beiden Modellkarten; MTP wie ohne Denken. Kontext 131k,
        # bei den 262k-Labels (q4k, q38k) 262 144 wie im Pool agent.
        local p='PARAMETER temperature 1\nPARAMETER top_p 0.95\nPARAMETER top_k 20\nPARAMETER min_p 0\nPARAMETER presence_penalty 0\nPARAMETER repeat_penalty 1\n'
        local m basis ctx
        for m in "${MODELLE[@]}"; do
            case $m in
                q4*)  basis=qwen4-ud:35b-a3b-q4_K_XL ;;
                q38*) basis=qwen3.8:27b-ctx256k ;;
            esac
            ctx=131072
            [[ $m == *k ]] && ctx=262144
            docker exec ollama-bench sh -c "printf 'FROM $basis\nPARAMETER num_ctx $ctx\n$p' > /tmp/Mf_$m && ollama create ${TAGS[$m]} -f /tmp/Mf_$m" >>"$LOG" 2>&1
            log "Tag ${TAGS[$m]}: $(docker exec ollama-bench ollama show "${TAGS[$m]}" --parameters 2>&1 | tr -s ' ' | tr '\n' ';')"
        done
        return
    fi
    docker exec ollama-bench sh -c 'printf "FROM qwen3.8:27b-ctx256k\nPARAMETER num_ctx 131072\n" > /tmp/Mf38 && ollama create qwen3.8:27b-swe -f /tmp/Mf38' >>"$LOG" 2>&1
    docker exec ollama-bench sh -c 'printf "FROM qwen4-ud:35b-a3b-q4_K_XL\nPARAMETER num_ctx 131072\nPARAMETER temperature 0.7\nPARAMETER top_p 0.8\nPARAMETER top_k 20\nPARAMETER min_p 0\nPARAMETER presence_penalty 1.5\n" > /tmp/Mf4 && ollama create qwen4-ud:35b-a3b-swe -f /tmp/Mf4' >>"$LOG" 2>&1
    for m in "${MODELLE[@]}"; do
        log "Tag ${TAGS[$m]}: $(docker exec ollama-bench ollama show "${TAGS[$m]}" --parameters 2>&1 | tr -s ' ' | tr '\n' ';')"
    done
}

# Eine Aufgabe mit einem Modell. Rueckgabe 0 = erledigt oder uebersprungen, 1 = Fehler.
aufgabe() {
    local m=$1 id=$2 tag=${TAGS[$1]} grund s redo="" cfg=()
    [ "$MODUS" != ohne ] && cfg=(--cfg "${CFG[$m]}")
    grund=$(python status.py "$OUT/$m" "$id" "$GRENZE"); s=$?
    [ $s -eq 0 ] && return 0
    if [ $s -eq 4 ]; then
        redo=--redo-existing
        log "WIEDERHOLE $m $id: $grund"
        # alte Bewertung weg, sonst ueberspringt die Harness die Aufgabe als schon bewertet
        rm -rf "$OUT/$m"/logs/run_evaluation/"$RUN-$m"/*/"$id"
    fi
    while true; do
        warte_tor
        bench_an || return 1
        local t0=$(date +%s)
        # -e statt --: ohne Linux-Shell, sonst wird | oder $ im Regex umgedeutet
        wsl.exe -d Ubuntu -e bash "$WDIR/swe_block.sh" "$tag" "$WOUT/$m" "^${id}\$" $redo "${cfg[@]}" >>"$LOG" 2>&1 &
        local pid=$! abgebrochen=0
        while kill -0 "$pid" 2>/dev/null; do
            sleep 20
            # Zweimal fragen: am 06.12.2026 meldete das Tor einmal "zu" und gleich danach
            # "frei"; der Abbruch kostete die laufende Aufgabe.
            if ! tor_offen_im_lauf && { sleep 5; ! tor_offen_im_lauf; }; then
                log "Tor im Lauf zu ($("${TOR[@]}" pruefen -Von "$VON" -GpuQuelle keine 2>&1 | tail -1)), breche $m $id ab"
                wsl.exe -d Ubuntu -- pkill -f mini-extra >/dev/null 2>&1
                kill "$pid" 2>/dev/null
                wait "$pid" 2>/dev/null
                # Der Aufgaben-Container ueberlebt den Agenten (sleep 2h) und haelt sein Abbild
                # fest, sodass es am Blockende nicht geloescht wird (06.12.2026: django-11292).
                docker ps -q --filter name=minisweagent- | xargs -r docker rm -f >/dev/null 2>&1
                docker stop ollama-bench >/dev/null 2>&1
                abgebrochen=1
                break
            fi
        done
        wait "$pid" 2>/dev/null
        if [ $abgebrochen -eq 0 ]; then
            log "FERTIG $m $id nach $(( ($(date +%s) - t0) / 60 )) min: $(python status.py "$OUT/$m" "$id" "$GRENZE")"
            # Bei 262k zeigen, ob das Modell ganz auf der GPU lag (Qwen4: 31 476 MiB, gemessen)
            [[ $m == *k ]] && log "Geladen: $(docker exec ollama-bench ollama ps 2>&1 | tail -n +2 | tr -s ' ')"
            return 0
        fi
        redo=--redo-existing
    done
}

bewerten() {
    for m in "${MODELLE[@]}"; do
        [ -f "$OUT/$m/preds.json" ] || continue
        wsl.exe -d Ubuntu -e bash "$WDIR/swe_eval.sh" "$WOUT/$m" "$RUN-$m" >>"$LOG" 2>&1
    done
    local v
    for v in "${VERGLEICHE[@]}"; do
        # $v ungequotet: zwei Labels, zwei Argumente
        log "Bewertet: $(python vergleich.py "$OUT" --kurz --run "$RUN" --modelle $v 2>&1 | tr '\n' ' ')"
    done
}

aufraeumen() {
    docker compose -f "$BENCH" down >>"$LOG" 2>&1
    docker start ollama-container >>"$LOG" 2>&1
    for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
    log "Produktions-Ollama zurueck: $(docker exec ollama-container ollama list 2>/dev/null | tail -n +2 | wc -l) Modelle"
    "${TOR[@]}" freigeben -Von "$VON" >>"$LOG" 2>&1
}

if [ "$MODUS" = kontext ]; then
    # Aufgabenliste aus dem Lauf mit Denken; bei jedem Start neu, also nach dessen Ende starten
    python decke.py "$OUT" --modelle q4 q38 > "$INST" || exit 1
    log "Aufgaben an der 131k-Decke: $(tr '\n' ' ' < "$INST")"
    [ -s "$INST" ] || { log "Keine Aufgabe an der Decke, nichts zu tun"; exit 0; }
fi
mapfile -t IDS < <(head -n "$N" "$INST" | tr -d '\r')
[ -f "$PAUSE" ] && { rm -f "$PAUSE"; log "Pause-Datei entfernt, setze fort"; }
log "Lauf $LAUF, $MODUS Denken: ${#IDS[@]} Aufgaben, Bloecke zu $BLOCK, Schrittgrenze $GRENZE, Stand: $(python status.py --stand "$OUT" | tr '\n' ' ')"
"${TOR[@]}" reservieren -Von "$VON" -Grund "Agentik-Test Qwen4 vs Qwen3.8, $MODUS Denken (ai-stack#206)" -Minuten "$MINUTEN" >>"$LOG" 2>&1
trap aufraeumen EXIT
docker stop ollama-container >>"$LOG" 2>&1 && log "Produktions-Ollama gestoppt"
bench_an || exit 1
tags_anlegen
for ((i = 0; i < ${#IDS[@]}; i += BLOCK)); do
    blk=("${IDS[@]:i:BLOCK}")
    for m in "${MODELLE[@]}"; do
        for id in "${blk[@]}"; do
            pausiert && break 3
            aufgabe "$m" "$id" || exit 1
        done
    done
    bewerten
    frei=$(frei_gb)
    if [ "${frei:-0}" -lt "$MIN_FREI_GB" ]; then
        for id in "${blk[@]}"; do
            img=${id//__/_1776_}
            docker rmi "swebench/sweb.eval.x86_64.${img,,}:latest" >/dev/null 2>&1
        done
        log "Block $((i / BLOCK + 1)) fertig, D: nur $frei GB frei (< $MIN_FREI_GB), Abbilder geloescht, Docker: $(images)"
    else
        log "Block $((i / BLOCK + 1)) fertig, Abbilder bleiben (D: $frei GB frei), Docker: $(images)"
    fi
done
trap - EXIT
aufraeumen
if pausiert; then
    bewerten
    log "PAUSIERT. Fortsetzen mit: bash swe_lauf.sh $LAUF $MODUS"
else
    log "Lauf $LAUF $MODUS fertig. $(python status.py --stand "$OUT" | tr '\n' ' ')"
fi
