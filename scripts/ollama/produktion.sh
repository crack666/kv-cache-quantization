# Produktion fuer einen Messlauf vom VRAM nehmen und danach zurueckholen.
# Wird eingebunden (source) von nacht_qwen4.sh und ../agentik/swe_lauf.sh, die log() und LOG
# mitbringen.
#
# Seit 23.12.2026 laeuft die Produktion auf llama-server (Port 8095, ai-stack#278);
# ollama-container ist gestoppt und nur noch der Rueckweg. Bis dahin stoppten und starteten die
# Skripte ollama-container bedingungslos: Der Lauf haette sich die Karte mit den geladenen
# Modellen von llama-server geteilt und am Ende die alte Produktion daneben gestartet.
LLAMA_SERVER=${LLAMA_SERVER:-http://127.0.0.1:8095}
OLLAMA_LIEF=0

produktion_aus() {
    if docker ps --format '{{.Names}}' | grep -qx ollama-container; then
        OLLAMA_LIEF=1
        docker stop ollama-container >>"$LOG" 2>&1 && log "Produktions-Ollama gestoppt"
    fi
    # Der Router bleibt an und laedt bei der naechsten Anfrage neu; solange die eigene
    # Reservierung steht, haelt das GPU-Tor in LiteLLM Chat-Anfragen ab (Embeddings nicht).
    local id
    while read -r id; do
        [ -n "$id" ] || continue
        if curl -sf -m 60 -X POST "$LLAMA_SERVER/models/unload" -H 'Content-Type: application/json' \
            -d "{\"model\": \"$id\"}" >>"$LOG" 2>&1; then
            log "llama-server: $id entladen"
        else
            log "WARNUNG: llama-server hat $id nicht entladen"
        fi
    done < <(curl -s -m 5 "$LLAMA_SERVER/v1/models" | python -c '
import json, sys
try:
    modelle = json.load(sys.stdin)["data"]
except (ValueError, KeyError):
    modelle = []   # llama-server laeuft nicht
for m in modelle:
    if (m.get("status") or {}).get("value") != "unloaded":
        print(m["id"])' | tr -d '\r')
}

produktion_an() {
    if [ "$OLLAMA_LIEF" -ne 1 ]; then
        log "ollama-container lief vor dem Lauf nicht und bleibt aus"
        return 0
    fi
    docker start ollama-container >>"$LOG" 2>&1
    for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
    log "Produktions-Ollama zurueck: $(docker exec ollama-container ollama list 2>/dev/null | tail -n +2 | wc -l) Modelle"
}
