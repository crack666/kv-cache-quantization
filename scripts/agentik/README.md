# Agentik-Test: SWE-bench Verified mit mini-swe-agent

Vergleicht Qwen4-35B-A3B mit Qwen3.8-27B dort, wo der Hersteller den Vorsprung angibt:
Coding mit Werkzeugen in echten Repositories (ai-stack#206, FINDINGS § 5.1). Beide
Modelle laufen in Q4 und so eingestellt wie der LiteLLM-Pool `local`:

- KV-Cache q8_0, ein Slot
- kein Denken
- gleiches Sampling: T 0.7, top_p 0.8, top_k 20, presence 1.5

Bewertet wird gepaart auf denselben Aufgaben.

## Bestandteile

| Datei | Zweck |
|---|---|
| `instanzen.py` | feste Stichprobe aus den 500 Aufgaben (Seed 42) → `results/qwen4_probe/agentik/instanzen.txt` |
| `swe_qwen.yaml` | Ergänzung zur `swebench.yaml` von mini-swe-agent: Ollama-Endpunkt, `think: false`, 250 Schritte |
| `swe_block.sh` | WSL: Aufgaben für ein Modell, auf Wunsch neu (`--redo-existing`) |
| `swe_eval.sh` | WSL: offizielle SWE-bench-Bewertung (nur CPU), inkrementell je run_id |
| `status.py` | je Aufgabe: fertig, neu oder wiederholen; `--stand` zeigt den Fortschritt |
| `vergleich.py` | gepaarter Vergleich der Bewertungen, exakter McNemar-Test |
| `auswertung.py` | Zeit, Schritte, Abbruchart und Schwierigkeit je Modell; `--export` schreibt `aufgaben.json` |
| `swe_lauf.sh` | Ablauf: Bench-Instanz, Test-Tags, GPU-Tor, Blöcke im Wechsel, Bewertung, Pause |

**Umgebung:** venv `~/.venvs/swe` in WSL mit mini-swe-agent 2.4.6, swebench 5.0.2 und
litellm 1.112.2, angelegt 05.12.2026. Die Docker-Abbilder der Aufgaben
(`swebench/sweb.eval.x86_64.<id>`) zieht mini-swe-agent bei Bedarf. Sie liegen im
Docker-Desktop-Datenordner auf `D:\WSL\DockerDesktopWSL`.

**Test-Tags:** Sie legt `swe_lauf.sh` in der Bench-Instanz an, im gemeinsamen
Modellverzeichnis:
- `qwen3.8:27b-swe` erbt alles von `qwen3.8:27b-ctx256k`, nur `num_ctx` ist 131072.
- `qwen4-ud:35b-a3b-swe` bekommt dasselbe Sampling, `num_ctx` 131072 und behält sein
  MTP mit 4 Entwürfen.

## Start

```bash
python instanzen.py --n 50 --out ../../results/qwen4_probe/agentik/instanzen.txt   # einmal, in ~/.venvs/swe
bash swe_lauf.sh probe    # 3 Aufgaben je Modell, misst Dauer und Abbildgröße
bash swe_lauf.sh haupt    # alle 50, Blöcke zu 10, abwechselnd je Modell
```

Der Hauptlauf startet ohne Fenster per WMI wie in `scripts/ollama/README.md`, mit
`swe_lauf.sh haupt` als Befehl.

Pro Block von 10 Aufgaben läuft erst Qwen4 alle zehn, dann Qwen3.8 dieselben zehn. Danach
werden beide bewertet und die Docker-Abbilder des Blocks gelöscht. Jedes Abbild hat in der
Probe etwa 3,4 GB eigenen Anteil gebraucht. Auf der Platte liegt so nie mehr als ein Block,
also etwa 35 GB.

## Pausieren und Fortsetzen

**Pausieren:**

```powershell
New-Item D:\ai\kv-cache-quantization\results\qwen4_probe\agentik\PAUSE
```

Der Lauf beendet die laufende Aufgabe. Dann holt er die Produktions-Ollama zurück, gibt das
GPU-Tor frei, bewertet das Fertige und endet. Im Log steht danach `PAUSIERT`.

**Fortsetzen:** denselben Befehl noch einmal starten. Dabei verschwindet die Pause-Datei.

**Warum nichts verloren geht:**
- Fertige Aufgaben stehen in `preds.json` und werden übersprungen.
- `status.py` lässt eine Aufgabe neu laufen, wenn
  - sie an der Infrastruktur gescheitert ist (Verbindung, Timeout, Ollama weg),
  - oder sie mit einer kleineren Schrittgrenze an die Grenze lief, zum Beispiel die
    Probe mit 100 Schritten.

  Ihre alte Bewertung wird dann gelöscht.
- Die Bewertung läuft je Modell unter einer festen run_id (`agentik-q4`, `agentik-q38`). Die
  Harness überspringt, was schon bewertet ist.

**Wenn das GPU-Tor schließt** (zum Beispiel wegen eines Spiels): Der Lauf bricht innerhalb
von 25 Sekunden ab. Er fragt dafür zweimal im Abstand von 5 Sekunden, weil das Tor am
06.12.2026 einmal kurz „zu“ meldete. Er entfernt auch den Aufgaben-Container, der sonst
zwei Stunden weiterläuft und das Löschen seines Abbilds verhindert. Nur die laufende
Aufgabe geht dabei verloren, sie wird nach dem Öffnen wiederholt.

**Nur `taskkill /F` umgeht das Aufräumen.** Dann von Hand nacharbeiten:

```powershell
docker compose -f D:\ai\kv-cache-quantization\scripts\ollama\compose.bench.yml down
```

```powershell
docker start ollama-container
```

```powershell
powershell -NoProfile -File D:\ai\CrackAgent\gpu-tor.ps1 freigeben -Von claude-qwen4-agentik
```

**Stand und Vergleich abfragen:**

```bash
python status.py --stand ../../results/qwen4_probe/agentik
python vergleich.py ../../results/qwen4_probe/agentik
python auswertung.py ../../results/qwen4_probe/agentik --export   # in ~/.venvs/swe, braucht die Trajektorien
```

## Ergebnisse

`results/qwen4_probe/agentik/<q4|q38>/`:

| Datei | Inhalt | Im Repo |
|---|---|---|
| `preds.json` | die Patches | ja |
| `bericht_<run_id>.json` | Bericht der Bewertung, umbenannt, weil der Doppelpunkt im Tag auf NTFS nicht geht | ja |
| `aufgaben.json` | Exit-Status, Schritte, Dauer, Modellzeit, Token, gelöst je Aufgabe | ja |
| `exit_statuses_*.yaml` | Exit-Status, eine Datei je Aufruf von mini-swe-agent | nein, steht in `aufgaben.json` |
| `<instance_id>/` | Trajektorien | nein, gitignored |
| `logs/` | Logs der Bewertung | nein, gitignored |

Das Lauf-Log liegt unter `results/qwen4_probe/agentik/lauf_<probe|haupt>_<Zeit>.log`.
