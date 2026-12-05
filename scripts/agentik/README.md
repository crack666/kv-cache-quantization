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
| `swe_qwen.yaml` | Ergänzung zur `swebench.yaml` von mini-swe-agent: Ollama-Endpunkt, `think: false`, 100 Schritte |
| `swe_block.sh` | WSL: ein Block Aufgaben für ein Modell |
| `swe_eval.sh` | WSL: offizielle SWE-bench-Bewertung der Patches (nur CPU) |
| `swe_lauf.sh` | Ablauf: Bench-Instanz, Test-Tags, GPU-Tor, Blöcke im Wechsel, Bewertung |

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
`swe_lauf.sh haupt` als Befehl. Fertige Aufgaben überspringt mini-swe-agent. Ein
abgebrochener Lauf lässt sich deshalb einfach neu starten, und die Aufgaben aus der Probe
zählen im Hauptlauf mit.

## Ergebnisse

`results/qwen4_probe/agentik/<q4|q38>/`:

| Datei | Inhalt | Im Repo |
|---|---|---|
| `preds.json` | die Patches | ja |
| `*.json` | Bericht der Bewertung | ja |
| `exit_statuses_*.yaml` | Exit-Status je Aufgabe | ja |
| `<instance_id>/` | Trajektorien | nein, gitignored |
| `logs/` | Logs der Bewertung | nein, gitignored |

Das Lauf-Log liegt unter `results/qwen4_probe/agentik/lauf_<probe|haupt>_<Zeit>.log`.
