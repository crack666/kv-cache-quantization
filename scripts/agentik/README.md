# Agentik-Test: SWE-bench Verified mit mini-swe-agent

Vergleicht Qwen4-35B-A3B mit Qwen3.8-27B dort, wo der Hersteller den Vorsprung angibt:
Coding mit Werkzeugen in echten Repositories (ai-stack#206, FINDINGS § 5.1). Beide
Modelle laufen in Q4 und so eingestellt wie der LiteLLM-Pool `local`:

- KV-Cache q8_0, ein Slot
- kein Denken
- gleiches Sampling: T 0.7, top_p 0.8, top_k 20, presence 1.5

Bewertet wird gepaart auf denselben Aufgaben.

**Zweiter Lauf mit Denken** (`swe_lauf.sh haupt denken`, ab 06.12.2026): dieselben 50
Aufgaben, beide Modelle mit Denken, Einstellungen laut Modellkarten (gelesen 06.12.2026):

| | Qwen4 | Qwen3.8 |
|---|---|---|
| Sampling | T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0, repetition 1.0 | dasselbe |
| Denkstufe (Standard der Karte) | `high` | `xhigh` |
| frühere Denkblöcke im Verlauf | ja | ja |

- **Denkstufe:** Für Qwen3.8 muss `xhigh` ausdrücklich gesetzt werden
  (`swe_denken_q38.yaml`). Mit `think: true` setzt Ollama 0.40.21 keine Anweisung zur Stufe,
  das entspricht `medium` in der Chat-Vorlage der Karte. Gemessen 06.12.2026: ohne Stufe
  14 Prompt-Token, mit `xhigh` 56. litellm reicht den Wert unverändert durch.
- **Frühere Denkblöcke** (`preserve_thinking`, Standard beider Karten): mini-swe-agent
  speichert sie als `reasoning_content`, litellm schickt sie als `thinking` zurück, und beide
  Ollama-Renderer schreiben sie in den Prompt. Gemessen 06.12.2026: 480 Token Denken in der
  Vorgeschichte ergaben 480 Prompt-Token mehr, auch nach einer neuen Nutzerfrage.
- **Kontext:** wie ohne Denken 131 072. Ist er voll, kürzt Ollama den Verlauf vorn. Mit
  Denken wird das häufiger, `auswertung.py` zählt es („Kontext zu 95 % voll“). Ohne Denken
  traf es eine Aufgabe (Qwen4, django-11734, ohnehin an der Schrittgrenze). Mit Denken
  verlor Ollama beim Kürzen einmal die letzte Nutzernachricht und brach mit HTTP 500 ab
  (Qwen3.8, django-11734, 06.12.2026). `status.py` wertet das als `KontextVoll`, endgültig
  wie die Schrittgrenze. Dreimal passte der Prompt noch, das Denken aber nicht mehr in den
  Rest: Die Antworten endeten bei genau 131 072 Token ohne Befehl, mini-swe-agent brach mit
  `RepeatedFormatError` ab (Qwen3.8: django-15503, seaborn-3069, sphinx-9229). Endgültig ist
  das auch für `status.py`; `auswertung.py` und `decke.py` zählen es als `KontextVoll`.

**Nachträge zum Lauf mit Denken** (Entscheidung des Menschen im Chat, 06.12.2026), beide
in `agentik_denken/`, je Label ein Unterordner:
- `swe_lauf.sh haupt xhigh`: nur Qwen4, Denkstufe `xhigh` statt `high`, alle 50 Aufgaben
  (Label `q4x`). Nur auf den Fehlschlägen zu wiederholen, würde bei Temperatur 1 schon durch
  die Wiederholung manche Aufgabe lösen; der gepaarte Vergleich mit `q4` trennt das.
- `swe_lauf.sh haupt kontext`: beide Modelle mit 262 144 Token Kontext wie im Pool `agent`,
  nur auf den Aufgaben, bei denen im Lauf mit Denken ein Modell an der 131k-Decke war
  (`decke.py`, Labels `q4k`, `q38k`). Ein Versuch je Aufgabe, also ein Hinweis, kein Messwert.

`swe_kette.sh` ruft `denken`, `xhigh` und `kontext` nacheinander auf.

## Bestandteile

| Datei | Zweck |
|---|---|
| `instanzen.py` | feste Stichprobe aus den 500 Aufgaben (Seed 42) → `results/qwen4_probe/agentik/instanzen.txt` |
| `swe_qwen.yaml` | Ergänzung zur `swebench.yaml` von mini-swe-agent: Ollama-Endpunkt, `think: false`, 250 Schritte |
| `swe_denken_q4.yaml`, `swe_denken_q38.yaml` | nur im Lauf mit Denken: Denkstufe je Modell, kommt nach `swe_qwen.yaml` |
| `swe_denken_q4x.yaml` | Nachtrag `xhigh`: Qwen4 mit Denkstufe `xhigh` |
| `decke.py` | Nachtrag `kontext`: Aufgaben, bei denen ein Modell an der 131k-Decke war |
| `swe_kette.sh` | `denken`, `xhigh`, `kontext` nacheinander; endet, wenn eine Pause-Datei liegt |
| `swe_block.sh` | WSL: Aufgaben für ein Modell, auf Wunsch neu (`--redo-existing`), weitere Konfiguration per `--cfg` |
| `swe_eval.sh` | WSL: offizielle SWE-bench-Bewertung (nur CPU), inkrementell je run_id |
| `status.py` | je Aufgabe: fertig, neu oder wiederholen; `--stand` zeigt den Fortschritt |
| `vergleich.py` | gepaarter Vergleich der Bewertungen, exakter McNemar-Test; Paar per `--modelle` |
| `auswertung.py` | Zeit, Schritte, Abbruchart und Schwierigkeit je Modell; `--export` schreibt `aufgaben.json`; Paar per `--modelle`, Kontext per `--kontext` |
| `swe_lauf.sh` | Ablauf: Bench-Instanz, Test-Tags, GPU-Tor, Blöcke im Wechsel, Bewertung, Pause |

**Umgebung:** venv `~/.venvs/swe` in WSL mit mini-swe-agent 2.4.6, swebench 5.0.2 und
litellm 1.112.2, angelegt 05.12.2026. Die Docker-Abbilder der Aufgaben
(`swebench/sweb.eval.x86_64.<id>`) zieht mini-swe-agent bei Bedarf. Sie liegen im
Docker-Desktop-Datenordner auf `D:\WSL\DockerDesktopWSL`. Die Digests der 50 Abbilder, auf
denen gerechnet wurde, stehen in `results/qwen4_probe/agentik/abbilder.txt`; mit
`docker pull <zeile>` rechnet ein späterer Lauf, etwa mit einem dichten Qwen4, auf genau
denselben.

**Die 50 Abbilder nicht aufräumen** (110 GB, gemessen 23.12.2026): Sie bleiben liegen, bis der
Vergleich mit einem dichten Qwen4 27B gelaufen ist, das am 23.12.2026 noch nicht erschienen war
(Entscheidung des Menschen im Chat, 23.12.2026). Kein Container nutzt sie, `docker image prune -a`
würde sie also mitnehmen.

**Archiv:** Trajektorien, Logs und Bewertungslogs sind nicht in Git. Eine Kopie der Ordner
`agentik` und `agentik_denken` liegt auf der NAS unter
`\\192.168.178.172\software\AI\kv-cache-quantization\results\qwen4_probe\` (07.12.2026,
1 798 Dateien, 182 MB, Anzahl und Bytes gegen das Original geprüft).

**Test-Tags:** Sie legt `swe_lauf.sh` in der Bench-Instanz bei jedem Lauf neu an, im
gemeinsamen Modellverzeichnis. Nach dem Lauf vom 05.–07.12.2026 sind sie gelöscht
(Freigabe des Menschen im Chat, 07.12.2026); sie teilen die Gewichte mit dem Basis-Tag,
Platz bringt das Löschen nicht.
- `qwen3.8:27b-swe` erbt alles von `qwen3.8:27b-ctx256k`, nur `num_ctx` ist 131072.
- `qwen4-ud:35b-a3b-swe` bekommt dasselbe Sampling, `num_ctx` 131072 und behält sein
  MTP mit 4 Entwürfen.
- Mit Denken: `qwen3.8:27b-swe-denken` und `qwen4-ud:35b-a3b-swe-denken`, beide mit dem
  Preset für Denken und `num_ctx` 131072, MTP wie oben. Der Nachtrag `xhigh` nutzt den
  Qwen4-Tag mit.
- Nachtrag `kontext`: `qwen4-ud:35b-a3b-swe-denken-262k` und `qwen3.8:27b-swe-denken-262k`,
  wie die Denken-Tags, aber `num_ctx` 262144. Das Log zeigt nach jeder Aufgabe `ollama ps`,
  also ob das Modell ganz auf der GPU lag.

## Start

```bash
python instanzen.py --n 50 --out ../../results/qwen4_probe/agentik/instanzen.txt   # einmal, in ~/.venvs/swe
bash swe_lauf.sh probe    # 3 Aufgaben je Modell, misst Dauer und Abbildgröße
bash swe_lauf.sh haupt    # alle 50, Blöcke zu 10, abwechselnd je Modell
bash swe_lauf.sh haupt denken    # dasselbe mit Denken, Ergebnisse in agentik_denken/
bash swe_lauf.sh haupt xhigh     # Nachtrag: Qwen4 mit xhigh (q4x)
bash swe_lauf.sh haupt kontext   # Nachtrag: 262k auf den Aufgaben an der Decke (q4k, q38k)
bash swe_kette.sh                # denken, xhigh, kontext nacheinander
```

Der Hauptlauf startet ohne Fenster per WMI wie in `scripts/ollama/README.md`, mit
`swe_lauf.sh haupt` (oder `swe_lauf.sh haupt denken`, `swe_kette.sh`) als Befehl.

Pro Block von 10 Aufgaben läuft erst Qwen4 alle zehn, dann Qwen3.8 dieselben zehn. Danach
werden beide bewertet. Jedes Docker-Abbild hat in der Probe etwa 3,4 GB eigenen Anteil
gebraucht, alle 50 also etwa 170 GB. Bis zum 06.12.2026 löschte der Lauf die Abbilder
jedes Blocks; seitdem bleiben sie liegen, damit die Nachträge sie nicht neu laden
(Entscheidung des Menschen im Chat, 06.12.2026, auf D: über 300 GB frei). Erst wenn D:
unter `MIN_FREI_GB` (60) fällt, löscht der Lauf am Blockende wieder die Abbilder des Blocks.
Die Docker-Platte (`docker_data.vhdx`) wird dadurch nicht kleiner, wächst aber nicht weiter.

## Pausieren und Fortsetzen

**Pausieren:**

```powershell
New-Item D:\ai\kv-cache-quantization\results\qwen4_probe\agentik\PAUSE
```

Im Lauf mit Denken, in den Nachträgen und in `swe_kette.sh` liegt die Pause-Datei in
`agentik_denken\` statt `agentik\`. Die Kette endet nach dem pausierten Schritt;
fortsetzen mit `swe_kette.sh` oder nur den offenen Schritten, etwa `swe_kette.sh xhigh kontext`.

Der Lauf beendet die laufende Aufgabe. Dann holt er die Produktions-Ollama zurück, gibt das
GPU-Tor frei, bewertet das Fertige und endet. Im Log steht danach `PAUSIERT`.

**Fortsetzen:** denselben Befehl noch einmal starten. Dabei verschwindet die Pause-Datei.

**Warum nichts verloren geht:**
- Fertige Aufgaben stehen in `preds.json` und werden übersprungen.
- `status.py` lässt eine Aufgabe neu laufen, wenn
  - sie an der Infrastruktur gescheitert ist (Verbindung, Timeout, Ollama weg; nicht
    Ollamas HTTP 500 bei vollem Kontext, das ist `KontextVoll`),
  - oder sie mit einer kleineren Schrittgrenze an die Grenze lief, zum Beispiel die
    Probe mit 100 Schritten.

  Ihre alte Bewertung wird dann gelöscht.
- Die Bewertung läuft je Modell unter einer festen run_id (`agentik-q4`, `agentik-q38`, mit
  Denken `denken-q4`, `denken-q38`, in den Nachträgen `denken-q4x`, `denken-q4k`,
  `denken-q38k`). Die Harness überspringt, was schon bewertet ist.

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

Für den Lauf mit Denken `agentik_denken` als Ordner und `--run denken` anhängen. Die
Nachträge vergleicht `--modelle`:

```bash
python vergleich.py ../../results/qwen4_probe/agentik_denken --run denken --modelle q4x q4    # xhigh gegen high
python vergleich.py ../../results/qwen4_probe/agentik_denken --run denken --modelle q4x q38   # Qwen4 xhigh gegen Qwen3.8
python auswertung.py ../../results/qwen4_probe/agentik_denken --run denken --modelle q4k q38k --kontext 262144
```

## Ergebnisse

`results/qwen4_probe/agentik/<q4|q38>/`, mit Denken `results/qwen4_probe/agentik_denken/<q4|q38|q4x|q4k|q38k>/`:

| Datei | Inhalt | Im Repo |
|---|---|---|
| `preds.json` | die Patches | ja |
| `bericht_<run_id>.json` | Bericht der Bewertung, umbenannt, weil der Doppelpunkt im Tag auf NTFS nicht geht | ja |
| `aufgaben.json` | Exit-Status, Schritte, Dauer, Modellzeit, Token, größter Prompt, gelöst je Aufgabe | ja |
| `exit_statuses_*.yaml` | Exit-Status, eine Datei je Aufruf von mini-swe-agent | nein, steht in `aufgaben.json` |
| `<instance_id>/` | Trajektorien | nein, gitignored |
| `logs/` | Logs der Bewertung | nein, gitignored |

Das Lauf-Log liegt unter `results/qwen4_probe/agentik/lauf_<probe|haupt>_<Zeit>.log`.
