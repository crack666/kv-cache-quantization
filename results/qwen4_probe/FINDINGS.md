# Qwen4-35B-A3B gegen Qwen3.8-27B: KV-Empfindlichkeit, Kurtosis, Durchsatz

**Stand:** 2026-12-08, Qwen3.8 bei 262k nachgemessen; Agentik mit Denken samt Nachträgen `xhigh` und 262k ausgewertet · **Branch:** `main` · **Ticket:** ai-stack#206, kv-cache-quantization#3
**Nicht Teil der Masterarbeit.** Diese interne Untersuchung prüft, ob Qwen4 Qwen3.8 in den
LiteLLM-Pools ablösen kann, und ob die Key-Kurtosis-These der Arbeit auf die neue
Hybrid-Generation trägt.

**Entscheidung (Mensch, 05.12.2026): Qwen4-35B-A3B wird nicht übernommen.** Qwen3.8-27B
bleibt in allen Pools. Begründung:
- In den Aufgaben liegen beide gleichauf (§ 5).
- Qwen4 ist im Decode nicht schneller und belegt bis 262k mehr VRAM (§ 2).
- Sein einziger Vorteil, Kontext über 262k, verlangt einen zweiten Pool und Experten im RAM.
  Diesen Fall deckt bis auf Weiteres der Pool `cloud` ab.

**Einschränkung, am selben Abend nachgetragen:** „gleichauf in den Aufgaben“ gilt nur für
Wissen, Befolgen von Anweisungen und Rechnen. Den Vorsprung, den der Hersteller angibt,
zeigt er ausschließlich bei Agentik und Coding mit Werkzeugen (§ 5.1). Genau so wird der
Pool `local` genutzt (Cline, OpenClaw).

**Nachtrag 06.12.2026: Agentik getestet, auch dort gleichauf (§ 5.2).** Auf 50 Aufgaben aus
SWE-bench Verified löst Qwen4 36, Qwen3.8 37 (p = 1,0). Ein Vorsprung über 13 Punkte ist
damit für den Betrieb wie im Pool `local` ausgeschlossen: Q4-Gewichte, ohne Denken. Qwen4
braucht dafür mehr Schritte und mehr Zeit. Die Entscheidung bleibt. Derselbe Test mit Denken,
eingestellt nach den Modellkarten, läuft seit dem 06.12.2026 (§ 5.2). (Bis 06.12.2026 stand
an dieser Stelle: „Getestet haben wir das nicht.“ Danach stand dort bis zum Start: „Ungetestet
ist noch der Betrieb mit Denken wie im Pool `agent`.“)

**Nachtrag 06.12.2026, abends: Mit Denken liegt Qwen4 vorn, belegt ist der Abstand nicht
(§ 5.2).** Auf denselben 50 Aufgaben löst Qwen4 44, Qwen3.8 39 (p = 0,18). Qwen4 gewinnt
durch das Denken 8 Aufgaben und verliert keine (p = 0,008), Qwen3.8 nur 2 netto. Qwen4 ist
dabei fast dreimal so schnell (129 gegen 347 min). Vier Aufgaben verlor Qwen3.8 am vollen
Kontext von 131k, drei davon löste nur Qwen4. Im Pool `agent` liegt die Decke bei 262k; die
Nachträge dazu stehen im nächsten Absatz. (Bis 07.12.2026 stand hier: „der Nachtrag dazu läuft
in der Nacht, ebenso Qwen4 mit `xhigh`“.)

**Nachtrag 07.12.2026: Mit 262k gleichauf, mit `xhigh` liegt Qwen4 vorn, belegt ist keins
von beiden (§ 5.2).** Mit 262k Kontext wie im Pool `agent` löste Qwen3.8 alle vier Aufgaben,
an denen es bei 131k gescheitert war. Mit den Standardstufen der Karten steht es dann 44 zu 43
(p = 1,0); der Vorsprung vom Vorabend kam fast ganz von der Kontextdecke. Qwen4 mit `xhigh`
löst 49 von 50. Gegen Qwen3.8, ebenfalls `xhigh` und auf den Deckenaufgaben mit 262k, steht
es 49 zu 43 (p = 0,07), gegen Qwen4 mit `high` 49 zu 44 (p = 0,13). `xhigh` verdoppelt bei
Qwen4 die Zeit (259 statt 129 min) und bleibt schneller als Qwen3.8 (347 min). Die
Entscheidung vom 05.12. bleibt (Mensch im Chat, 07.12.2026): Neben dem Gleichstand zählt der
Speicher, denn mit 262k bleibt neben Qwen4 kein Platz für Embedder oder Whisper (§ 8; für den
Embedder widerlegt, Nachtrag 10.12.). (Bis
08.12.2026 stand hier: „Ob die Entscheidung vom 05.12. bleibt, entscheidet der Mensch.“)

**Veröffentlicht 08.12.2026** (kv-cache-quantization#1): englische Zusammenfassung mit
Diagrammen in [`README.md`](README.md). Alle Zahlen dort rechnet
`scripts/plot_qwen4_vs_qwen38.py` aus den Rohdaten nach und schreibt sie in `summary.json`.

**Nachtrag 08.12.2026: Qwen3.8 bei 262k gemessen** (kv-cache-quantization#3, § 2). Ollama
belegt 29 530 MiB, 2 GiB mehr als die bisherige Hochrechnung (27 482 MiB): Mit dem Kontext
wachsen auch die Rechenpuffer (+1,5 GiB) und ein zweiter, kleiner KV-Puffer (+0,5 GiB).
Prefill 1 626, Decode 66 tok/s, Needle 5/5. Der Abstand zu Qwen4 (31 476 MiB) schrumpft bei
262k damit auf 1,9 GiB. Von den 31,8 GiB der Karte bleiben neben Qwen3.8 3,0 GiB, neben Qwen4
1,1 GiB, jeweils vor dem Desktop. Das Speicherargument der Entscheidung trennt die Modelle bei
262k also weniger als angenommen. Gewichte in allen Läufen: Qwen3.8 Q4_K_M, Qwen4 UD-Q4_K_XL;
KV q8_0.

**Nachtrag 10.12.2026: Der Embedder läuft bei 262k neben beiden Modellen** (kv-cache-quantization#5).
Bis dahin stand hier: „Der Embedder (4,2 GB) passt also bei 262k neben keins der beiden.“ Das
war gerechnet und falsch. Ollama 0.40.21 lädt `qwen3-embedding:4b` (Kontext 2 048) daneben und
verdrängt nichts: Sein Scheduler sieht nicht den ganzen Bedarf des Chatmodells, und was nicht
auf die Karte passt, lagert Windows in den gemeinsamen Speicher aus.

| 262k, KV q8_0, Desktop aktiv | Scheduler: frei / Bedarf | erste Embedding-Anfrage | Decode vorher → daneben |
|---|---|---:|---|
| Qwen3.8 (Produktions-Log, 09.12.2026) | 12,5 / 2,5 GiB | 4,1 s | nicht gemessen |
| Qwen4 (10.12.2026) | 6,0 / 2,5 GiB | 15,4 s | 41–49 → 55–61 tok/s |

Vor dem Laden von Qwen4 belegte der Desktop schon 5,2 GB, die Karte war also bereits ohne
Embedder überbucht. Die zweite Embedding-Anfrage brauchte 7,8 s, danach 0,02–0,03 s. Das höhere
Tempo mit Embedder heißt nicht, dass er hilft: Vermutlich war die Auslagerung kurz nach dem
Laden noch nicht eingeschwungen. Je Zustand sind es drei Läufe mit 400 Token. Nicht gemessen:
Whisper daneben, und wie sich beide Modelle mit Embedder bei vollem Kontext verhalten.

Neu bewertet wird, sobald ein dichtes Qwen4 erscheint. Auf Hugging Face gab es am
05.12.2026 nur `Qwen4-35B-A3B` und `-FP8`. Die Harness steht dafür bereit
(`scripts/ollama/nacht_qwen4.sh`), die Gegenwerte von Qwen3.8 liegen in `raw/`. Die
Abschnitte 7 und 8 sind damit Material für später, kein offener Auftrag.

Rohdaten: `raw/` (Harness-JSONs, Schema 2.1, Logs unter `raw/logs/`),
`kv_distributions/` (Kurtosis-JSONs nach dem Protokoll der Arbeit).

| | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| Typ | dicht, 27B | MoE, 3B aktiv |
| Layer | 64, davon 16 volle Attention | 40, davon 10 volle Attention (QSA, sparse) |
| KV-Köpfe × Dim | 4 × 256 | 2 × 256 (+ Indexer 1 × 128) |
| Rest | Gated DeltaNet | Gated DeltaNet, Engram-Tabelle (11 GB, RAM), Hyper-Connections |
| GGUF | `qwen3.8:27b` (Ollama-Bibliothek) | Unsloth UD-Q4_K_XL, Import per API |
| Tokenizer | gleich (Vokabular 248 077, WikiText identisch tokenisiert) | |

---

## 1. Kurzfassung

1. **Qwen4 reagiert in llama.cpp auf jede numerische Änderung, Qwen3.8 nicht.** Schon f16-KV
   ohne Flash Attention oder bf16-KV liefert gegen die f16-Referenz eine KLD von etwa 0,015.
   Bei Qwen3.8 sind es etwa 0,0006. KV-Quantisierung legt bei Qwen4 nur wenig darauf
   (q4_0: 0,020–0,023). Der Boden ist kein KV-Effekt: Ein anderer Micro-Batch bei
   unverändertem f16-KV ergibt ebenfalls 0,016 (Abschnitt 3.3). Verdacht ist das MoE-Routing,
   die Gegenprobe mit einem zweiten MoE steht noch aus.
2. **Die Key-Ausreißer, auf denen die Kurtosis-These der Arbeit aufbaut, gibt es in der
   neuen Generation nicht mehr.** Die Exzess-Kurtosis der Keys liegt im Mittel bei 2,15
   (Qwen3.8) bzw. **0,11** (Qwen4). In der Arbeit hatte Qwen3-8B 23,0, und das flachste
   Modell, Gemma-4-E4B, 0,92. Die schweren Ränder sind zu den Values gewandert: Mittel 10,0
   bei Qwen3.8 und 74,6 bei Qwen4, in einzelnen Layern bis 562. Die These wird damit nicht
   widerlegt, verliert aber ihre Trennschärfe: Beide Modelle liegen am unteren Ende der
   Skala, und bei q8_0 kommt bei beiden nichts über den Rauschboden hinzu. Was bei q4_0 noch
   kostet, sagt die Key-Kurtosis nicht voraus. Bei Qwen3.8 sind trotz flacher Keys die Keys
   der empfindlichere Teil, bei Qwen4 kosten Keys und Values gleich viel.
3. **Durchsatz:** Qwen4 decodiert trotz 3B aktiver Parameter nicht schneller als das dichte
   Qwen3.8 (125 gegen 140 tok/s bei 8k). Bei 131k liegt der Prefill bei 3 391 gegen
   2 222 tok/s. Der KV-Cache ist auf ein Drittel geschrumpft. Trotzdem belegt Ollama für
   Qwen4 mehr VRAM (27 971 gegen 23 130 MiB bei 131k), weil die Gewichte auf der GPU 23,3
   statt 15,3 GB groß sind. Bei 262k mit q8_0 sind es 31 476 MiB, die Karte ist damit
   nahezu voll (Prefill 2 868, Decode 55 tok/s, Needle 5/5). Mit f16-KV muss Ollama
   2,5 GiB Gewichte in den RAM schieben, und der Prefill fällt auf 1 921. Qwen3.8 belegt bei
   262k und q8_0 29 530 MiB (gemessen 08.12.2026: Prefill 1 626, Decode 66 tok/s, Needle
   5/5), der Abstand schrumpft dort auf 1,9 GiB (Abschnitt 2). Alle diese Werte liefen mit
   MTP (Tiefe 4). Bei Qwen4 bremst MTP: Ohne MTP decodiert es im 262k-Fenster bei Prompts von
   2–8k Token 167–173 statt 134–161 tok/s und belegt 1,4 GB weniger (Abschnitt 2.1,
   10.12.2026). (Bis 08.12.2026 stand hier:
   „Qwen3.8 … käme hochgerechnet auf etwa 27 500 MiB; in dieser Reihe ist das nicht gemessen“.)
4. **In Aufgaben liegen beide Modelle gleichauf** (Abschnitt 5). Ohne Denken zeigt keiner
   der fünf Standard-Benchmarks einen signifikanten Unterschied, mit Denken löst Qwen4 bei
   AIME25 24 von 30 Aufgaben, Qwen3.8 20 (p = 0,29). Auch die KLD von 0,015 schlägt nicht
   durch: Qwen4 mit f16-KV und mit q8_0-KV unterscheidet sich in keiner Aufgabe. Der
   scheinbare Rückstand von 11 Punkten bei MGSM (Mathe, deutsch) kam aus der
   Antwortextraktion von lm-eval, nicht aus dem Modell.
5. **Auch als Agent liegen beide gleichauf, ohne Denken** (Abschnitt 5.2). In echten
   Repositories (SWE-bench Verified, 50 Aufgaben, mini-swe-agent) löst Qwen4 36, Qwen3.8
   37. Der Hersteller gibt bei Agentik einen Vorsprung von 10 bis 20 Punkten an. Der zeigt
   sich mit Q4-Gewichten und ohne Denken nicht. Qwen4 braucht je gelöster Aufgabe im Median
   40 statt 27 Schritte, obwohl jeder einzelne Modellaufruf schneller ist.
6. **Mit Denken dreht sich das Bild** (Abschnitt 5.2, Sampling nach den Modellkarten). Qwen4
   löst 44 statt 36 Aufgaben, Qwen3.8 39 statt 37. Gegeneinander sind 44 zu 39 nicht
   signifikant (p = 0,18), der Gewinn durch das Denken ist es bei Qwen4 schon (p = 0,008).
   Qwen4 braucht jetzt weniger Schritte als Qwen3.8 (Median 24 gegen 43) und die Hälfte der
   Ausgabe-Token je Schritt. Qwen3.8 denkt mit seiner Standardstufe `xhigh` so lang, dass bei
   vier Aufgaben der Kontext von 131k nicht reichte. Mit 262k löste es alle vier, dann steht
   es 44 zu 43. Qwen4 mit `xhigh` löst 49, p = 0,07 gegen Qwen3.8.

## 2. Durchsatz und Speicher (Ollama 0.40.21, KV q8_0, MTP an)

| Kontext | Modell | Prefill tok/s | Decode tok/s | KV MiB | Ollama-GPU MiB | Multi-Needle |
|---:|---|---:|---:|---:|---:|---:|
| 8 192 | Qwen3.8 | 2 506 | 139,9 | 272 | 17 818 | 5/5 |
| 8 192 | Qwen4 | 1 110* | 125,1 | 85 | 24 849 | 5/5 |
| 32 768 | Qwen3.8 | 3 500 | 148,3 | 1 088 | 18 914 | 5/5 |
| 32 768 | Qwen4 | 3 735* | 123,0 | 340 | 25 342 | 5/5 |
| 131 072 | Qwen3.8 | 2 222 | 93,6 | 4 352 | 23 130 | 5/5 |
| 131 072 | Qwen4 | 3 391 | 88,9 | 1 360 | 27 971 | 5/5 |
| 262 144 | Qwen3.8 | 1 626 | 65,5 | 8 704 | 29 530 | 5/5 |
| 262 144 | Qwen4 | 2 868 | 55,1 | 2 720 | 31 476 | 5/5 |
| 131 072 | Qwen4, **f16-KV** | 4 029 | 99,7 | 2 560 | 28 927 | 5/5 |
| 262 144 | Qwen4, **f16-KV** | 1 921 | 51,5 | 5 120 | 30 816 | 5/5 |

Ollama-GPU ist `buffers.total_gpu_mib`, also das, was Ollama selbst auf der Karte belegt.
Bis 05.12.2026 mittags stand in dieser Spalte die Spitzenbelegung der ganzen Karte
(`vram_peak_mb`, etwa 24 216 / 31 290 MiB bei 8k). Die zählt Desktop und andere Prozesse
mit (`vram_baseline_mb`, je nach Lauf 2,7 bis 8 GB) und taugt nicht für den Vergleich der
Modelle.

262k und f16 stammen aus dem Nachtlauf 04./05.12.2026 (`raw/*nacht-q4-q8*`,
`raw/*nacht-q4-f16*`), die übrigen Zeilen aus dem Lauf vom 04.12. tagsüber. Die 131k-Zeilen
von q8_0 und f16 sind deshalb nicht streng vergleichbar. Bei 262k mit f16-KV liegen nur
noch 20 687 statt 23 291 MiB Gewichte auf der GPU (`buffers.model_gpu_mib`): Ollama schiebt
2,5 GiB in den RAM, um Platz für den doppelt so großen Cache zu schaffen, daher der
langsamere Prefill. Alle Läufe bestehen Needle über fünf Tiefen und den Wörtlich-Test.

**Qwen3.8 bei 262k** ist die Produktionsform: Pool `local` → `qwen3.8:27b-ctx256k`
(`num_ctx 262144`, KV q8_0, ein Slot; ai-stack `docs/INFRASTRUCTURE.md`, dort gemessen
11.11.2026: 18 GB, 100 % GPU in `ollama ps`). Es sind dieselben Gewichte wie
`qwen3.8:27b` in diesem Vergleich (gleiche Blobs, geprüft 05.12.2026 per
`ollama show --modelfile`). Gemessen am 08.12.2026 mit demselben Harness und derselben
Ollama-Version (`raw/*q38-262k*`, kv-cache-quantization#3): 29 530 MiB, also 1,9 GiB weniger
als Qwen4. Die Hochrechnung aus 131k (23 130 MiB plus weitere 4 352 MiB KV = 27 482 MiB) lag
2 GiB zu tief, weil mit dem Kontext auch die Rechenpuffer (1 872 → 3 408 MiB) und ein
zweiter KV-Puffer (512 → 1 024 MiB) wachsen. Von der Karte (32 607 MiB) bleiben neben
Qwen3.8 3 077 MiB, neben Qwen4 1 131 MiB, jeweils vor dem Desktop (bei dieser Messung
2,9 GB). (Bis 08.12.2026 stand hier: „In dieser Reihe ist 262k für Qwen3.8 nicht gemessen.
Hochgerechnet … belegt Ollama etwa 27 500 MiB, also rund 4 GB weniger als Qwen4. Bei 262k
bleibt neben Qwen3.8 damit Platz für Desktop und Embedder, neben Qwen4 kaum.“) Ältere Messung derselben Gewichte
(`results/ollama_probe/FINDINGS.md`, 27.08.2026, älteres Ollama): q8_0 bei 262k und 8k
Füllung 62,5 tok/s, weil die Karte volllief; mit q4_0-KV 53,6 tok/s bei voller Füllung.

Bis 05.12.2026 mittags stand hier: „Qwen3.8 passt mit 262k nicht in 32 GB“ (29 395 +
4 352 ≈ 33 700 MiB). Das war falsch. Die 29 395 MiB waren die Spitzenbelegung der ganzen
Karte, samt 6 GB Desktop. Deshalb liefen auch im Nachtlauf für Qwen3.8 nur die
Benchmarks und kein 262k-Durchsatz.

\* Die zwei Prefill-Läufe streuen stark (8k: 15,97 s und 4,71 s; 32k: 6,19 s und 14,46 s).
Der erste Lauf nach dem Laden zahlt vermutlich das Einblenden der Engram-Tabelle aus dem RAM.
Der Mittelwert unterschätzt Qwen4 also.

Qwen4 lagert 10,7 GiB (`model_cpu_mib`) in den RAM aus: das ist die Engram-Tabelle, die
Ollama als `CPU_Mapped` hält. Der VRAM-Rest neben Qwen4 ist kleiner als der Embedder
(4,2 GB); Ollama lädt ihn trotzdem daneben (Nachtrag 10.12.2026 im Kopf. Bis dahin stand hier:
„reicht nicht für den Embedder“).

### 2.1 MTP-Tiefe bei Qwen4 (10.12.2026, kv-cache-quantization#7)

Die Tabelle oben lief mit MTP, `draft_num_predict 4`, wie es der Basis-Tag von Unsloth mitbringt.
Am 10.12.2026 habe ich die Tiefe gegen die Produktions-Ollama (0.40.21) variiert. Tag
`qwen4-ud:35b-a3b-ctx256k-denken`, 262k, KV q8_0, `think: high`, 900 Token Ausgabe, je ein Lauf.
„Code“ ist ein Prompt mit 2 307 Token, „deutsch“ einer mit 7 858 Token. Skript
`scripts/ollama/mtp_tiefe_qwen4.py`, Rohausgabe `raw/mtp_20261210.txt`.

| `draft_num_predict` | Code tok/s | deutsch tok/s | Akzeptanz Code / deutsch | Akzeptanz je Position (Code) | Karte MiB |
|---:|---:|---:|---:|---|---:|
| 4 (bisher) | 133,7 | 141,0 | 25 % / 29 % | 0,66 · 0,27 · 0,05 · 0,01 | 31 666–31 840 |
| 2 | 172,0 | 169,1 | 50 % / 50 % | 0,70 · 0,30 | 31 747–31 790 |
| 1 | 153,1 | 126,7 | 69 % / 79 % | 0,69 | 31 818–31 820 |
| **0 (aus)** | **173,0** | **167,2** | – | – | **30 437** |

- **Ohne MTP ist Qwen4 am schnellsten.** Die Tiefe 4 verschenkt bei der dritten und vierten
  Position fast jeden Entwurf. n=2 liegt gleichauf mit n=0, n=1 hat zwar die höchste
  Akzeptanz, ist aber langsamer. Ein Lauf je Zelle, die Streuung ist nicht gemessen. Eine
  zweite Messung derselben Reihe kam auf 161,1 (n=4) gegen 172,7 tok/s (n=0) (unten).
- **MTP kostet VRAM**: rund 1,4 GB (30 437 gegen ~31 800 MiB). Der MTP-Kopf und sein Puffer
  bleiben bei n=0 offenbar ungeladen.
- Plausible Erklärung, nicht geprüft: Bei 3B aktiven Parametern ist ein Decode-Schritt so billig,
  dass Entwurf und Prüfung mehr kosten, als die angenommenen Token sparen. Bei dichten Modellen
  wie Qwen3.8-27B lohnt MTP dagegen: Ohne `draft_num_predict` lag es 40–60 % zurück
  (`results/ollama_probe/FINDINGS.md`, „Unfairer Modellvergleich“), Produktion fährt dort n=3
  (ai-stack `docs/INFRASTRUCTURE.md`).
- Nicht gemessen: sehr voller Kontext (100k+ Token Prompt) und mehrere Läufe je Zelle.
- **Folge:** Beide Produktions-Tags von Qwen4 laufen seit 10.12.2026 mit `draft_num_predict 0`
  (ai-stack#237). Danach 700 Token direkt über Ollama: 156,4 tok/s, keine Entwurfszeilen im Log.

**Whisper turbo daneben** (Skript `scripts/ollama/mtp_whisper_daneben.py` mit
`whisper_bench.py` im Container `ai-stack-whisper:local`; Desktop belegte 1,4 GB):

| Qwen4 | Qwen4 allein | + Whisper int8_float16 | + Whisper float16 | Karte mit beiden (nvidia-smi) |
|---|---:|---:|---:|---:|
| n=0 | 172,7 tok/s | 162,4 tok/s | 164,4 tok/s | 31 679 / 31 615 MiB |
| n=4 | 161,1 tok/s | 149,3 tok/s | 160,4 tok/s | 31 819 / 31 828 MiB |

Whisper erkannte dabei einen kurzen Satz in 0,13–0,16 s. Es passt also neben Qwen4 mit 262k,
aber nur bei leerem Desktop. Windows meldete bis zu 1,4 GB „geteilt“, ein Teil lag also schon
im Systemspeicher. Für das Diktat in Hermes läuft deshalb Parakeet auf der CPU
(ai-stack `docs/PARAKEET.md`).

**Fehlalarm im Qwen4-JSON:** `kv_type_verified: false` stammt aus einer festen
KiB-je-Token-Tabelle für Qwen3.8. 85 MiB bei 8 192 Token sind 10,6 KiB je Token, und das
ist q8_0 für 10 Layer × 2 KV-Köpfe × 256. Seit Commit 938d22e leitet die Harness den Wert
aus der Architektur des gemessenen Modells ab.

## 3. KV-Empfindlichkeit (KLD gegen f16-KV)

`llama-perplexity` b12973 (derselbe Stand wie Ollama 0.40.21), WikiText-2 Test,
16 Chunks à 4 096 Token, gleiches GGUF wie in Ollama. KLD = mittlere KL-Divergenz je Token
gegen die f16-Referenz, Top-1 = gleiches wahrscheinlichstes Token.

### 3.1 Matrix

| KV (K/V) | Qwen3.8 KLD | Top-1 | Qwen4 KLD | Top-1 |
|---|---:|---:|---:|---:|
| f16 (Kontrolle, zweiter Lauf) | 0,000000 | 99,997 % | 0,000000 | 99,994 % |
| f16, Flash Attention aus | 0,000572 | 99,05 % | 0,014956 | 95,02 % |
| bf16 | 0,000710 | 99,11 % | 0,015290 | 94,87 % |
| f8_e4m3 | 0,001209 | 98,71 % | läuft nicht für qwen4exp | |
| q8_0 / f16 (nur Keys) | 0,000654 | 99,06 % | 0,015104 | 95,03 % |
| f16 / q8_0 (nur Values) | 0,000603 | 99,11 % | 0,015204 | 94,94 % |
| **q8_0** (Produktion) | **0,000627** | 99,05 % | **0,015402** | 94,97 % |
| q4_0 / f16 (nur Keys) | 0,002506 | 98,16 % | 0,019768 | 94,16 % |
| f16 / q4_0 (nur Values) | 0,001626 | 98,29 % | 0,019620 | 94,18 % |
| **q4_0** | **0,003223** | 97,64 % | **0,022878** | 93,80 % |

Median-KLD bei q8_0: Qwen3.8 0,00022, Qwen4 0,0054. Das 99-%-Quantil: 0,0044 gegen 0,16.

### 3.2 Was die Kontrollen ausschließen

- **Kein Zufall:** Der f16-Kontrolllauf trifft die Referenz bitgenau (KLD 0). Der Laufweg
  ist deterministisch.
- **Nicht der Indexer:** Bei 2 048 Token Kontext (32 Chunks) passt der ganze komprimierte
  Kontext ins Indexer-Budget, die Sparse-Auswahl entfällt also. Trotzdem: q8_0 0,0164,
  q4_0 0,0242.
- **Nicht K oder V allein:** Nur Keys, nur Values und beide quantisiert liegen bei q8_0
  gleichauf.
- **Nicht die Quantisierung:** bf16-KV und f16 ohne Flash Attention landen auf demselben
  Boden wie q8_0.

Damit bleibt: Jede Änderung im Rechenweg verschiebt bei Qwen4 etwa 5 % der Top-1-Token. Ob
der f16-FA-Weg oder ein anderer dem echten Modell näher ist, sagt das nicht. Dafür bräuchte
es Referenz-Logits aus HF/bf16.

**Δ-PPL ist hier unbrauchbar:** llama.cpp speichert die Referenz-Logits komprimiert
(16 Bit je Log-Wahrscheinlichkeit). „PPL(base)“ im KLD-Lauf liegt deshalb schon beim
Kontrolllauf um 0,003 (Qwen3.8) bzw. 0,007 (Qwen4) neben PPL(Q). Bei Qwen4 schwankt die PPL
zwischen den Typen ungeordnet (q4_0 6,660 < f16 6,664 < q8_0 6,676). Maßgeblich sind KLD
und Top-1.

### 3.3 Gegenprobe: Rechenweg ohne KV-Änderung

`f16:ub256` ändert nur den Micro-Batch (256 statt 512) und damit die Kachelung aller
Matmuls. Attention-Kernel und KV-Cache bleiben gleich (`kld_probe.py`, Zusatz `:ubN`).

| f16-KV | Qwen3.8 KLD | Top-1 | Qwen4 KLD | Top-1 |
|---|---:|---:|---:|---:|
| Micro-Batch 256 | 0,000616 | 99,02 % | **0,016053** | 95,01 % |
| zum Vergleich: Flash Attention aus | 0,000572 | 99,05 % | 0,014956 | 95,02 % |

**Der Boden von Qwen4 ist kein KV- und kein Attention-Effekt.** Jede Änderung im Rechenweg
verschiebt etwa 5 % der Top-1-Token, auch eine, die die Attention gar nicht berührt.

Daraus folgt:

- KV-Typen lassen sich bei Qwen4 nur oberhalb dieses Bodens vergleichen: q8_0 kostet
  messbar nichts, q4_0 etwa +0,005.
- Dieselbe Streuung entsteht in Produktion bei jeder anderen Batch-Größe oder
  Server-Version. Ob sie schadet, zeigen nur Aufgaben: Qwen4 mit f16- und mit q8_0-KV
  unterscheidet sich in keiner der fünf Standard-Aufgaben (Abschnitt 5, Nachtlauf
  04./05.12.2026).

**Ursache offen.** Verdächtig ist die diskrete Expertenwahl des MoE-Routings: Kleine
Unterschiede im Hidden State kippen bei knappen Token die Top-k-Auswahl. Infrage kommen
aber auch Hyper-Connections oder die Engram-Injektion. Die Gegenprobe mit einem zweiten MoE
ist gescheitert: Das GGUF von `gemma4:26b` (128 Experten, 8 aktiv) aus Ollamas Bibliothek
rechnet in upstream-`llama-perplexity` falsch (PPL 16 114 auf WikiText). Ollama betreibt
Gemma mit eigener Engine und eigenem GGUF-Format. Das JSON liegt deshalb unter
`raw_invalid/`. Nächster Versuch: ein upstream-GGUF eines MoE ohne die übrigen
Qwen4-Besonderheiten (etwa Unsloth Gemma-4-26B-A4B oder Qwen3.6-35B-A3B) per
`import_gguf_api.py` importieren. Am saubersten ist der Vergleich mit Qwen4-27B (dicht),
sobald es erscheint.

## 4. Key-Kurtosis nach dem Protokoll der Arbeit

`scripts/run_kurtosis_qwen4.sh`: WikiText-2, erste 4 096 Token, Seed 42, Haupt- (test) und
Zweitstichprobe (validation), `--per-head --tail`. Exzess-Kurtosis (Normalverteilung = 0),
gemittelt über die Layer mit KV-Cache.

Abweichungen von der Arbeit (im JSON vermerkt): FP8-Gewichte der Qwen-Veröffentlichung
statt FP16, Rechnen in bf16, teilweise Auslagerung in den RAM, nur Layer mit KV-Cache
(16 von 64 bzw. 10 von 40).

| Modell | Key-Kurtosis Mittel | Max | Value-Kurtosis Mittel | Max | Quelle |
|---|---:|---:|---:|---:|---|
| Gemma-4-E4B | 0,92 | | 0,03 | | Arbeit |
| Mistral-7B | 7,12 | | 3,58 | | Arbeit |
| Yi-1.5-9B | 8,77 | | 2,57 | | Arbeit |
| Qwen2-7B | 19,57 | | 2,72 | | Arbeit |
| Qwen3-8B | 23,01 | | 10,88 | | Arbeit |
| **Qwen3.8-27B** test | **2,15** | 4,39 | **10,00** | 57,15 | hier |
| Qwen3.8-27B validation | 2,32 | 4,93 | 8,52 | 58,32 | hier |
| **Qwen4-35B-A3B** test | **0,11** | 0,27 | **74,59** | 562,14 | hier |
| Qwen4-35B-A3B validation | 0,12 | 0,25 | 78,44 | 551,18 | hier |

Qwen4 lädt mit `--offload-modules '\.mlp\.experts$'`: Nur die MoE-Experten (30,8 GiB FP8)
liegen im RAM, Engram-Tabelle, DeltaNet und Attention fest auf der GPU. Mit `--device auto`
brach der erste Versuch ab: Das Gated DeltaNet liest `conv1d.weight` direkt und bekam einen
Meta-Tensor.

**Keys.** Bei Qwen4 sind die Keys in allen zehn KV-Layern praktisch normalverteilt
(−0,07 bis 0,27; Anteil jenseits von 6σ 0,0002 %). Auch die Indexer-Keys der
Sparse-Attention sind flach (Mittel 0,91, Maximum 1,72). Bei Qwen3.8 liegen die Keys je
Layer zwischen 0,38 und 4,4.

**Values.** Die schweren Ränder sitzen in einzelnen Layern und Köpfen:

- Qwen3.8: Layer 43 und 59 (Value-Kurtosis 33 bzw. 57).
- Qwen4: Layer 11 (562; Werte bis ±88 bei einer Standardabweichung von 0,59), Layer 27 (108)
  und Layer 23/31/35 (≈ 20).

Das Muster spricht für wenige Token mit riesigen Values, etwa Attention-Sinks.

**Was das für die These heißt.** In der Arbeit trug die Spreizung der Key-Kurtosis von 0,9
bis 23 die Korrelation mit |ΔPPL| (Spearman ρ = 0,76; bis
23.12.2026 stand hier 0,74, der Wert des ersten Messlaufs). Beide neuen Modelle liegen am
flachen Ende. Bei q8_0 bringt die Quantisierung keinem der beiden etwas über den
Rauschboden hinaus, was die These vorhersagt. Bei q4_0 verteuern dagegen die Keys trotz
flacher Verteilung (Qwen3.8 +0,0019 über dem nofa-Boden, Values +0,0010; Qwen4 je +0,005).
Blockweise Quantisierung mit 32er-Skalen fängt Ausreißer in einzelnen Token ohnehin ab. Die
Kurtosis über alle Werte ist dafür das falsche Maß, und die Value-Ausreißer schlagen
entsprechend nicht durch.

## 5. Aufgaben (Standard-Benchmarks)

Nachtlauf 04./05.12.2026, `scripts/ollama/nacht_qwen4.sh`. Für die Benchmarks wird lm-eval
0.4.13 gegen den Bench-Container genutzt (Ollama 0.40.21, Port 11435), mit Kontext 32 768,
höchstens 4 096 neuen Token und Seed 42. Ohne Denken laufen IFEval komplett,
MMLU-Pro mit 40 je Fach, Global-MMLU de mit 285, MGSM de komplett und BBH mit 20 je
Teilaufgabe. AIME25 läuft mit Denken, Kontext 40 960 und höchstens 32 768 neuen Token.
Paarvergleich per `compare_evals.py`: gleiche Fragen, exakter McNemar-Test.

| Aufgabe (Metrik) | n | Qwen3.8 q8_0 | Qwen4 q8_0 | Qwen4 f16 | Qwen4 q8_0 − Qwen3.8 | Qwen4 q8_0 − f16 |
|---|---:|---:|---:|---:|---|---|
| IFEval (prompt strict) | 541 | 81,3 | 80,2 | 78,7 | −1,1 (p = 0,63) | +1,5 (p = 0,36) |
| IFEval (prompt loose) | 541 | 85,6 | 84,5 | 83,7 | −1,1 (p = 0,62) | +0,7 (p = 0,70) |
| MMLU-Pro | 560 | 77,9 | 78,0 | 78,0 | +0,2 (p = 1,00) | 0,0 (p = 1,00) |
| Global-MMLU de (flexible) | 285 | 89,5 | 87,4 | 89,5 | −2,1 (p = 0,29) | −2,1 (p = 0,24) |
| MGSM de, **nachbewertet** | 250 | 89,2 | 86,8 | 88,8 | −2,4 (p = 0,26) | −2,0 (p = 0,27) |
| MGSM de (flexible, lm-eval) | 250 | 83,6 | 72,4 | 72,8 | −11,2 (p < 0,001) | −0,4 (p = 1,00) |
| BBH (flexible) | 540 | 90,2 | 87,4 | 87,8 | −2,8 (p = 0,08) | −0,4 (p = 0,86) |
| AIME25, Denken an | 30 | 66,7 | 80,0 | – | +13,3 (p = 0,29) | – |

**Kein Unterschied ist signifikant**, weder zwischen den Modellen noch zwischen den
KV-Typen. Die Tendenz geht ohne Denken leicht zu Qwen3.8 (vier von fünf Aufgaben −1 bis
−3 Punkte) und mit Denken zu Qwen4. Die 95-%-Intervalle reichen bei Global-MMLU, MGSM und
BBH bis etwa −6 Punkte. Einen kleinen Rückstand ohne Denken schließen die Daten also nicht
aus, einen großen schon.

**MGSM: die Extraktion, nicht das Modell.** Der Filter `flexible-extract` nimmt die letzte
Zahl der Antwort, und sein Muster zählt auch `$$` als Zahl. Qwen4 setzt das Ergebnis in 44
von 250 Antworten in LaTeX (`$$12 + 6 = \boxed{18 \text{ Meilen}}$$`), lm-eval vergleicht dann
`$$` mit 18. Beide Modelle hängen außerdem gern eine Kontrollzeile oder einen Satz mit einer
weiteren Zahl an (`**Shiela zahlt jeden Monat 255 USD über 3 Monate.**`). Nach der
Nachbewertung kippen nur noch 13 statt 37 Fragen zugunsten von Qwen3.8, und 7 statt 9
zugunsten von Qwen4. `rescore_numeric.py` bewertet
die gespeicherten Antworten aller Läufe mit derselben Regel neu: zuerst das letzte
`\boxed{}`, sonst der letzte fette Ausdruck mit Zahl, sonst die letzte Zahl. Deutsche
Tausenderpunkte werden dabei normalisiert. Die Werte stehen im Ergebnis-JSON unter
`exact_match,boxed-fett-letzte`, die Regel unter `evals.tasks.mgsm_native_cot_de.nachbewertung`.
BBH hat das Problem nicht (keine LaTeX-Reste in den Extraktionen).

**Laufzeit.** Qwen4 war bei MMLU-Pro (14 gegen 36 min), BBH (15 gegen 31) und MGSM (5,5
gegen 9,6) deutlich schneller. Das liegt an der Antwortlänge, nicht am Decode: Bei
MMLU-Pro antwortet Qwen4 im Median mit 458 Zeichen, Qwen3.8 mit 1 567. Bei IFEval schreibt
Qwen4 länger (Median 1 393 gegen 796 Zeichen), dort brauchen beide etwa 30 min. Bei AIME
mit Denken brauchte Qwen4 24 min, Qwen3.8 27.

Rohdaten: `raw/*nacht-q38-q8_*`, `raw/*nacht-q4-q8_*`, `raw/*nacht-q4-f16_*`,
`raw/*-aime_*`. Die Antworten von lm-eval liegen lokal unter `raw/evals/` (gitignored,
etwa 13 MB je Lauf).

### 5.1 Herstellerangaben im Vergleich

Die Modellkarte von `Qwen/Qwen4-35B-A3B` zeigt die Werte nur als Bild (`score.png`),
abgelesen am 05.12.2026. Laut Karte rechnet das Modell standardmäßig mit Denken auf Stufe
`high`, die Gewichte liegen in BF16. Welche Einstellungen für die Tabelle galten, steht nicht
dabei.

| Benchmark (Art) | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.8-27B | Qwen4 − 3.8-27B |
|---|---:|---:|---:|---:|
| DeepSWE v1.1 (Software Engineering) | 61,8 | 58,7 | 42,2 | +19,6 |
| Terminal Bench 4.1 (Terminal-Agent) | 21,2 | 24,2 | 5,6 | +15,6 |
| APEX Agents v1.1 (Agent-Aufgaben) | 59,0 | 61,0 | 47,5 | +11,5 |
| AutomationBench-AA | 57,9 | 55,9 | 48,2 | +9,7 |
| NL2Repo (Repository) | 51,7 | 48,1 | 42,3 | +9,4 |
| Work360 (Berufsarbeit) | 42,9 | 43,7 | 37,1 | +5,8 |
| AA-Briefcase v1.1 (Elo) | 1 486 | 1 567 | 1 391 | +95 |
| HealthBench Professional | 47,4 | 34,8 | 29,8 | +17,6 |
| FrontierCode-AA 2.0 | 16,1 | 27,1 | 14,9 | +1,2 |
| GPQA (Wissen, Reasoning) | 86,9 | 91,7 | 89,2 | **−2,3** |
| Chartography (Diagramme) | 27,8 | 24,6 | 27,8 | 0,0 |
| VideoIndex (Video) | 52,9 | 51,4 | 51,9 | +1,0 |

Der Vorsprung liegt fast nur bei Agentik und Coding mit Werkzeugen. Bei Wissen und Reasoning
(GPQA) liegt Qwen3.8-27B vorn, bei Bild und Video gleichauf. Unsere Batterie deckt nur
diese zweite Gruppe ab, und dort finden wir dasselbe wie der Hersteller. Die Messungen
widersprechen den Angaben also nicht, sie messen etwas anderes.

Offen bleibt, ob der Agentik-Vorsprung mit Q4-Gewichten und ohne Denken erhalten bleibt.
So läuft der Pool `local`. Qwen4 reagiert stärker auf numerische Änderungen (§ 1, Punkt 1),
und in langen Agentenschleifen summieren sich kleine Fehler. Zwei Messwerte würden im
Agentenbetrieb für Qwen4 sprechen:
- Der Prefill ist bei 131k um 53 % schneller.
- Die Antworten sind kürzer.

### 5.2 Agentik-Test (SWE-bench Verified, 05./06.12.2026)

Echte Repo-Aufgaben aus SWE-bench Verified: 50 feste Aufgaben, Seed 42
(`agentik/instanzen.txt`). Bearbeitet werden sie mit mini-swe-agent 2.4.6, das per
Tool-Call ein Bash-Werkzeug aufruft. Erlaubt sind höchstens 250 Schritte je Aufgabe, in der
Probe waren es 100. Bewertet wird mit
der offiziellen SWE-bench-Harness, gepaart auf denselben Aufgaben. Skripte und Ablauf:
`scripts/agentik/README.md`.

**Einstellungen.** Beide Modelle laufen so wie der Pool `local`: Q4-Gewichte, KV q8_0,
ein Slot, Kontext 131k, ohne Denken (`think: false`). Das Sampling ist bei beiden Qwens
Empfehlung für den Modus ohne Denken. Für Qwen3.8 steht sie so in der Produktion
(ai-stack#164), für Qwen4 auf der Modellkarte. mini-swe-agent schickt keine eigenen
Sampling-Werte, es gilt also das Modelfile der Test-Tags.

| | Qwen4 (`qwen4-ud:35b-a3b-swe`) | Qwen3.8 (`qwen3.8:27b-swe`) |
|---|---|---|
| temperature / top_p / top_k / min_p | 0.7 / 0.8 / 20 / 0 | 0.7 / 0.8 / 20 / 0 |
| presence / repetition penalty | 1.5 / 1.0 | 1.5 / 1.0 |
| MTP-Entwürfe | 4 (wie Nachtlauf) | 3 (wie Produktion) |

**Vorbehalt: Wir testen anders als der Hersteller.**

| | Hersteller | wir |
|---|---|---|
| Denken | an, Stufe `high` | aus |
| Preset | für Denken (T 1.0, top_p 0.95, presence 0) | ohne Denken |
| Gewichte | BF16 | Q4 |
| Agent | eigene Harnesses, teils bis 150 Runden | mini-swe-agent, 250 Schritte |

Was daraus folgt, hängt vom Ergebnis ab:
- **Kein Vorsprung für Qwen4:** Damit ist er noch nicht widerlegt. Vor dem Verwerfen folgt
  derselbe Test in der Form des Pools `agent`, also mit Denken und dem Preset dafür.
- **Vorsprung für Qwen4:** Dann bleibt offen, ob er mit Denken noch wächst.

**Probe, 05.12.2026 17:50–18:16:** drei Aufgaben je Modell, höchstens 100 Schritte.
- Beide Modelle lösen `astropy-14508`: Qwen4 nach 42 Schritten, Qwen3.8 nach 25.
- An `django-11734` und `pylint-7080` laufen beide in die Grenze und geben einen leeren
  Patch ab. Qwen4 debuggte bei Schritt 100 noch zielgerichtet.
- **Der folgende Befund hielt im Hauptlauf nicht.** Dort ist Qwen4 pro Modellaufruf
  schneller als Qwen3.8 (siehe Ergebnis unten). Die Probe zeigte das Gegenteil, und das
  lag an diesen drei Aufgaben. Die Ursache ist nicht geklärt.
  Ein Schritt kostet bei Qwen4 etwa 3,3 s, bei Qwen3.8 etwa 2 s. Qwen4 ist pro Schritt
  also langsamer, obwohl es nur 3B aktive Parameter hat. Die Zerlegung über alle 461
  Modellaufrufe stammt aus den Zeitstempeln der Trajektorien; die Befehle selbst brauchen
  bei beiden im Median 0,2–0,3 s:

  | | Qwen4 | Qwen3.8 |
  |---|---:|---:|
  | Modellaufruf, Median / Mittel | 1,7 / 2,7 s | 1,2 / 1,5 s |
  | Ausgabe-Token je Modellsekunde | 57 | 117 |
  | Aufrufe bis 5 s: Median Zeit bei Median Ausgabe | 1,53 s bei 63 Token | 1,24 s bei 128 Token |
  | Aufrufe über 5 s (Anteil an der Modellzeit) | 28 von 239 (39 %) | 0 von 222 |

  Qwen4 schreibt pro Schritt nicht mehr. Es hat zwei andere Kosten:
  - Auch kurze Antworten kosten etwa 1 s mehr.
  - Die langen Antworten (900–1 400 Token) laufen mit nur etwa 70 Token/s. Für Qwen4
    allein, ohne Agentenschleife, maß der Nachtlauf bei 32k 123 Token/s.

  An einer vollen Neuverarbeitung des Prompts liegt es nicht: Die langsamen Aufrufe
  bekamen nur 29–1 238 neue Prompt-Token. Verdächtig sind die MTP-Entwürfe (4 statt 3,
  bei Code und Tool-JSON womöglich oft verworfen) und Kosten je Anfrage der
  Hybrid-Architektur mit Engram-Tabelle im RAM. Gemessen ist keins von beiden.
- Mehr Schritte braucht Qwen4 nur bei der einen Aufgabe, die beide lösten (42 gegen 25).
  Es las dabei mehr Code, der Prompt wuchs auf 28 900 statt 11 400 Token. Das ist ein
  Einzelfall und noch kein Muster. Alle drei Aufgaben sind als „15 min – 1 hour“
  eingestuft.
- Die Grenze hätte das Ergebnis bestimmt, nicht das Modell. Der Hauptlauf nutzt deshalb
  den Standard von mini-swe-agent, 250 Schritte. Die beiden Aufgaben, die an der Grenze
  scheiterten, wiederholt er.
- `think: false` kommt an: Keine Antwort enthält einen Denkteil (`reasoning_content` oder
  `<think>`).
- Jedes Docker-Abbild braucht etwa 3,4 GB eigenen Platz, 4,0 bis 4,2 GB samt gemeinsamer
  Schichten.

**Ergebnis Hauptlauf, 06.12.2026 01:37–06:45:** alle 50 Aufgaben, 250 Schritte. Fünf
Blöcke zu zehn Aufgaben, jedes Modell rechnet einen Block ganz, dann das andere. Der Lauf
brauchte rund 5 h samt Bewertung und Download der Abbilder. Die Zahlen kommen aus
`vergleich.py` und `auswertung.py`; die Werte je Aufgabe stehen in
`agentik/<q4|q38>/aufgaben.json`.

| | Qwen4 | Qwen3.8 |
|---|---:|---:|
| gelöst | **36 von 50** | **37 von 50** |
| abgegeben, aber falsch | 9 | 9 |
| an der Grenze von 250 Schritten | 5 | 4 |
| Schritte je gelöster Aufgabe, Median | 40 | 27 |
| Dauer je Aufgabe, Median | 1,4 min | 0,8 min |
| Dauer je gelöster Aufgabe (Summe ÷ gelöst) | 3,2 min | 2,5 min |
| Modellaufrufe mit gemessener Zeit (alle: 3 675 / 2 757) | 3 623 | 2 707 |
| Modellaufruf, Median / Mittel | 0,8 / 1,3 s | 1,2 / 1,5 s |
| Ausgabe-Token je Modellsekunde | 125 | 106 |
| Aufrufe über 5 s (Anteil an der Modellzeit) | 86 (13 %) | 5 (1 %) |

- **Kein Vorsprung.** Nur Qwen4 löst 6 Aufgaben, nur Qwen3.8 7; McNemar exakt p = 1,0.
  Das exakte 95-%-Intervall für den Unterschied reicht von −16 bis +13 Punkte. Ein
  Vorsprung wie beim Hersteller (DeepSWE +19,6, andere Aufgaben, mit Denken, BF16) ist für
  unseren Betrieb damit ausgeschlossen.
- **Qwen4 ist pro Aufruf schneller, braucht aber mehr Aufrufe.** Es liest mehr und probiert
  länger, und das kostet mehr Zeit, als die schnelleren Aufrufe sparen. Lange Ausgaben
  über 5 s schreibt fast nur Qwen4.
- **Verlauf über die Blöcke:** In den ersten 20 Aufgaben stand es 15 zu 11 für Qwen4, nach
  40 Aufgaben 27 zu 27. Ein früher Vorsprung bei 20 Aufgaben ist Rauschen. Das ist der
  Grund für die 50 Aufgaben.
- **Wie die Aufgaben verloren gehen, auf denen nur einer scheitert:**
  - Qwen4 scheitert an 7 solchen Aufgaben, davon 4 an der Schrittgrenze.
  - Qwen3.8 scheitert an 6, davon 4 mit einem abgegebenen, aber falschen Patch.

  Qwen3.8 gibt also eher zu früh ab, Qwen4 sucht eher zu lange. Bei so wenigen Fällen ist
  das ein Hinweis, kein Befund.
- **Nach Schwierigkeit** (Feld `difficulty` des Datensatzes):

  | Schwierigkeit | Aufgaben | Qwen4 | Qwen3.8 |
  |---|---:|---:|---:|
  | unter 15 min | 22 | 19 | 17 |
  | 15 min – 1 h | 20 | 13 | 16 |
  | 1–4 h | 8 | 4 | 4 |

- **Störungen, alle behoben und nachgeholt:**
  - Ein Abbild kam nicht in den 120 s an, die mini-swe-agent standardmäßig lässt
    (matplotlib-25479). Jetzt sind es 1 800 s.
  - Das GPU-Tor meldete einmal kurz „zu“. Jetzt fragt der Lauf vor einem Abbruch zweimal.
  - `status.py` zählte Nachrichten statt Modellaufrufe. Das hätte nach einer Pause
    Aufgaben wiederholt, die schon an der Grenze waren.
- **Kontext:** Bei einer Aufgabe war der Kontext von 131k voll (Qwen4, django-11734, ohnehin
  an der Schrittgrenze). Ihre letzten 11 Aufrufe lagen zwischen 128 000 und 131 015 Token.
  Ollama kürzt dann den Verlauf vorn. `auswertung.py` zählt das seit dem 06.12.2026.

**Lauf mit Denken, gestartet 06.12.2026** (Entscheidung des Menschen im Chat, 06.12.2026:
alle 50 Aufgaben noch einmal, Werte aus den Modellkarten). Dieselben 50 Aufgaben, beide
Modelle, Ergebnisse in `agentik_denken/`. Die Karten von `Qwen/Qwen4-35B-A3B` und
`Qwen/Qwen3.8-27B` (gelesen 06.12.2026) nennen für das Denken dieselben Werte:

| | Qwen4 (`qwen4-ud:35b-a3b-swe-denken`) | Qwen3.8 (`qwen3.8:27b-swe-denken`) |
|---|---|---|
| temperature / top_p / top_k / min_p | 1.0 / 0.95 / 20 / 0 | 1.0 / 0.95 / 20 / 0 |
| presence / repetition penalty | 0 / 1.0 | 0 / 1.0 |
| Denkstufe, Standard der Karte | `high` | `xhigh` |
| frühere Denkblöcke im Verlauf | ja, Standard der Karte | ja, Standard der Karte |
| Kontext, MTP-Entwürfe | 131k, 4 | 131k, 3 |

- **Gemessen vor dem Start**, Einzelheiten in `scripts/agentik/README.md`:
  - Qwen3.8 bekommt `xhigh` nur, wenn es ausdrücklich gesetzt ist. Mit `think: true` setzt
    Ollama keine Anweisung zur Stufe, das entspricht `medium`.
  - Frühere Denkblöcke kommen in Ollama tatsächlich in den Prompt zurück.
- **Der Pool `agent` weicht von den Karten ab** (`ai-stack/config/litellm-config.yaml`,
  gelesen 06.12.2026):
  - T 0.6 statt 1.0.
  - Presence 1.5 statt 0. Der Wert kommt aus dem Modelfile des Tags, sofern der Client
    keinen eigenen schickt.
  - Keine Denkstufe, also `medium` statt `xhigh`.

  Der Test folgt den Karten, nicht dem Pool. Seit 07.12.2026 folgt auch der Pool den Karten
  (ai-stack#212):
  - Tag `qwen3.8:27b-ctx256k-denken` mit dem Denk-Preset, dazu `think: xhigh`.
  - Ein Hook verwirft Sampling- und Denkwerte, die der Client mitschickt. Das war nötig, weil
    eine temperature vom Client sonst gewinnt: gemessen kam `temp = 0.000` an.

  (Bis 07.12.2026 stand hier: „Ob der Pool angeglichen wird, ist eine eigene Entscheidung.“)
- **Voller Kontext bricht mit Denken ab** (gemessen 06.12.2026): Qwen3.8 erreichte bei
  django-11734 nach 137 Aufrufen 130 462 von 131 072 Token. Ollama 0.40.21 kürzte den
  Verlauf vorn, verlor dabei die letzte Nutzernachricht und antwortete mit HTTP 500
  „no user query found in messages“. Ohne Denken hatte Qwen4 an derselben Decke
  weitergearbeitet. Der Abbruch zählt als `KontextVoll`, endgültig wie die Schrittgrenze,
  und wird nicht wiederholt, weil das bei Temperatur 1 nur neu würfeln würde (Entscheidung
  des Menschen im Chat, 06.12.2026). Im Pool `agent` liegt die Decke bei 262k.

  Der volle Kontext zeigt sich auch ein zweites Mal anders: Der Prompt passt noch, das
  Denken aber nicht mehr in den Rest. Dann endet jede Antwort mit `finish_reason=length` bei
  genau 131 072 Token ohne Befehl, und mini-swe-agent bricht nach drei solchen Antworten mit
  `RepeatedFormatError` ab. So endeten bei Qwen3.8 django-15503 (Prompt 121 087 Token,
  Antworten je rund 10 000), seaborn-3069 und sphinx-9229. `auswertung.py` zählt diese Fälle
  seit dem 06.12.2026 abends als `KontextVoll`, `decke.py` nimmt sie in den 262k-Nachtrag.
  (Bis dahin galt nur der HTTP 500 als voller Kontext; django-15503 wäre beim Nachtrag
  durchgefallen, weil sein Prompt unter der 95-%-Schwelle lag.)
- **Zwei Nachträge, gelaufen 06./07.12.2026, Ergebnisse am Ende des Abschnitts**
  (Entscheidung des Menschen im Chat, 06.12.2026; `swe_kette.sh`, Einzelheiten in
  `scripts/agentik/README.md`; bis 07.12.2026 stand hier „Zwei Nachträge folgen“):
  - Qwen4 mit Denkstufe `xhigh` auf allen 50 Aufgaben, gepaart gegen `high`. Nur die
    Fehlschläge zu wiederholen, hätte bei Temperatur 1 schon durch Nachwürfeln Treffer
    gebracht.
  - Beide Modelle mit 262k Kontext wie im Pool `agent`, nur auf den Aufgaben an der
    131k-Decke: django-11734, seaborn-3069, sphinx-9229, django-15503. Ein Versuch je
    Aufgabe, also ein Hinweis, kein Messwert.

**Ergebnis mit Denken** (Lauf am 06.12.2026 bis 22:24, mit Pausen für ComfyUI-Renders und
den Umbau der Skripte;
`agentik_denken/`, Auswertung per `auswertung.py --run denken`):

| | Qwen4 (`high`) | Qwen3.8 (`xhigh`) |
|---|---:|---:|
| gelöst | **44 von 50 (88 %)** | **39 von 50 (78 %)** |
| abgegeben, falsch | 6 | 7 |
| an der Schrittgrenze | 0 | 0 |
| Kontext voll, Abbruch | 0 | 4 |
| Dauer gesamt (Summe der Aufgaben) | 129 min | 347 min |
| Dauer je Aufgabe, Median | 1,8 min | 4,9 min |
| Dauer je gelöster Aufgabe | 2,9 min | 8,9 min |
| Schritte je gelöster Aufgabe, Median | 24 | 43 |
| Ausgabe-Token je Schritt | 364 | 724 |
| Ausgabe-Token je Modellsekunde | 121 | 100 |

- **Gegeneinander nicht belegt:** Nur Qwen4 löst 7 Aufgaben, nur Qwen3.8 2; McNemar exakt
  p = 0,18. Der Abstand von 10 Punkten liegt in der Richtung, die der Hersteller für Agentik
  angibt, ist mit 50 Aufgaben aber nicht von Zufall zu trennen.
- **Gegen den eigenen Lauf ohne Denken** (dieselben 50 Aufgaben, gepaart):

  | | ohne Denken | mit Denken | nur mit | nur ohne | p |
  |---|---:|---:|---:|---:|---:|
  | Qwen4 | 36 | 44 | 8 | 0 | 0,008 |
  | Qwen3.8 | 37 | 39 | 9 | 7 | 0,80 |

  Qwen4 profitiert deutlich und verliert durch das Denken keine Aufgabe. Bei Qwen3.8 heben
  sich Gewinne und Verluste fast auf.
- **Qwen4 wird mit Denken zielstrebiger:** Je gelöster Aufgabe braucht es im Median 24
  Schritte statt 40 ohne Denken. Qwen3.8 geht den umgekehrten Weg, 43 statt 27, und schreibt
  je Schritt doppelt so viele Token wie Qwen4. Zusammen ergibt das fast die dreifache Zeit.
- **Wie die Aufgaben verloren gehen, auf denen nur einer scheitert:**
  - Qwen3.8 an 7: 3 am vollen Kontext (django-15503, seaborn-3069, sphinx-9229), 4 mit
    falschem Patch.
  - Qwen4 an 2, beide mit falschem Patch (django-11532, pytest-10356).

  Mit 262k löste Qwen3.8 alle vier Deckenaufgaben (Nachtrag unten), es steht dann 44 zu 43.
  (Bis 07.12.2026 stand hier: „Ob die Kontext-Abbrüche mit 262k gelöst würden, zeigt der
  Nachtrag.“)
- **Nach Schwierigkeit:**

  | Schwierigkeit | Aufgaben | Qwen4 | Qwen3.8 |
  |---|---:|---:|---:|
  | unter 15 min | 22 | 21 | 18 |
  | 15 min – 1 h | 20 | 18 | 17 |
  | 1–4 h | 8 | 5 | 4 |

- **Verlauf über die Blöcke:** nach 20 Aufgaben 16 zu 16, nach 30 25 zu 24, nach 40 34 zu 32,
  nach 50 44 zu 39. Der Abstand entstand im letzten Block, auch das spricht gegen
  Überinterpretation.

**Nachtrag 262k** (07.12.2026, 07:01 bis 08:04; `q4k`, `q38k`, Auswertung per
`auswertung.py --modelle q4k q38k --kontext 262144`). Ein Versuch je Aufgabe, beide Modelle
ganz auf der GPU (`ollama ps`: 100 % GPU).

| Aufgabe | Qwen4 131k | Qwen4 262k | Qwen3.8 131k | Qwen3.8 262k | Qwen3.8 262k, Token max. |
|---|---|---|---|---|---:|
| django-11734 | falsch | falsch | Kontext voll | **gelöst** | 121 833 |
| seaborn-3069 | gelöst | gelöst | Kontext voll | **gelöst** | 132 621 |
| sphinx-9229 | gelöst | gelöst | Kontext voll | **gelöst** | 81 272 |
| django-15503 | gelöst | gelöst | Kontext voll | **gelöst** | 64 250 |

- Qwen3.8 brauchte auf den vier Aufgaben 45 min und im Median 101 Schritte, Qwen4 10 min
  und 32 Schritte.
- Nur seaborn-3069 kam über 131k hinaus. Die anderen drei blieben diesmal darunter, der
  zweite Versuch verlief also kürzer. Der Nachtrag zeigt, dass Qwen3.8 diese Aufgaben löst,
  wenn die Decke es nicht abschneidet. Ob 262k beim selben Verlauf wie am Vorabend gereicht
  hätten, misst ein einzelner Versuch nicht.
- Zusammengesetzt, wie im Pool `agent` (46 Aufgaben aus dem Lauf mit 131k, die vier
  Deckenaufgaben mit 262k):

  | | gelöst | nur dieses Qwen4 | nur Qwen3.8 | p gegen Qwen3.8 |
  |---|---:|---:|---:|---:|
  | Qwen4 `high` | 44 | 4 | 3 | 1,0 |
  | Qwen4 `xhigh` | 49 | 7 | 1 | 0,07 |
  | Qwen3.8 `xhigh` | 43 | | | |

  Qwen4 mit `high` lief auf seinen 131k nie voll; seine Werte mit 262k auf den vier
  Aufgaben sind nur ein zweiter Wurf und gehen hier nicht ein.

**Nachtrag `xhigh`** (06.12.2026, 22:24, bis 07.12.2026, 07:01, mit Pausen für
ComfyUI-Renders; `q4x`, Auswertung per `auswertung.py --modelle q4x q4` und `q4x q38`):

| | Qwen4 `xhigh` | Qwen4 `high` | Qwen3.8 `xhigh` |
|---|---:|---:|---:|
| gelöst | **49 von 50 (98 %)** | 44 | 39 |
| abgegeben, falsch | 0 | 6 | 7 |
| Kontext voll, Abbruch | 1 | 0 | 4 |
| Dauer gesamt (Summe der Aufgaben) | 259 min | 129 min | 347 min |
| Dauer je gelöster Aufgabe | 5,3 min | 2,9 min | 8,9 min |
| Schritte je gelöster Aufgabe, Median | 41 | 24 | 43 |
| Ausgabe-Token je Schritt | 469 | 364 | 724 |
| Ausgabe-Token je Modellsekunde | 135 | 121 | 100 |

- **Gegen `high`:** nur `xhigh` 6 (django-11400, -11532, -11734, -12325, matplotlib-25479,
  pytest-10356), nur `high` 1 (astropy-13398); p = 0,125. Darunter sind beide Aufgaben, die
  Qwen4 mit `high` als einziges Modell verlor.
- **Gegen Qwen3.8 bei 131k:** 11 zu 1, p = 0,006. Vier der elf sind die Deckenaufgaben von
  Qwen3.8; zusammengesetzt mit 262k bleibt 49 zu 43 (Tabelle oben).
- **Kein falscher Patch:** Die einzige ungelöste Aufgabe, astropy-13398, endete an der
  131k-Decke (`RepeatedFormatError` am Kontextende, gezählt als `KontextVoll`). Mit 262k ist
  sie nicht gerechnet, weil `decke.py` nur `q4` und `q38` prüfte.
- **Nach Schwierigkeit:** unter 15 min 22 von 22, 15 min – 1 h 20 von 20, 1–4 h 7 von 8.

## 6. Abgleich mit der Masterarbeit: wo liegt der Sweet Spot?

Die Arbeit hält die Gewichte in FP16 und quantisiert nur den Cache (HQQ, Gruppen zu 64,
per-Token). Produktion hält die Gewichte in 4 Bit, und das bleibt so, weil genauere Gewichte
nicht auf die Karte passen. Gemessen ist hier deshalb das, was für die Entscheidung zählt:
was der KV-Typ **zusätzlich** zu den 4-Bit-Gewichten kostet. Referenz ist dabei dasselbe GGUF
mit f16-KV. Wie weit 4-Bit-Gewichte vom eigentlichen Modell entfernt liegen, ist nicht
gemessen. Ebenso offen ist, ob sich beide Fehler verstärken; die Arbeit lässt das ausdrücklich
offen (Abschnitt „Gewichte in voller Präzision“).

**Regime-Vorhersage an zwei neuen Modellen.** Qwen3.8 (κ̄ = 2,15) und Qwen4 (κ̄ = 0,11)
fallen beide ins niedrige Regime (κ̄ < 3). Bisher stützte sich dieses Regime nur auf
Gemma-4-E4B, und die Arbeit empfiehlt dafür INT4. Weil beide Modelle nicht in die Suche
nach dem Prädiktor eingingen, ist das genau die Vorhersage an fremden Modellen, die der
Arbeit nach eigener Aussage fehlt. Ergebnis auf KLD-Ebene:

- q8_0 ist bei beiden verlustfrei, wie H1 vorhersagt. Bei Qwen3.8 bleibt es auf dem Boden,
  bei Qwen4 ändert es in keiner Aufgabe etwas.
- q4_0 kostet wenig: bei Qwen3.8 KLD 0,0032 (Top-1 97,6 %), bei Qwen4 +0,005 über dem
  Boden.
- Auf Aufgaben-Ebene ist q4_0 nicht geprüft. Needle, Multi-Needle und die Wörtlich-Probe
  bestand Qwen3.8 mit q4_0 bis 260 809 Token fehlerfrei (`results/ollama_probe`,
  27.08.2026, 19 Zellen).

Einschränkung: Die Kurtosis stammt aus FP8-Gewichten unter HF, nicht aus dem Q4-GGUF.
Quantisierte Gewichte erzeugen andere Keys, und die Arbeit verlangt dafür eine neue
Erhebung. Die KLD-Werte stammen dagegen aus den Q4-Gewichten.

**Mechanismus: Achse und Gruppe.** llama.cpp quantisiert `q8_0` und `q4_0` in Blöcken zu 32
Werten entlang der Head-Dimension eines Tokens. Das entspricht der per-Token-Achse der Arbeit
(HQQ `axis = 1`), mit halb so großen Gruppen und symmetrisch ohne Nullpunkt. Laut Arbeit
scheitert diese Achse nur an festen Ausreißerkanälen in den Keys. Die gibt es hier nicht
(Abschnitt 4), deshalb trägt per-Token. Zwei Beobachtungen passen zum Mechanismus („welche
Werte sich einen Skalierungsfaktor teilen“):

- Bei Qwen3.8 kosten die Keys auch hier mehr als die Values (q4_0 nur Keys 0,0025, nur
  Values 0,0016), wenn auch weit entfernt vom Faktor 3 000 bei Qwen3-8B.
- Die Value-Ausreißer von Qwen4 (κ̄ 74,6) sitzen in einzelnen Token, wie bei
  Attention-Sinks. Eine per-Token-Gruppe hält einen solchen Ausreißer in seinem eigenen Block.
  Entsprechend kostet q4_0 nur auf den Values nicht mehr als nur auf den Keys
  (0,0196 gegen 0,0198).

**Key-Bias.** Keines der beiden Sprachmodelle hat einen Bias der Key-Projektion (GGUF-Kopf,
gelesen 05.12.2026; einzige Bias-Tensoren sind `ssm_dt.bias` der DeltaNet-Schichten). Der
Fehlermodus von Qwen2-7B ist damit ausgeschlossen. Er wöge bei `q4_0` sogar schwerer als bei
HQQ, weil `q4_0` keinen Nullpunkt hat, der einen konstanten Versatz auffangen könnte.

**Kreuzungspunkt.** Die Arbeit sagt voraus: Mit 4-Bit-Gewichten rückt der Punkt, an dem der
Cache die Gewichte einholt, in das Kontextfenster (H4a gilt nur bei FP16-Gewichten).
Rechnung aus der Architektur, mit den Gewichten, die tatsächlich auf der GPU liegen:

| | Gewichte GPU | KV je Token f16 / q8_0 / q4_0 | Kreuzung f16 / q8_0 / q4_0 | KV bei 262k q8_0 / q4_0 |
|---|---:|---|---|---:|
| Qwen3.8 | 15 339 MiB | 64 / 34 / 18 KiB | **245k** / 462k / 873k | 8 704 / 4 608 MiB |
| Qwen4 | 23 291 MiB | 20 / 10,6 / 5,6 KiB | 1,19 Mio. / 2,2 Mio. / 4,2 Mio. | 2 720 / 1 440 MiB |

Bei Qwen3.8 trifft die Vorhersage ein: Mit f16-KV überholt der Cache die Gewichte bei 245k,
also innerhalb des Fensters von 262k. Dass das erst so spät geschieht und nicht wie in der
Schätzung der Arbeit bei 28–69k, liegt am Hybridaufbau: Nur 16 von 64 Schichten tragen einen
Cache. Das ist das architektonische Hinausschieben, das die Arbeit für Gemma beschreibt. Bei
Qwen4 erreicht der Cache die Gewichte praktisch nie, denn dort ist das Gewicht der Engpass.

**Durchsatz (H6).** Unter HQQ kostete die Quantisierung im Decode bis zu 162 % Zeit je Token.
Die Arbeit vermutete, fusionierte Kernel könnten das senken. llama.cpp bestätigt das: Bei
Qwen3.8 und 131k kostet q4_0 gegenüber q8_0 3,8 %, und f16 ist sogar langsamer als q8_0
(61,7 gegen 79,5 tok/s; `results/ollama_probe`, 27.08.2026). Im Produktionsstack ist
KV-Quantisierung damit nahezu kostenlos.

**Folgerung: der Sweet Spot je Modell** (Gewichte fest in 4 Bit):

- **Qwen3.8: Der KV-Typ ist der Hebel.** Mit q8_0 belegt Ollama bei 262k 29 530 MiB
  (gemessen 08.12.2026). Das läuft (Produktion), überbucht die Karte aber, sobald neben dem
  Desktop der Embedder lädt (Nachtrag 10.12.2026; bis dahin: „lässt keinen Platz für den Embedder“).
  q4_0 senkt den Bedarf auf gerechnet etwa 25 000 MiB (beide KV-Puffer
  auf 18 statt 34 KiB je Token), kostet im Decode rund 4 % und an KLD 0,0032. Dafür spricht die
  Regime-Empfehlung der Arbeit. (Bis 08.12.2026 stand hier für q8_0 „gerechnet etwa
  27 500 MiB“ und für q4_0 „gerechnet etwa 23 400 MiB“.)
  **Kandidat: Q4_K_M + q4_0-KV + 262k.** Vor dem Umstellen braucht es die Benchmarks mit
  q4_0.
- **Qwen4: Der KV-Typ ist kein Hebel.** Bei 262k spart q4_0 nur 1,3 GB, über einem
  KLD-Boden, der ohnehin schon hoch ist. Den Platz fressen die Gewichte (23,3 GB GPU, dazu
  11 GB Engram im RAM). **q8_0 bleibt richtig**. (Bis 10.12.2026
  stand hier weiter: „und 262k gehen nur ohne Embedder daneben“, siehe Nachtrag im Kopf.)
- Nach der Arbeit wäre „Keys q8_0, Values q4_0“ die feinere Wahl, weil der Schaden auf der
  Key-Seite sitzt. Ollama kennt aber nur einen KV-Typ für beide (`OLLAMA_KV_CACHE_TYPE`),
  und der gilt für den ganzen Container. Ein Wechsel auf q4_0 trifft deshalb auch
  `gemma4:26b` (SFO), dessen Kurtosis nicht gemessen ist.
- Offen bleibt die Frage aus dem Ausblick der Arbeit: Verändert sich die Kurtosis mit der
  Sequenzlänge? Auch hier ist sie nur an 4 096 Token erhoben, betrieben wird bis 262k.

## 7. Experten im RAM statt im VRAM (Recherche 05.12.2026)

**Aufbau von Qwen4** (GGUF-Kopf): 40 MoE-Schichten mit je 256 Experten, davon 8 aktiv,
dazu ein geteilter Experte. Von 23,0 GiB Netz sind **20,4 GiB Experten**, der Rest
(Attention, DeltaNet, geteilter Experte, Embeddings) 2,6 GiB. Pro Token liest das Modell
8 × 40 Expertenblöcke zu je etwa 2 MiB, zusammen rund 650 MiB.

**Warum Ollama alles in den VRAM legt:** Der Router wählt in jeder Schicht für jedes Token
neu. Experten sind auch keine Fachgebiete wie „Coding“; die Literatur findet kaum
Spezialisierung nach Domäne, eher nach Syntax oder feinen Teilaufgaben
([Mixtral](https://arxiv.org/pdf/2401.04088), [Herbst et al. 2026](https://arxiv.org/html/2604.02178v1)).
Über einen Text hinweg kommen in jeder Schicht viele Experten dran. Passt alles auf die
Karte, ist „alles im VRAM“ die schnellste Anordnung. Ollama hat keinen eigenen Schalter,
das bewusst anders zu machen (die Umgebungsvariablen von llama.cpp reicht es durch, § 7.1): Der PR für `num_cpu_moe` ([ollama#16688](https://github.com/ollama/ollama/pull/16688))
wurde am 29.06.2026 ohne Merge geschlossen, das Issue
([ollama#11772](https://github.com/ollama/ollama/issues/11772)) ist offen (beides geprüft
05.12.2026 per `gh`). Passt ein Modell nicht, lagert Ollama laut Sekundärquellen zuerst
Experten aus. Dazu passt der f16-Lauf bei 262k: 2,5 GiB Gewichte im RAM, Decode nur
−7 %, Prefill −33 %.

**llama.cpp kann es, auch unser Stand b12973** (`--help`, geprüft 05.12.2026):

- `--cpu-moe` bzw. `--n-cpu-moe N` legt die Experten (aller bzw. der ersten N Schichten)
  in den RAM und rechnet sie auf der CPU.
- `--moe-cache-mib N` hält die häufig gebrauchten davon in einem GPU-Cache.
- `--moe-cache-cpu-share` legt fest, welcher Anteil der Fehltreffer auf der CPU gerechnet
  statt hochgeladen wird.

So laufen MoE-Modelle auf 12-GB-Karten. Bei Qwen4 blieben auf der GPU nur 2,6 GiB Netz plus
KV-Cache. Der Preis ist Tempo:

- Fehlt ein Experte im Cache, wird er über PCIe 4.0 x8 geholt (theoretisch 15,75 GB/s)
  oder von der CPU gerechnet (Ryzen 9 7950X3D, DDR5-6000, 96 GB).
- Caches mit LRU treffen in der Literatur bei 15–45 % Cache-Größe 60–88 % der Experten,
  bessere Vorhersage 85–97 % ([SeqMoE](https://arxiv.org/pdf/2609.12978)).
- Ein Bericht nennt für eine 5090 67,8 tok/s mit `--cpu-moe` plus Cache gegen 30,8 tok/s
  ohne Cache (Modell und Aufbau dort anders, zweite Hand:
  [developersdigest](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026)).
- Für den Prefill lädt llama.cpp die Experten je Micro-Batch auf die GPU (`--op-offload`).
  Bei 20 GiB je Durchgang würde der Prefill bei langem Kontext zum Engpass. Das ist
  gerechnet, nicht gemessen.

**Wofür es sich lohnen würde:** nicht für Tempo, denn bei Q4 passt Qwen4 ganz auf die
Karte. Lohnen würde es sich für frei werdenden VRAM, also für einen der folgenden Zwecke:

- genauere Gewichte (Q5/Q6 mit Experten im RAM)
- längeren Kontext: Qwen4 kann 1 Mio. Token, und der KV-Cache wäre dabei mit q8_0 nur
  10,6 GiB groß (2 720 MiB × 4; bis 23.12.2026 stand hier 10,4)
- Embedder und Chatmodell gleichzeitig

Gemessen ist davon nichts.

### 7.1 Womit testen, womit betreiben (Recherche 05.12.2026)

**Ollama reicht die Schalter vermutlich schon durch.** Ollama ist Open Source (MIT,
[github.com/ollama/ollama](https://github.com/ollama/ollama)).

- Version 0.40.21 bringt llama.cpp **b12973** mit (Datei `LLAMA_CPP_VERSION` am Tag
  v0.40.21). Das ist derselbe Stand wie unser WSL-Build.
- Für jedes Modell startet Ollama einen `llama-server` und übergibt ihm seine gesamte
  Umgebung (`llm/llama_server.go`, `SetupLlamaServerCommandEnv`: `cmd.Env = os.Environ()`).
- `--n-cpu-moe` und `--moe-cache-mib` setzt Ollama nicht selbst. Also sollten
  `LLAMA_ARG_CPU_MOE`, `LLAMA_ARG_N_CPU_MOE`, `LLAMA_ARG_MOE_CACHE_MIB` und
  `LLAMA_ARG_MOE_CACHE_CPU_SHARE` am Container ankommen. Die Namen stammen aus `--help` von b12973.
- `LLAMA_ARG_FIT` und `LLAMA_ARG_FIT_TARGET` führt Ollama in `envconfig/config.go` sogar
  als eigene Einstellungen. `FIT_TARGET` legt fest, wie viel VRAM die automatische
  Aufteilung frei lässt. Den Platz schafft sie, indem sie Experten auslagert; so kamen
  beim f16-Lauf die 2,5 GiB in den RAM.

All das ist aus dem Code gelesen, nicht ausprobiert. Zwei Haken:
- Die Variablen gelten für jedes Modell im Container, auch für `gemma4:26b` (ebenfalls MoE).
- Ollamas Planer weiß nichts von ihnen.

**Upstream:**
- [#16688](https://github.com/ollama/ollama/pull/16688) ist geschlossen. Der Maintainer
  begründete: hardwareabhängig, gehört nicht ins Modelfile oder in die API, sondern müsste
  automatisch eingestellt werden.
- [#16146](https://github.com/ollama/ollama/pull/16146) (`OLLAMA_MOE_CPU_LAYERS`) ist seit
  14.05.2026 offen und baut auf dem ebenfalls offenen
  [#15988](https://github.com/ollama/ollama/pull/15988) auf.

Einen eigenen Fork müssten wir gegen wöchentliche Releases nachziehen. Solange die
Umgebungsvariablen genügen, lohnt das nicht.

**Zahlen von dritter Seite** ([computingforgeeks](https://computingforgeeks.com/run-qwen4-35b-a3b-locally/),
RTX 4090, Q4_K_M, kurze Prompts, vom Autor selbst gemessen):

| Aufteilung | Decode | VRAM |
|---|---:|---:|
| alles auf der GPU | 157,9 tok/s | – |
| `--n-cpu-moe 20` | 32–34 tok/s | 12 747 MiB |
| `--n-cpu-moe 20` + 6-GiB-Expertencache | 143 tok/s | 18,9 GB |

So erreichen auch die 12-GB-Berichte ihr Ziel. Unsere Karte hängt an PCIe 4.0 x8, ein
Fehltreffer kostet hier mehr. Laut derselben Quelle lässt `-lzm` (`LLAMA_ARG_LAZY_MODE`)
die Engram-Tabelle auf der Platte. Der Speicher des Prozesses fiel dort von 14,7 auf 1,3 GiB,
bei gleichem Decode.

**vLLM** unterstützt Qwen4 seit 04.12.2026 (Image `vllm/vllm-openai:qwen4`,
[Blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)). Für uns lohnt es sich derzeit nicht:
- Die offiziellen Checkpoints sind BF16 (72,7 GB) und FP8 (39,7 GB). Beide sind zu groß für
  32 GB, einen offiziellen 4-Bit-Checkpoint gibt es nicht.
- Expert-Offload erwähnt der Blog nicht.
- Seine Stärke sind viele gleichzeitige Anfragen. Für einen Nutzer war es in obigem Test
  nicht schneller als llama.cpp.

Interessant wird es erst mit einem 4-Bit-Checkpoint (NVFP4 oder AWQ). Ein Profil `vllm`
gibt es im ai-stack schon.

**[KTransformers](https://github.com/kvcache-ai/ktransformers)/SGLang** rechnet MoE hybrid
auf CPU und GPU. Auf Ryzen laufen die AVX-512-Kernel, AMX fehlt. Der Stand ist Vorschau,
auf Ryzen ist nichts gemessen, und es wäre noch ein Stack. Nicht jetzt.

**Vorschlag:**

1. **Messen** mit `llama-server` aus `ghcr.io/ggml-org/llama.cpp:full-cuda13-b12973`
   (liegt lokal). Es ist dieselbe Engine wie in Ollama, die Schalter lassen sich je Lauf
   setzen, und kein Planer redet dazwischen.
   - Varianten: alles auf der GPU, `--n-cpu-moe 20`, `--cpu-moe` ohne Cache,
     `--cpu-moe` mit `--moe-cache-mib` 4096 und 8192.
   - Gemessen werden Decode, Prefill bei 8k und 131k sowie VRAM.
2. **Bestätigen** mit einem Ollama-Testcontainer auf eigenem Port, dieselben Werte als
   `LLAMA_ARG_*`. Hält das, braucht die Produktion keinen neuen Stack.
3. **Betreiben über [llama-swap](https://github.com/mostlygeek/llama-swap)**, aber nur
   wenn ein Modell Schalter braucht, die den anderen im Container schaden. Dann startet
   llama-swap je Modell einen `llama-server` mit eigenen Schaltern hinter LiteLLM (mit
   `ttl`). Kein Ollama-Fork.

## 8. Offen

Seit der Entscheidung vom 05.12.2026 (siehe Kopf) wartet keiner dieser Punkte mehr auf
Arbeit. Der Punkt q4_0-KV für Qwen3.8 (§ 6) bleibt als Hebel für die Produktion bestehen,
unabhängig von Qwen4.

- **Agentik ist fertig gemessen** (07.12.2026, 08:04; § 5.2). Bereit für ein dichtes Qwen4:
  Digests der Abbilder in `agentik/abbilder.txt`, Trajektorien und Logs auf der NAS
  (`scripts/agentik/README.md`). Die Test-Tags sind gelöscht, die Docker-Abbilder bleiben
  liegen, gelöscht wird erst unter 60 GB frei auf D: (Mensch im Chat, 07.12.2026). Der
  Mensch bleibt bei Qwen3.8 und nennt neben dem Gleichstand den Speicher: Mit 262k belegt
  Qwen4 31,5 GB (§ 2), daneben bleibt kein Platz für Embedder oder Whisper (Chat, 07.12.2026).
  Nachgemessen 08.12.2026: Qwen3.8 belegt bei 262k 29,5 GB. Nachgemessen 10.12.2026: Der
  Embedder läuft neben beiden (Nachträge oben). Whisper turbo passt neben Qwen4 mit 262k, wenn
  der Desktop fast leer ist (§ 2.1, 10.12.2026; bis dahin stand hier: „Whisper ist nicht gemessen“).
  Der Pool `agent` läuft seit 07.12.2026 mit den Werten der Karte (ai-stack#212, § 5.2). Nicht gerechnet: Qwen4 mit
  `xhigh` und 262k auf astropy-13398, der einzigen Aufgabe, die es an der 131k-Decke verlor.
  (Bis 07.12.2026, 11 Uhr, stand hier, offen seien die Entscheidung vom 05.12., der Pool
  `agent` und die Test-Tags. Bis 07.12.2026, 08:04, stand hier: „Agentik-Nachträge laufen
  seit dem 06.12.2026, 22:24“. Bis 06.12.2026, 22:24
  stand hier: „Agentik mit Denken läuft seit dem 06.12.2026“, geschätzt 7 bis 15 Stunden,
  Abbilder „blockweise und danach wieder gelöscht“.)

- **Gewichte von Qwen4 in 5 oder 6 Bit.** Getestet ist bisher nur UD-Q4_K_XL. „q8_0“ in
  dieser Datei bezeichnet überall den KV-Cache, nicht die Gewichte. Unsloth liefert jede
  Stufe in zwei Dateien: das Netz samt aller Experten (GPU) und die Engram-Tabelle (RAM).
  Größen laut Hugging-Face-Liste, abgerufen 05.12.2026:

  | Variante | Netz (GPU) | Engram (RAM) | Ollama-GPU gerechnet bei 32k / 131k / 262k, KV q8_0 |
  |---|---:|---:|---|
  | UD-Q4_K_XL (gemessen) | 23,02 GiB | 10,73 GiB (IQ4_NL) | 25 342 / 27 971 / 31 476 MiB |
  | UD-Q5_K_XL | 25,93 GiB | 14,31 GiB (Q5_1) | ≈ 28 300 / ≈ 31 000 / passt nicht |
  | UD-Q6_K | 27,18 GiB | 20,27 GiB (Q8_0) | ≈ 29 600 / passt nicht / passt nicht |
  | Q8_0 | 35,61 GiB | 20,27 GiB | passt nicht |

  Gerechnet ist mit dem Abstand von Q4_K_XL zwischen Netz und Gesamtbelegung (KV und
  Rechenpuffer). 131k mit Q5_K_XL ginge nur bei fast leerem Desktop. Weil Qwen4 schon auf
  kleine Änderungen im Rechenweg mit einer KLD von 0,015 reagiert (Abschnitt 3.3), könnte
  es auch auf die Gewichts-Quantisierung empfindlicher reagieren als Qwen3.8. Das wäre eine
  mögliche Erklärung für den knappen Rückstand ohne Denken. Prüfen ließe es sich mit
  UD-Q5_K_XL (Download 40,2 GiB) in den Benchmarks, gepaart gegen den Q4_K_XL-Lauf.

- Qwen3.8 mit q4_0-KV: die fünf Standard-Benchmarks, gepaart gegen den q8_0-Lauf vom
  05.12., dazu 262k-Durchsatz und Needle für q4_0 (q8_0 gemessen 08.12.2026, § 2). Das entscheidet den Sweet Spot
  aus Abschnitt 6.
- Qwen4-27B (dicht), sobald veröffentlicht: der saubere Vergleich MoE gegen dicht bei
  gleicher Generation.
- HF-Referenz-Logits für Qwen4, um zu klären, welcher llama.cpp-Weg dem Modell am nächsten
  ist.
