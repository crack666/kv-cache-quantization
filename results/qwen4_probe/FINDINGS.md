# Qwen4-35B-A3B gegen Qwen3.8-27B: KV-Empfindlichkeit, Kurtosis, Durchsatz

**Stand:** 2026-12-04, Abend · **Branch:** `main` · **Ticket:** ai-stack#206
**Nicht Teil der Masterarbeit.** Diese interne Untersuchung prüft, ob Qwen4 Qwen3.8 in den
LiteLLM-Pools ablösen kann, und ob die Key-Kurtosis-These der Arbeit auf die neue
Hybrid-Generation trägt.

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
   2 222 tok/s. Der KV-Cache ist auf ein Drittel geschrumpft, die Spitzenbelegung liegt aber
   bei 31,6 GB, weil die Gewichte 23,3 GB VRAM belegen.

## 2. Durchsatz und Speicher (Ollama 0.40.21, KV q8_0, MTP an)

| Kontext | Modell | Prefill tok/s | Decode tok/s | KV MiB | VRAM-Spitze MiB | Multi-Needle |
|---:|---|---:|---:|---:|---:|---:|
| 8 192 | Qwen3.8 | 2 506 | 139,9 | 272 | 24 216 | 5/5 |
| 8 192 | Qwen4 | 1 110* | 125,1 | 85 | 31 290 | 5/5 |
| 32 768 | Qwen3.8 | 3 500 | 148,3 | 1 088 | 25 268 | 5/5 |
| 32 768 | Qwen4 | 3 735* | 123,0 | 340 | 31 382 | 5/5 |
| 131 072 | Qwen3.8 | 2 222 | 93,6 | 4 352 | 29 395 | 5/5 |
| 131 072 | Qwen4 | 3 391 | 88,9 | 1 360 | 31 642 | 5/5 |

\* Die zwei Prefill-Läufe streuen stark (8k: 15,97 s und 4,71 s; 32k: 6,19 s und 14,46 s).
Der erste Lauf nach dem Laden zahlt vermutlich das Einblenden der Engram-Tabelle aus dem RAM.
Der Mittelwert unterschätzt Qwen4 also.

Qwen4 lagert 10,7 GiB (`model_cpu_mib`) in den RAM aus: das ist die Engram-Tabelle, die
Ollama als `CPU_Mapped` hält. Der VRAM-Rest neben Qwen4 reicht nicht für den Embedder
(4,2 GB).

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
  Server-Version. Ob sie schadet, zeigen nur Aufgaben (Nachtlauf mit Qwen4 f16 gegen q8_0).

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
bis 23 die Korrelation mit |ΔPPL| (Spearman ρ ≈ 0,74). Beide neuen Modelle liegen am
flachen Ende. Bei q8_0 bringt die Quantisierung keinem der beiden etwas über den
Rauschboden hinaus, was die These vorhersagt. Bei q4_0 verteuern dagegen die Keys trotz
flacher Verteilung (Qwen3.8 +0,0019 über dem nofa-Boden, Values +0,0010; Qwen4 je +0,005).
Blockweise Quantisierung mit 32er-Skalen fängt Ausreißer in einzelnen Token ohnehin ab. Die
Kurtosis über alle Werte ist dafür das falsche Maß, und die Value-Ausreißer schlagen
entsprechend nicht durch.

## 5. Offen

- Nachtlauf 04./05.12. (`scripts/ollama/nacht_qwen4.sh`): 262k-Kontext und Standard-Benchmarks
  (IFEval, MMLU-Pro, Global-MMLU de, MGSM de, BBH) für Qwen4 q8_0, Qwen3.8 q8_0 und Qwen4
  f16, dazu AIME25 mit Denken. Zeigt sich die KLD von 0,015 in Aufgaben?
- Qwen4-27B (dicht), sobald veröffentlicht: der saubere Vergleich MoE gegen dicht bei
  gleicher Generation.
- HF-Referenz-Logits für Qwen4, um zu klären, welcher llama.cpp-Weg dem Modell am nächsten
  ist.
