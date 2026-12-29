# Abbildungsbeschriftungen — MA-Thesis: KV-Cache-Quantisierung

Alle Abbildungen wurden aus den Profiling-Ergebnissen der Phase-B-Messung
(5 Modelle, WikiText-2-Perplexität, RULER Needle-in-a-Haystack) sowie der
KV-Verteilungsanalyse (je Modell 1 Forward-Pass bei 4 096 Tokens) generiert.
Hardware: NVIDIA RTX 5090 (32 GB GDDR7), PyTorch 2.8, Transformers 5.5.4.

Alle Zahlen stammen aus `results/raw/long_context_final/` und `kv_distributions_v2/`, nachgerechnet am
23.12.2026. Bis dahin beschrieb diese Datei teils noch den ersten Messlauf (`long_context/`, altes
Protokoll), etwa ρ ≈ 0,74, Gemma nur bis 8 192 Tokens und Qwen3-8B mit 38,3 GB. Die Abbildungen
zeigten schon den aktuellen Lauf.

Die Perplexität ist für jedes Modell auf dem ganzen WikiText-2-Testset mit einem Fenster von 4 096 Tokens
gemessen (`ppl_tokens` in den Rohdaten), nicht bei der längsten Kontextlänge. Bis 26.12.2026 stand das in den
Texten zu Abbildung 1 und 3 und im Bildtitel von Abbildung 1 falsch. (Bis 29.12.2026
stand hier, der Bildtitel sei weiterhin falsch; er wurde im selben Zug wie die Texte berichtigt.)

---

## Abbildung 1 — KV-Kurtosis als Prädiktor für Quantisierungs-Degradation

![Abb. 1](kurtosis_vs_ppl_delta.png)

**Abbildungsbeschriftung:**  
Streudiagramm des absoluten Perplexitätsverlustes |Δ-PPL| (WikiText-2,
Fenster von 4 096 Tokens) über der mittleren Key-Kurtosis
aller Transformer-Layer. Gefüllte Marker = INT2-HQQ, offene Marker = INT4-HQQ.
Die horizontalen Trennlinien bei |Δ-PPL| = 0,01 (grün, »verlustfrei«) und
|Δ-PPL| = 1,0 (rot, »kritisch«) markieren praxisrelevante Schwellenwerte.
Spearman ρ und p-Wert sind im Plot annotiert.
In der veröffentlichten PDF der Arbeit steht im Bildtitel noch »höchste verfügbare
Kontextlänge je Modell«; der Titel ist seit 26.12.2026 berichtigt, die Werte sind gleich.

**Befund:**  
Es besteht eine starke positive Rangkorrelation zwischen Key-Kurtosis und
Quantisierungs-Degradation (Spearman ρ = 0,76, p = 0,010). Modelle mit
nahezu normalverteilten Key-Tensoren (Gemma-4-E4B, Kurtosis ≈ 0,9) bleiben
auch bei 2-Bit-Quantisierung brauchbar (|Δ-PPL| = 0,19), während Modelle mit
stark leptokurtischen Schlüsseltensoren (Qwen2-7B, Kurtosis ≈ 19,6; Qwen3-8B,
≈ 23,0) selbst bei INT4 deutliche Degradation zeigen. Die Kurtosis der
Key-Tensoren eignet sich damit als einfacher, modellarchitektur-unabhängiger
Prädiktor für die Quantisierungsresilienz.

---

## Abbildung 2 — VRAM-Verbrauch nach Modell und Quantisierungsstufe

![Abb. 2](vram_vs_context.png)

**Abbildungsbeschriftung:**  
Oben: Absoluter VRAM-Peak in GB bei 32 768 Tokens, für alle fünf Modelle. Die rote
gestrichelte Linie markiert die physische VRAM-Grenze der Testhard­ware
(32 GB). Unten: Relative VRAM-Einsparung gegenüber FP16-Baseline in Prozent.

**Befund:**  
Der KV-Cache selbst schrumpft fast wie theoretisch erwartet: INT8 halbiert,
INT4 viertelt, INT2 achtelt den Speicherbedarf gegenüber FP16. Bei Gemma und
32 768 Tokens sind es FP16: 1 792 MB, INT8: 952 MB (×0,53), INT4: 504 MB (×0,28),
INT2: 280 MB (×0,16).
Die leichte Abweichung vom theoretischen Faktor entsteht durch zwei Mechanismen:
(1) HQQ speichert pro Quantisierungsgruppe Skalierungsfaktoren und Zero-Points als
Metadaten, (2) die letzten 128 Tokens je Layer verbleiben als *Residual Buffer*
immer in FP16, da die jüngsten Tokens am häufigsten in der Attention genutzt werden
und Quantisierungsfehler dort direkt die Ausgabequalität beeinflussen würden.
Der übrige quantisierte Cache bleibt dauerhaft komprimiert im VRAM; für jede
Attention-Operation wird on-the-fly in FP16 dequantisiert, die temporäre Kopie
nach der Berechnung sofort verworfen.

Trotz der linearen KV-Cache-Skalierung sind die Gesamt-VRAM-Einsparungen deutlich
geringer, da die Modellgewichte (~16 GB, dauerhaft in FP16) den dominanten VRAM-Block
bilden. Die tatsächlichen Einsparungen sind daher stark modellabhängig und skalieren
mit dem Verhältnis KV-Cache zu Gesamtspeicher. Gemma-4-E4B
profitiert am wenigsten: INT2 spart 11,5 % (24,1 → 21,3 GB), da der
KV-Cache auch bei 32 768 Tokens nur 7,3 % des VRAM-Peaks ausmacht.
Mistral-7B zeigt ausgeprägte Einsparungen:
INT8 −14 %, INT4 −21 %, INT2 −25 % (26,3 → 19,6 GB). Ähnlich starke Effekte
zeigen Qwen3-8B (INT2: −28 %) und Yi-1.5-9B (INT2: −20 %). Alle Modelle bleiben
auch in FP16 unter der 32-GB-Grenze der Testhardware, am höchsten liegt Qwen3-8B
mit 27,5 GB.
Die Varianz der Einsparungen unterstreicht, dass die Kontextlänge den
KV-Cache-Anteil am VRAM maßgeblich bestimmt — bei kurzen Kontexten dominieren
die Modellgewichte, bei langen Kontexten der Cache.

---

## Abbildung 3 — |Δ-PPL|-Heatmap: Modell × Quantisierungsstufe

![Abb. 3](delta_ppl_heatmap.png)

**Abbildungsbeschriftung:**  
Heatmap des absoluten Perplexitätsverlustes |Δ-PPL| (WikiText-2) für alle
fünf Modelle und vier Quantisierungsstufen (INT8-HQQ, INT4-HQQ, INT2-HQQ,
INT2-HQQ-KIVI), gemessen mit einem Fenster von 4 096 Tokens.
Farbskala: logarithmisch normiert, RdYlGn_r (Grün = gering, Rot = hoch).
Zellbeschriftungen zeigen den numerischen |Δ-PPL|-Wert.

**Befund:**  
Die Heatmap macht die modellspezifischen Resilienzunterschiede auf einen
Blick sichtbar. Gemma-4-E4B und Mistral-7B zeigen in der gesamten INT8-
und INT4-Spalte grüne Zellen (|Δ-PPL| < 0,01). Qwen2-7B und Qwen3-8B
verlieren bereits bei INT4 messbar (3 052 bzw. 0,22). Bei INT2 kollabiert
Qwen2-7B mit |Δ-PPL| ≈ 35 900 vollständig. KIVI wirkt je Modell verschieden:
Bei Qwen3-8B sinkt der INT2-Schaden von 43,7 auf 0,81, bei Qwen2-7B von 35 926
auf 2 273, bei Gemma-4-E4B von 0,19 auf 0,04; Mistral-7B (0,14 → 0,37) und
Yi-1.5-9B (0,21 → 0,87) werden schlechter.

---

## Abbildung 4 — Needle-in-a-Haystack: Retrieval-Erfolgsrate

![Abb. 4](needle_comparison.png)

**Abbildungsbeschriftung:**  
Erfolgsrate (%) des Needle-in-a-Haystack-Retrieval-Tests (RULER-Rauschen,
20 Proben je Konfiguration) für alle Modell-Quantisierungs-Kombinationen,
aggregiert über alle gemessenen Kontextlängen.

**Befund:**  
Die Needle-Ergebnisse korrelieren nur teilweise mit der PPL-Degradation.
Qwen2-7B erreicht bei FP16/INT8 volle 100 %, kollabiert aber bei INT4/INT2/KIVI
auf 0 % — der Retrieval-Kollaps folgt exakt dem PPL-Kollaps. Mistral-7B ist
quantisierungsrobust (50 % identisch über FP16–INT2; Degradation mit der
Kontextlänge ist ein SWA-Modell-Limit), nur KIVI senkt auf 35 %. Yi-1.5-9B
erreicht in FP16, INT8 und INT4 100 % bis 8 192 Tokens und bricht ab 16 384 ein
(trainiertes Kontextfenster: 4 096); über alle Längen sind es 60 % in FP16 und INT8,
55 % bei INT4, 35 % bei INT2 und 20 % bei KIVI. Gemma-4-E4B und Qwen3-8B erreichen 100 % in allen
Quantisierungsstufen — Qwen3 sogar bei INT2 trotz PPL-Kollaps auf 52.

---

## Abbildung 5 — Key-Kurtosis-Heatmap: Per-Layer-Profil

![Abb. 5](layer_kurtosis_profile.png)

**Abbildungsbeschriftung:**  
Heatmap der Key-Kurtosis (excess kurtosis, log-Farbskala) über den
absoluten Layer-Index für alle fünf Modelle. Modelle sind nach aufsteigender mittlerer Kurtosis
sortiert. Das ▼-Symbol markiert den Layer mit der höchsten Kurtosis je
Modell. Rechts jeder Zeile: mittlere (ø) und maximale Key-Kurtosis.

**Befund:**  
Gemma-4-E4B zeigt über alle Layer eine gleichmäßig helle Färbung (Kurtosis
≈ 0,1–2,0), was einer nahezu normalverteilten Schlüsselverteilung entspricht.
Qwen2-7B und Qwen3-8B weisen dagegen starke »Hot Spots« in einzelnen Layern
auf (Qwen2-7B: Spitze 104 in Layer 19; Qwen3-8B: Spitze 149 in Layer 0, die
übrigen über 50 in den Layern 1, 5, 8 und 10), die auf attention-sink-artige Konzentrations­muster
in bestimmten Köpfen hinweisen. Mistral-7B und Yi-1.5-9B nehmen eine mittlere
Position ein mit moderaten, aber klar erkennbaren Ausreißer-Layern.

---

## Abbildung 6 — Key-Kurtosis-Violin: Modellvergleich

![Abb. 6](kurtosis_violin.png)

**Abbildungsbeschriftung:**  
Violin-Plots der Key-Kurtosis-Verteilung über alle Layer, aufgeteilt in zwei
Gruppen mit unterschiedlichen y-Achsen. Linkes Panel (y: 0–20): Modelle mit
homogener Kurtosis (Gemma-4-E4B, Mistral-7B, Yi-1.5-9B). Rechtes Panel
(y: 0–160): Heavy-Tail-Modelle (Qwen2-7B, Qwen3-8B). Einzelne Layer-Punkte
sind mit Jitter-Streuung überlagert. Median (im Bild mit ø beschriftet) und Maximum (max) sind
je Violin annotiert.

**Was bedeutet Key-Kurtosis praktisch?**  
Die Excess-Kurtosis misst, wie stark die Ausläufer einer Verteilung
(die sog. *Tails*) gegenüber einer Normalverteilung (Kurtosis = 0)
ausgeprägt sind — je höher der Wert, desto mehr Extremwerte (Ausreißer)
enthält der Tensor. Für KV-Cache-Quantisierung
ist das entscheidend: Ein Key-Tensor mit wenigen, aber sehr großen Ausreißern
zwingt das Quantisierungsgitter dazu, die gesamte Werterange abzudecken.
Dadurch wird die effektive Auflösung für die große Mehrheit der „normalen"
Werte stark reduziert, was zu größerem Rundungsfehler und damit zu
Perplexitätsanstieg führt. Hohe Kurtosis in einem Layer ist damit ein
direktes Signal: *dieser Layer ist quantisierungskritisch*. In der Praxis
würde ein Mixed-Precision-Schema genau diese Schichten mit mehr Bits
belegen — während Schichten mit geringer Kurtosis bedenkenlos auf 2 Bit
reduziert werden können.

**Befund:**  
Das linke Panel zeigt drei qualitativ unterschiedliche Verteilungsformen:
Gemma-4-E4B ist extrem kompakt (Median 0,8, max 2), Mistral-7B und Yi-1.5-9B
weisen breitere Violinen mit moderaten Ausreißern auf (max 12 bzw. 16).
Im rechten Panel haben die Qwen-Modelle ähnliche Mediane (9,9 und 9,2) und
ähnlich viele Ausreißer-Layer über 50 (vier bei Qwen2-7B, fünf bei Qwen3-8B);
Qwen3-8B reicht höher (149 gegen 104). Die Aufteilung in zwei Panels mit explizit unterschiedlichen y-Achsen
ist notwendig, da Qwen2 und Qwen3 die für die anderen Modelle relevante
Anzeigeregion um den Faktor 8–10 überschreiten würden.

---

## Abbildung 7 — Key-Aktivierungsverteilungen: Normalverteilungsvergleich

![Abb. 7](kv_key_distributions.png)

**Abbildungsbeschriftung:**  
Gemittelte empirische Dichtefunktion der z-normierten Key-Aktivierungswerte
im KV-Cache, über alle Layer je Modell gemittelt (1 Forward-Pass, WikiText-2,
4 096 Tokens, 200 Bins in [−6, 6]). Die gestrichelte schwarze Kurve zeigt
die theoretische Normalverteilung N(0,1) als Referenz.
Linkes Panel: lineare Dichteskala — sichtbar ist die Peakschärfe.
Rechtes Panel: logarithmische Dichteskala — sichtbar ist die Randbesetzung
bei großen z-Werten (|z| > 2).

**Was zeigt die Log-Skala?**  
Auf der linearen Skala erscheinen alle Modelle ähnlich: der Peak liegt nahe
z = 0, die Kurven überlagern sich stark. Erst die Log-Skala trennt die
Modelle klar: Eine echte Normalverteilung fällt als Parabel ab
(d. h. die Dichte nimmt quadratisch mit zunehmendem |z| ab). Modelle
mit hoher Kurtosis liegen bei |z| ≈ 3–5 *über* der gestrichelten Referenz —
in den Extremwertbereichen ist mehr Masse konzentriert als bei N(0,1).
Diese seltenen, aber sehr großen Aktivierungswerte zwingen das
Quantisierungsgitter, einen weit größeren Wertebereich abzudecken, und
reduzieren so die Auflösung für die kompakte Masse nahe z = 0.

**Befund:**  
Gemma-4-E4B (rot) folgt der Gaußglocke am nächsten — sowohl im Peak (linkes
Panel: breites, flaches Profil nahe N(0,1)) als auch in den Extremwertbereichen
(rechtes Panel: Kurve bleibt nahe an der gestrichelten Parabel bis |z| ≈ 4).
Alle anderen Modelle zeigen schärfere Peaks und stärker besetzte Extrembereiche:
Mistral-7B und Yi-1.5-9B liegen moderat über der Referenz, Qwen2-7B
(violett) und Qwen3-8B (orange) haben die schärfsten Peaks (gut das Doppelte
der Referenz). In den Rändern liegen alle vier bei |z| = 3 noch nahe an der
Referenz (Faktor 1,2 bis 1,8) und erst ab |z| ≈ 4 um mehr als eine Größenordnung
darüber (Faktor 17 bis 27, Gemma 7,5).

Der Befund für Gemma-4-E4B ist dabei zweischneidig: Die annähernd
gaußförmige Werteverteilung führt zwar dazu, dass Quantisierung die Qualität
kaum verändert (|Δ-PPL| = 0,001 bei INT4, 0,19 bei INT2). Gleichzeitig ist der
KV-Cache-Anteil am VRAM-Peak auch bei 32 768 Tokens so gering (7,3 %), dass die
erreichbare Speichereinsparung klein bleibt (INT2 spart 2,8 GB). Das
Modell steht damit exemplarisch für die Grenzen von KV-Cache-Quantisierung
bei Architekturen mit kleinem Cache, während die Methode
bei langkontextigem Betrieb (Mistral-7B, Qwen3-8B) ihren eigentlichen Nutzen
entfaltet.
