# Masterarbeit: öffentliche Fassung

*Long-Context-Effizienz durch KV-Cache-Quantisierung bei Large Language Models*, Lennart Behr,
BHT Berlin, 2026 (deutsch, mit englischem Abstract).

- **PDF:** [`Behr_2026_KV-Cache-Quantisierung.pdf`](Behr_2026_KV-Cache-Quantisierung.pdf),
  veröffentlicht unter [doi.org/10.5281/zenodo.25233918](https://doi.org/10.5281/zenodo.25233918)
- **Quelle:** `main.tex`, `chapters/`, `references.bib`, `template/` (BHT-Vorlage). Die Abbildungen
  und Tabellen liegen in `../results/`.

Gegenüber der Abgabefassung fehlen Unterschrift, Matrikelnummer und die Eigenständigkeits- und
KI-Erklärung; die Vorbemerkung zu den Vorarbeiten ist geblieben. Inhalt und Zahlen sind gleich.

Wer die Arbeit aus der Quelle baut, bekommt seit 26.12.2026 im Streudiagramm Kurtosis gegen Perplexität
einen anderen Bildtitel als in der veröffentlichten PDF: »Fenster von 4.096 Tokens für jedes Modell«
statt »höchste verfügbare Kontextlänge je Modell«. Die PDF hier und auf Zenodo hat den alten Titel;
die Werte im Bild sind gleich.

## Bauen (WSL, TeX Live)

```bash
bash thesis/build.sh          # main.pdf
bash thesis/make_arxiv.sh     # arxiv-source.tar.gz, eigenständig, mit main.bbl
```

## Veröffentlicht

**Zenodo:** [doi.org/10.5281/zenodo.25233918](https://doi.org/10.5281/zenodo.25233918), Lizenz CC BY 4.0, mit dem Repo
als *is supplemented by* verknüpft. Das ist die DOI dieser Fassung; sie steht auch in der README
und in `CITATION.cff`. Lädt jemand eine neue Fassung hoch, vergibt Zenodo dafür eine eigene DOI,
dann beide Stellen nachziehen.

**arXiv:** keine Einreichung, so entschieden am 23.12.2026. (Bis dahin stand hier die Anleitung
für Upload und Einreichung.) `make_arxiv.sh` bleibt als Weg zu einem eigenständigen Quellpaket.
