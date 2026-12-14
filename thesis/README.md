# Masterarbeit: öffentliche Fassung

*Long-Context-Effizienz durch KV-Cache-Quantisierung bei Large Language Models*, Lennart Behr,
BHT Berlin, 2026 (deutsch, mit englischem Abstract).

- **PDF:** [`Behr_2026_KV-Cache-Quantisierung.pdf`](Behr_2026_KV-Cache-Quantisierung.pdf)
- **Quelle:** `main.tex`, `chapters/`, `references.bib`, `template/` (BHT-Vorlage). Die Abbildungen
  und Tabellen liegen in `../results/`.

Gegenüber der Abgabefassung fehlen Unterschrift, Matrikelnummer und die Eigenständigkeits- und
KI-Erklärung; die Vorbemerkung zu den Vorarbeiten ist geblieben. Inhalt und Zahlen sind gleich.

## Bauen (WSL, TeX Live)

```bash
bash thesis/build.sh          # main.pdf
bash thesis/make_arxiv.sh     # arxiv-source.tar.gz, eigenständig, mit main.bbl
```

## Veröffentlichen

**Zenodo** (Upload per Hand im Konto, Typ *Thesis*): PDF hochladen, Titel, Autor, Sprache
Deutsch, Abstract aus dem englischen Abstract der Arbeit, Lizenz z. B. CC BY 4.0, Verknüpfung
mit dem Repo als *is supplemented by* `https://github.com/crack666/kv-cache-quantization`.

**arXiv** (Einreichung per Hand): Kategorie `cs.LG`, Zweitkategorie `cs.CL`; `arxiv-source.tar.gz`
hochladen; als Autor ohne bisherige Einreichung braucht es ein Endorsement. Englisches Abstract
als Metadaten-Abstract, Kommentar „Master's thesis, in German".

Danach die DOI bzw. arXiv-ID in die README und in `CITATION.cff` eintragen.
