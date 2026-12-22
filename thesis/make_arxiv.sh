#!/bin/bash
# Stellt ein arXiv-taugliches Quellpaket zusammen: arxiv/ (eigenstaendig, Abbildungen und
# Tabellen eingeholt, Pfade umgeschrieben, main.bbl dabei) und arxiv-source.tar.gz.
# Vorher bash build.sh, damit main.bbl aktuell ist.
set -e
cd "$(dirname "$0")"
rm -rf arxiv arxiv-source.tar.gz
mkdir -p arxiv/figures arxiv/tables
cp -r chapters template arxiv/
cp main.tex main.bbl arxiv/
cp ../results/figures/thesis/*.pdf arxiv/figures/
cp ../results/tables/*.tex arxiv/tables/
sed -i 's#\.\./results/figures/thesis/#figures/#g; s#\.\./results/tables/#tables/#g' arxiv/main.tex arxiv/chapters/*.tex
(cd arxiv && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
# Seitenzahl aus dem LaTeX-Log, nicht per pdfinfo: poppler-utils fehlt in WSL oft, dann blieb die
# Zeile leer, ohne dass set -e anschlug (Kommandosubstitution).
seiten=$(grep -o "Output written on main.pdf ([0-9]* pages" arxiv/main.log | grep -o "[0-9]*" || true)
[ -n "$seiten" ] || { echo "arXiv-Lauf hat kein PDF erzeugt, siehe arxiv/main.log" >&2; exit 1; }
echo "Seiten: $seiten"
rm -f arxiv/main.pdf arxiv/*.aux arxiv/*.log arxiv/*.out arxiv/*.toc arxiv/*.lof arxiv/*.lot arxiv/*.blg arxiv/*.cb arxiv/*.cb2
tar czf arxiv-source.tar.gz -C arxiv .
ls -la arxiv-source.tar.gz
