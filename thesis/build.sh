#!/bin/bash
# Baut die oeffentliche Fassung der Masterarbeit (pdflatex + bibtex). Aufruf in WSL: bash thesis/build.sh
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
grep -c -i "undefined" main.log || true
ls -la main.pdf
