#!/usr/bin/env bash
# Tables, figures and writeup.pdf
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.make_tables --results results --out results/tables
"${PY[@]}" -m systems.plot_results --results results --out results/figures
cd writeup
if command -v latexmk >/dev/null; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error writeup.tex >/dev/null && echo "writeup/writeup.pdf built"
elif command -v pdflatex >/dev/null; then
  pdflatex -interaction=nonstopmode writeup.tex >/dev/null; pdflatex -interaction=nonstopmode writeup.tex >/dev/null
  echo "writeup/writeup.pdf built"
else
  echo "no LaTeX on this machine: copy writeup/ and results/ to a machine with LaTeX (or Overleaf) and build writeup.tex"
fi
