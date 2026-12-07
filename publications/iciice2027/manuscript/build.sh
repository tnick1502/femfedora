#!/bin/sh
# Builds the author, blind and Russian PDFs and standalone exports of the figures.
set -eu
cd "$(dirname "$0")"
export TEXINPUTS="../templates:${TEXINPUTS:-}"
export BSTINPUTS="../templates:${BSTINPUTS:-}"
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error paper_blind.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error paper_ru.tex
cp paper.pdf EMO_Core_ICIICE2027.pdf
cp paper_blind.pdf EMO_Core_ICIICE2027_Blind.pdf
cp paper_ru.pdf EMO_Core_ICIICE2027_RU.pdf
# Figures as separate files (vector PDF + 600 dpi PNG) for slides and the submission portal
mkdir -p figures/export figures/build
( cd figures && python3 make_figure_data.py >/dev/null )
TEXINPUTS="figures:${TEXINPUTS}" pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures/build figures/standalone_arch_en.tex
TEXINPUTS="figures:${TEXINPUTS}" xelatex  -interaction=nonstopmode -halt-on-error -output-directory=figures/build figures/standalone_arch_ru.tex
TEXINPUTS="figures:${TEXINPUTS}" pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures/build figures/standalone_results_en.tex
TEXINPUTS="figures:${TEXINPUTS}" xelatex  -interaction=nonstopmode -halt-on-error -output-directory=figures/build figures/standalone_results_ru.tex
cp figures/build/standalone_arch_en.pdf    figures/export/fig1_architecture_en.pdf
cp figures/build/standalone_arch_ru.pdf    figures/export/fig1_architecture_ru.pdf
cp figures/build/standalone_results_en.pdf figures/export/fig2_results_en.pdf
cp figures/build/standalone_results_ru.pdf figures/export/fig2_results_ru.pdf
for f in figures/export/*.pdf; do pdftoppm -r 600 -png -singlefile "$f" "${f%.pdf}"; done
