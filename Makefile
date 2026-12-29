PYTHON ?= python3
LATEXMK ?= latexmk
MPLCONFIGDIR ?= /tmp/matplotlib-qr

.PHONY: pdf figures clean

pdf: figures
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -file-line-error qr.tex

figures:
	MPLBACKEND=Agg MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) pic/figures.py
	MPLBACKEND=Agg MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) pic/greeks.py
	MPLBACKEND=Agg MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) pic/figures_extra.py

clean:
	$(LATEXMK) -c qr.tex
	rm -f qr.loe
