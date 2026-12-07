.PHONY: test tables paper all

all: test tables

test:
	python -m pytest -q tests

tables:
	python analysis/make_tables.py
	python paper/build_tables.py

paper: tables
	cd paper && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
	cp paper/main.pdf paper/easy_to_learn_hard_to_forget.pdf
