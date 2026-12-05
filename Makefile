# GPR: Grounding-Preserving Recovery — repository tasks.
# On the BU SCC run `source env.sh` first (sets $PYT, $GCQ_DATA, $GCQ_RUNS); elsewhere PYT defaults to python3.
# tools/ is imported as a package from the repo root and the frozen implementation in
# experiments/qwen/ by bare module name, so both are put on PYTHONPATH for every Python call.
PYT   ?= python3
PY     = PYTHONPATH=$(CURDIR):$(CURDIR)/experiments/qwen$${PYTHONPATH:+:$$PYTHONPATH} $(PYT)
IMAGE ?= gpr
STORE ?= $(GCQ_STORE)

.PHONY: help test figures headline paper tables submit build run clean

help:            ## list targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-9s %s\n", $$1, $$2}'

test:            ## CPU test suite of the frozen Qwen implementation (~1.5 min)
	$(PY) -m pytest -q experiments/tests

figures:         ## Figure 1 at both LFM budgets -> paper/figures/*.pdf and img/*.png
	$(PY) tools/make_figure1.py
	$(PY) tools/make_figure1.py --lfm-budget 11 --name fig1_recovery_11mib

headline:        ## headline figure + per-example panels (needs COCO train2014 images under $$GCQ_DATA)
	$(PY) tools/make_headline.py

paper: figures   ## compile paper/main.pdf
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

tables:          ## rebuild results/qwen and results/lfm tables from the run store ($$GCQ_RUNS)
	$(PY) tools/reparse_pass.py && $(PY) tools/make_tables.py && $(PY) tools/master_table_full.py
	$(PY) tools/summarize_lfm1p6_extended.py && $(PY) tools/summarize_lfm1p6_11mib.py

# GPU stages are SGE job scripts, e.g.  make submit job=qwen/batch_gcq_beam_loop
submit:          ## qsub scripts/$(job).sh
	qsub scripts/$(job).sh

build:           ## docker image with the pinned environment
	docker build -t $(IMAGE) .

# make run STORE=/path/to/store   (mounts the tree at /app and the run store at /store)
run:             ## interactive shell in the container
	docker run -it --gpus all --rm -v .:/app -v $(STORE):/store --shm-size=24g $(IMAGE) /bin/bash

clean:           ## remove LaTeX build products, generated figure PDFs and caches
	rm -rf paper/figures paper/*.aux paper/*.log paper/*.out paper/*.pdf docs/*.aux docs/*.log docs/*.out docs/*.pdf
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
