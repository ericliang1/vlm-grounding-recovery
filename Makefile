# GCQ: Grounding-Consistent Quantization — repository tasks.
# On the BU SCC run `source env.sh` first (sets $PYT, $GCQ_DATA, $GCQ_RUNS); elsewhere PYT defaults to python3.
# tools/ is imported as a package from the repo root and the frozen implementation in
# experiments/qwen/ by bare module name, so both are put on PYTHONPATH for every Python call.
PYT   ?= python3
PY     = PYTHONPATH=$(CURDIR):$(CURDIR)/experiments/qwen$${PYTHONPATH:+:$$PYTHONPATH} $(PYT)
IMAGE ?= gcq
STORE ?= $(GCQ_STORE)

.PHONY: help test tables submit build run clean

help:            ## list targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

test:            ## CPU test suite of the frozen Qwen implementation (~1 min, no data needed)
	$(PY) -m pytest -q experiments/tests

# GPU stages are SGE job scripts, e.g.  make submit job=qwen/run_gcq_beam_loop
submit:          ## qsub scripts/$(job).sh
	qsub scripts/$(job).sh

tables:          ## rebuild results/qwen and results/lfm from the run store ($$GCQ_RUNS)
	$(PY) tools/qwen/reparse_pass.py && $(PY) tools/qwen/make_tables.py && $(PY) tools/qwen/master_table_full.py
	$(PY) tools/lfm/summarize_lfm1p6_extended.py && $(PY) tools/lfm/summarize_lfm1p6_11mib.py

build:           ## docker image with the pinned environment
	docker build -t $(IMAGE) .

# make run STORE=/path/to/store   (mounts the tree at /app and the run store at /store)
run:             ## interactive shell in the container
	docker run -it --gpus all --rm -v .:/app -v $(STORE):/store --shm-size=24g $(IMAGE) /bin/bash

clean:           ## remove Python caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
