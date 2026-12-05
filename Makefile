# GPR: Grounding-Preserving Recovery — repository tasks.
# On the BU SCC run `source env.sh` first (sets $PYT, $GPR_DATA, $GPR_RUNS); elsewhere PYT defaults to python3.
# tools/ is imported as a package from the repo root and the Qwen implementation in
# experiments/qwen/ by bare module name, so both are put on PYTHONPATH for every Python call.
PYT   ?= python3
PY     = PYTHONPATH=$(CURDIR):$(CURDIR)/experiments/qwen$${PYTHONPATH:+:$$PYTHONPATH} $(PYT)
IMAGE ?= gpr
STORE ?= $(GPR_STORE)

.PHONY: help submit tables build run clean

help:            ## list targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

# GPU stages are SGE job scripts, e.g.  make submit job=qwen/run_gpr_beam_loop
submit:          ## qsub scripts/$(job).sh
	qsub scripts/$(job).sh

tables:          ## rebuild results/qwen and results/lfm from the run store ($$GPR_RUNS)
	$(PY) tools/qwen/audit_gpr_memory.py --plan $$GPR_RUNS/gpr_upgrade/comparison_plan_full.json \
	    --bank $$GPR_RUNS/gpr_upgrade/gptq_projection_candidates/manifest.json --out $$GPR_RUNS/gpr_upgrade/memory_audit.json
	$(PY) tools/qwen/reparse_pass.py && $(PY) tools/qwen/make_tables.py && $(PY) tools/qwen/master_table_full.py
	$(PY) tools/lfm/summarize_lfm1p6_extended.py && $(PY) tools/lfm/summarize_lfm1p6_11mib.py && $(PY) tools/lfm/summarize_lfm1p6_refcoco_full.py

build:           ## docker image with the pinned environment
	docker build -t $(IMAGE) .

# make run STORE=/path/to/store   (mounts the tree at /app and the run store at /store)
run:             ## interactive shell in the container
	docker run -it --gpus all --rm -v .:/app -v $(STORE):/store --shm-size=24g $(IMAGE) /bin/bash

clean:           ## remove Python caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
