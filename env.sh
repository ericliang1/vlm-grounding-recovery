# GPR (developed under the working name GCQ) — cluster environment; source this in every shell/job.
# GPR_ROOT is the checkout that contains this file.  The run store stays at $GCQ_STORE: its
# directory and file names are hash-bound by the frozen launch protocol and are never renamed.
export GPR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYT=/share/pkg.8/academic-ml/spring-2026/install/spring-2026-pyt/bin/python
export GCQ_STORE=/projectnb/rise-tower/eric1/GCQ
export HF_HOME=$GCQ_STORE/hf_cache
export GCQ_DATA=$GCQ_STORE/data
export GCQ_RUNS=$GCQ_STORE/runs
export TOKENIZERS_PARALLELISM=false
# tools/ is imported as a package from the repository root; the frozen implementation in
# experiments/qwen/ imports its modules by bare name, so both go on PYTHONPATH.
case ":${PYTHONPATH:-}:" in
  *":$GPR_ROOT:"*) ;;
  *) export PYTHONPATH="$GPR_ROOT:$GPR_ROOT/experiments/qwen${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
# job allocation = physical GPUs 4,5,6 (torch devices 0,1,2); leave CUDA_VISIBLE_DEVICES as SGE set it
