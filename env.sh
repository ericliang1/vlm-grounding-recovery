# GPR: Grounding-Preserving Recovery — cluster environment; source this in every shell/job.
# GPR_ROOT is the checkout that contains this file.  The run store stays at $GPR_STORE: its
# directory and file names are hash-bound by the frozen launch protocol and are never renamed.
export GPR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYT=/share/pkg.8/academic-ml/spring-2026/install/spring-2026-pyt/bin/python
export GPR_STORE=/projectnb/rise-tower/eric1/GPR
export HF_HOME=$GPR_STORE/hf_cache
export GPR_DATA=$GPR_STORE/data
export GPR_RUNS=$GPR_STORE/runs
export TOKENIZERS_PARALLELISM=false
# tools/ is imported as a package from the repository root; the frozen implementation in
# experiments/qwen/ imports its modules by bare name, so both go on PYTHONPATH.
case ":${PYTHONPATH:-}:" in
  *":$GPR_ROOT:"*) ;;
  *) export PYTHONPATH="$GPR_ROOT:$GPR_ROOT/experiments/qwen${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
# job allocation = physical GPUs 4,5,6 (torch devices 0,1,2); leave CUDA_VISIBLE_DEVICES as SGE set it
