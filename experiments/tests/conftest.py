"""Put the repository root and the frozen Qwen implementation on sys.path.

Tests import ``tools`` as a package (``from tools.qwen import boxparse``) and the frozen
implementation files in experiments/qwen by bare module name, exactly as those
files import each other.  This mirrors what env.sh and the Makefile do with
PYTHONPATH, so ``python -m pytest -q experiments/tests`` (or ``make test``) works
from any directory.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/qwen"):
    path = str(REPO / sub) if sub else str(REPO)
    if path not in sys.path:
        sys.path.insert(0, path)
