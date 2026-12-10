"""运行消融实验网格：python scripts/run_experiments.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from campus_rag.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["experiments"] + sys.argv[1:]))
