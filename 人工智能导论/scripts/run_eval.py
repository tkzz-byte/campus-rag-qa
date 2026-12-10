"""在测试问答集上评测：python scripts/run_eval.py [--mode hybrid --no-rerank]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from campus_rag.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["eval"] + sys.argv[1:]))
