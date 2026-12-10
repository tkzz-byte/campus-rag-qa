"""构建知识库索引：python scripts/build_index.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from campus_rag.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["build"]))
