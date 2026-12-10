"""消融实验：分块大小 × 检索策略 × 重排序。"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Dict, List

from .config import Config
from .evaluate import evaluate
from .pipeline import RAGPipeline


def run_grid(config: Config | None = None, qa_path: str | Path | None = None) -> Dict[str, object]:
    config = config or Config.load()
    grid = config.experiment
    rows: List[dict] = []
    reports: List[dict] = []

    for chunk_size in grid.chunk_sizes:
        chunk_config = copy.deepcopy(config)
        chunk_config.chunk.size = chunk_size
        pipeline = RAGPipeline(chunk_config)
        pipeline.build()
        for mode in grid.retrieval_modes:
            for rerank in grid.rerank_flags:
                report = evaluate(pipeline, qa_path=qa_path, mode=mode, rerank=rerank, repeats=grid.repeats)
                rows.append(
                    {
                        "chunk_size": chunk_size,
                        "retrieval": mode,
                        "rerank": int(bool(rerank)),
                        **{key: value for key, value in report["overall"].items()},
                    }
                )
                reports.append(report)

    return {"rows": rows, "reports": reports, "config": config.to_dict()}


def save_results(result: Dict[str, object], output_dir: str | Path) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]

    json_path = output_dir / "grid_results.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_dir / "grid_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = output_dir / "grid_results.md"
    columns = ["chunk_size", "retrieval", "rerank", "recall@5", "mrr@10", "faithfulness",
               "answer_relevance", "refusal_accuracy", "latency_p50_ms", "latency_p95_ms"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}
