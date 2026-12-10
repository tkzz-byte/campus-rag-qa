"""Web 问答界面（Flask）。

启动：python app/server.py
访问：http://127.0.0.1:5000
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flask import Flask, jsonify, render_template, request  # noqa: E402

from campus_rag.config import Config  # noqa: E402
from campus_rag.pipeline import RAGPipeline  # noqa: E402


def create_app(pipeline: RAGPipeline | None = None) -> Flask:
    app = Flask(__name__)
    pipe = pipeline or RAGPipeline(Config.load())
    pipe.ensure()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", **pipe.stats()})

    @app.post("/api/ask")
    def ask():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "问题不能为空"}), 400
        if len(question) > 500:
            return jsonify({"error": "问题过长（上限 500 字）"}), 400
        return jsonify(pipe.ask(question))

    @app.get("/api/chunk/<path:chunk_id>")
    def chunk_detail(chunk_id: str):
        chunk = pipe.get_chunk(chunk_id)
        if chunk is None:
            return jsonify({"error": "片段不存在"}), 404
        return jsonify(chunk)

    @app.get("/api/document/<path:doc_id>")
    def document_detail(doc_id: str):
        for path in sorted(pipe.config.corpus_dir().rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt"} and path.stem == doc_id:
                return jsonify(
                    {
                        "doc_id": doc_id,
                        "path": str(path),
                        "content": path.read_text(encoding="utf-8", errors="ignore"),
                    }
                )
        return jsonify({"error": "文档不存在"}), 404

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
