"""命令行入口。

用法示例：
    python -m campus_rag.cli build
    python -m campus_rag.cli ask "国家奖学金需要什么条件？"
    python -m campus_rag.cli eval
    python -m campus_rag.cli experiments
"""
from __future__ import annotations

import argparse
import json

from .config import Config
from .evaluate import evaluate, save_report
from .experiments import run_grid, save_results
from .pipeline import RAGPipeline


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="校园智能知识问答系统（RAG）")
    parser.add_argument("--config", default=None, help="YAML 配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="构建知识库索引")
    ask_parser = sub.add_parser("ask", help="单条提问")
    ask_parser.add_argument("question", help="学生问题")
    ask_parser.add_argument("--mode", default=None, choices=["bm25", "dense", "hybrid"])
    ask_parser.add_argument("--no-rerank", action="store_true", help="关闭重排序")
    ask_parser.add_argument("--json", action="store_true", help="输出完整 JSON")

    eval_parser = sub.add_parser("eval", help="在测试问答集上评测")
    eval_parser.add_argument("--qa", default=None)
    eval_parser.add_argument("--mode", default=None, choices=["bm25", "dense", "hybrid"])
    eval_parser.add_argument("--no-rerank", action="store_true")
    eval_parser.add_argument("--limit", type=int, default=None)
    eval_parser.add_argument("--output", default="artifacts/results/eval.json")

    exp_parser = sub.add_parser("experiments", help="运行消融实验网格")
    exp_parser.add_argument("--qa", default=None)
    exp_parser.add_argument("--output", default="artifacts/results")

    args = parser.parse_args(argv)
    config = Config.load(args.config)

    if args.command == "build":
        pipeline = RAGPipeline(config)
        print(json.dumps(pipeline.build(force=True), ensure_ascii=False, indent=2))
        return 0

    if args.command == "ask":
        pipeline = RAGPipeline(config)
        result = pipeline.ask(args.question, mode=args.mode, rerank=not args.no_rerank)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"问：{result['question']}")
            print(f"答：{result['answer']}")
            for citation in result["citations"]:
                print(f"  [{citation['ref']}] 《{citation['title']}》{citation['section']}（{citation['chunk_id']}）")
            print(f"耗时：{result['latency_ms']} ms，覆盖度：{result['coverage']}")
        return 0

    if args.command == "eval":
        pipeline = RAGPipeline(config)
        report = evaluate(
            pipeline,
            qa_path=args.qa,
            mode=args.mode,
            rerank=not args.no_rerank,
            limit=args.limit,
        )
        output = config.resolve(args.output)
        save_report(report, output)
        print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
        print(f"明细已保存：{output}")
        return 0

    if args.command == "experiments":
        result = run_grid(config, qa_path=args.qa)
        paths = save_results(result, config.resolve(args.output))
        print(json.dumps(paths, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
