from campus_rag.config import Config
from campus_rag.evaluate import expand_gold
from campus_rag.pipeline import RAGPipeline


def test_expand_gold_matches_section_keyword():
    config = Config.load()
    config.chunk.size = 512
    pipeline = RAGPipeline(config)
    pipeline.load()
    gold = expand_gold(pipeline.chunks, [["华南师范大学图书馆书刊借阅规则", "外借服务"]])
    assert gold
    assert all(chunk_id.startswith("华南师范大学图书馆书刊借阅规则::") for chunk_id in gold)


def test_evaluate_limit_produces_metrics():
    config = Config.load()
    config.chunk.size = 512
    pipeline = RAGPipeline(config)
    from campus_rag.evaluate import evaluate

    report = evaluate(pipeline, limit=6)
    assert report["overall"]["queries"] == 6
    assert 0.0 <= report["overall"]["recall@5"] <= 1.0
    assert len(report["records"]) == 6
