import pytest

from campus_rag.config import Config
from campus_rag.generator import AnswerGenerator
from campus_rag.pipeline import RAGPipeline
from campus_rag.retriever import Hit
from campus_rag.chunker import Chunk


@pytest.fixture(scope="module")
def pipeline():
    config = Config.load()
    config.chunk.size = 256
    pipe = RAGPipeline(config)
    pipe.build(force=True)
    return pipe


def test_retrieval_returns_hits(pipeline):
    hits = pipeline.retrieve("国家奖学金需要什么条件")
    assert hits
    assert all(isinstance(hit, Hit) for hit in hits)
    assert len(hits) <= pipeline.config.retrieval.top_k


def test_answer_contains_valid_citations(pipeline):
    result = pipeline.ask("本科生在图书馆一次能借几本书？")
    assert not result["refused"]
    assert result["citations"]
    retrieved_ids = {hit["chunk_id"] for hit in result["retrieved"]}
    for citation in result["citations"]:
        assert citation["chunk_id"] in retrieved_ids
    assert "[" in result["answer"]


def test_unrelated_question_is_refused(pipeline):
    result = pipeline.ask("如何用微波炉制作提拉米苏蛋糕？")
    assert result["refused"]
    assert result["citations"] == []


def test_generator_refuses_when_no_context():
    generator = AnswerGenerator()
    answer = generator.generate("任意问题", [])
    assert answer.refused


def test_generator_handles_empty_retrieval_gracefully():
    generator = AnswerGenerator()
    chunk = Chunk(id="x::0", doc_id="x", title="示例", section="一、示例", text="示例内容。", index=0)
    answer = generator.generate("完全无关的问题", [Hit(chunk=chunk, score=0.0)])
    assert answer.refused
