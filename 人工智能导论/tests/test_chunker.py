from campus_rag.chunker import chunk_corpus, chunk_document
from campus_rag.loader import Document


def make_document(body: str, heading: str = "一、测试章节") -> Document:
    return Document(doc_id="demo", title="演示文档", path="demo.md", sections=[(heading, body)])


def test_short_section_stays_single_chunk():
    chunks = chunk_document(make_document("这是一段很短的正文。"), size=512, overlap=64, min_size=10)
    assert len(chunks) == 1
    assert chunks[0].text == "这是一段很短的正文。"


def test_long_section_is_split_with_overlap():
    body = "。".join([f"第{i}条内容说明学校的相关规定与办理流程" for i in range(1, 40)]) + "。"
    chunks = chunk_document(make_document(body), size=200, overlap=40, min_size=10)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 260 for chunk in chunks)
    assert all(chunk.section == "一、测试章节" for chunk in chunks)


def test_chunk_ids_are_unique_across_documents():
    documents = [
        Document(doc_id="a", title="A", path="a.md", sections=[("一、甲", "甲" * 50)]),
        Document(doc_id="b", title="B", path="b.md", sections=[("一、乙", "乙" * 50)]),
    ]
    chunks = chunk_corpus(documents, size=512, overlap=64, min_size=10)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert {chunk.id.split("::")[0] for chunk in chunks} == {"a", "b"}
