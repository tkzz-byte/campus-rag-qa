from campus_rag.bm25 import BM25
from campus_rag.metrics import faithfulness, recall_at_k, reciprocal_rank
from campus_rag.text import tokenize


def test_bm25_ranks_relevant_document_first():
    corpus = [
        tokenize("图书馆本科生可以借阅十册图书，借期为三十天。"),
        tokenize("宿舍禁止使用超过一千瓦的大功率电器。"),
        tokenize("国家奖学金标准为每学年八千元。"),
    ]
    bm25 = BM25(corpus)
    results = bm25.search("本科生在图书馆能借几本书", top_k=3)
    assert results
    assert results[0][0] == 0


def test_bm25_returns_empty_for_unseen_terms():
    bm25 = BM25([tokenize("校园卡充值方式包括自助机和手机应用。")])
    assert bm25.search("量子纠缠实验", top_k=3) == []


def test_retrieval_metrics():
    assert recall_at_k(["a", "b", "c"], ["c"], k=5) == 1.0
    assert recall_at_k(["a", "b"], ["z"], k=5) == 0.0
    assert reciprocal_rank(["a", "b", "c"], ["c"], k=10) == 1 / 3
    assert reciprocal_rank(["a"], ["z"], k=10) == 0.0


def test_faithfulness_proxy():
    context = ["图书馆本科生可借阅十册图书，借期三十天。"]
    assert faithfulness("本科生可借阅十册图书", context) > 0.7
    assert faithfulness("食堂周末不开放", context) < 0.3
