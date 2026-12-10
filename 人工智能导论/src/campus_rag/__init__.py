"""基于检索增强生成（RAG）的校园智能知识问答系统。

包内模块：
    loader      多格式/多源文档读取与按标题切分
    chunker     语义分块（标题层级优先、长度兜底、块间重叠）
    embedding   中文向量表示（BGE 优先，特征哈希降级）
    bm25        BM25 稀疏检索
    vector_store 稠密向量索引与持久化
    retriever   BM25 / 稠密 / 混合（RRF）检索
    reranker    交叉编码器重排序（可降级为词面覆盖重排）
    generator   引用标注、答案生成与拒答
    metrics     检索层、生成层、拒答层与系统层指标
    evaluate    自动化评测流水线
    experiments 消融实验网格
"""

__version__ = "0.3.0"
