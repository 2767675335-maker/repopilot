"""混合检索引擎（代码分词 + BM25 + 向量 + RRF 融合 + 落盘持久化）的离线单元测试。"""

from pathlib import Path

from repopilot.rag.chunker import Chunk
from repopilot.rag.retriever import HybridRetriever, code_tokenize


class KeywordConceptEmbedder:
    """确定性的离线测试用假向量器，模拟“语义维度”向量空间。

    3 个维度分别代表：[安全/权限语义, 持久化/数据库语义, 流式/HTTP语义]。
    故意不包含函数名精确匹配能力，用来清晰验证 BM25 与向量互补、RRF 融合生效。
    """

    def _encode(self, text: str) -> list[float]:
        lower = text.lower()
        sec = float(any(w in lower for w in ("安全", "越界", "穿越", "traversal", "security")))
        db = float(any(w in lower for w in ("持久化", "恢复", "重启", "sqlite", "checkpoint")))
        sse = float(any(w in lower for w in ("流式", "推送", "sse", "stream", "event")))
        # 给一个极小偏置防止全零向量
        return [sec + 0.01, db + 0.01, sse + 0.01]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="tools.py:1-10",
            file_path="tools.py",
            symbol_name="def resolve_safe_path",
            kind="python_func",
            start_line=1,
            end_line=10,
            content="def resolve_safe_path(root, rel): # 防路径穿越与越界校验",
        ),
        Chunk(
            chunk_id="db.py:1-10",
            file_path="db.py",
            symbol_name="def init_checkpointer",
            kind="python_func",
            start_line=1,
            end_line=10,
            content="async def init_checkpointer(): return AsyncSqliteSaver('data.db')",
        ),
        Chunk(
            chunk_id="api.py:1-10",
            file_path="api.py",
            symbol_name="def chat_stream",
            kind="python_func",
            start_line=1,
            end_line=10,
            content=(
                "async def chat_stream(): "
                "return StreamingResponse(media_type='text/event-stream')"
            ),
        ),
    ]


def test_code_tokenize_splits_snake_camel_and_chinese() -> None:
    """验证代码分词器能同时保留完整标识符、拆分蛇形/驼峰命名并切分中文。"""
    tokens = code_tokenize("resolve_safe_path ChatGoogleGenerativeAI 路径穿越")
    assert "resolve_safe_path" in tokens
    assert {"resolve", "safe", "path"}.issubset(tokens)
    assert {"chat", "google", "generative", "ai"}.issubset(tokens)
    assert {"路径", "穿越"}.issubset(tokens)


def test_bm25_vector_and_rrf_hybrid_complement_each_other() -> None:
    """验证 BM25 擅长精确符号、向量擅长语义提问、RRF 混合模式兼顾两者。"""
    retriever = HybridRetriever.from_chunks(_sample_chunks(), embedder=KeywordConceptEmbedder())

    # 1. 精确符号查询：BM25 精准命中 resolve_safe_path
    bm25_res = retriever.search("resolve_safe_path", top_k=2, mode="bm25")
    assert bm25_res[0].chunk.symbol_name == "def resolve_safe_path"
    assert bm25_res[0].bm25_rank == 1

    # 2. 纯中文语义提问（代码里没有“重启”“恢复”这两个词）：向量精准命中 AsyncSqliteSaver
    vec_res = retriever.search("服务重启后怎么恢复历史记录？", top_k=2, mode="vector")
    assert vec_res[0].chunk.symbol_name == "def init_checkpointer"
    assert vec_res[0].vector_rank == 1

    # 3. 混合 RRF 查询：同时带中文语义与代码关键词，两路共同推高第 1 名
    hybrid_res = retriever.search("resolve_safe_path 怎么防路径穿越？", top_k=3, mode="hybrid")
    assert hybrid_res[0].chunk.symbol_name == "def resolve_safe_path"
    assert hybrid_res[0].bm25_rank == 1
    assert hybrid_res[0].vector_rank == 1


def test_hybrid_retriever_save_and_load_roundtrip(tmp_path: Path) -> None:
    """验证索引落盘 save() 后可用 load() 恢复并得到一致的检索结果。"""
    embedder = KeywordConceptEmbedder()
    retriever = HybridRetriever.from_chunks(_sample_chunks(), embedder=embedder)

    index_dir = tmp_path / "rag_index"
    retriever.save(index_dir)
    assert (index_dir / "chunks.json").is_file()
    assert (index_dir / "vectors.npz").is_file()

    restored = HybridRetriever.load(index_dir, embedder=embedder)
    hits = restored.search("SSE 流式推送", top_k=1, mode="hybrid")
    assert len(hits) == 1
    assert hits[0].chunk.symbol_name == "def chat_stream"
