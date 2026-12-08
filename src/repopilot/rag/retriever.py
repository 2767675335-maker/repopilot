"""混合检索引擎：代码感知 BM25 + 向量语义检索 + RRF 倒数排名融合（里程碑 M2 - Task 2.1）。

核心工程亮点（面试高频考点）：
1. 代码感知分词器 `code_tokenize`：
   - 保留完整标识符（如 `resolve_safe_path`）确保精确命中；
   - 自动拆分蛇形命名（snake_case）与驼峰命名（camelCase / PascalCase）；
   - 中文采用字 + 二元切分（unigram + bigram），零重依赖支持中英混排查询。
2. 向量检索采用 L2 归一化 float32 矩阵 + `numpy` 矩阵点积（余弦相似度），
   并支持 `save() / load()` 落盘持久化到 `data/rag_index/`，避免每次重启重复算 Embedding。
3. RRF（Reciprocal Rank Fusion）融合公式：
       score(d) = 1 / (k + rank_bm25(d)) + 1 / (k + rank_vector(d))   (默认 k = 60)
   只依赖各自排名名次，天然消除 BM25 与余弦相似度的量纲差异，且保留 `bm25 / vector / hybrid`
   三种检索模式，方便后续 M5 离线评测做消融对比。
"""

import json
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Protocol

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from repopilot.config import get_settings
from repopilot.rag.chunker import Chunk, chunk_repository

# 匹配英文/代码标识符、数字、连续中文片段
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[\u4e00-\u9fff]+")
# 拆分驼峰命名（例如 ChatGoogleGenerativeAI -> Chat Google Generative AI）
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")

SearchMode = Literal["hybrid", "bm25", "vector"]


class Embedder(Protocol):
    """向量化接口协议：生产注入 GeminiEmbedder，单测注入离线假实现。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    """基于 Google Gemini Embedding API 的向量化封装。"""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        if settings.GOOGLE_API_KEY is None:
            raise ValueError("GOOGLE_API_KEY 未配置，无法初始化 GeminiEmbedder")
        self._client = GoogleGenerativeAIEmbeddings(
            model=model_name or settings.GEMINI_EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY.get_secret_value(),
        )

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """分批调用 Embedding 接口并在触发 429 限流时自动退避重试，避免大仓库爆 TPM 配额。"""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for attempt in range(3):
                try:
                    vectors.extend(self._client.embed_documents(batch))
                    break
                except Exception as exc:
                    if "429" in str(exc) and attempt < 2:
                        time.sleep(20 * (attempt + 1))
                        continue
                    raise
        return vectors

    def embed_query(self, text: str) -> list[float]:
        for attempt in range(3):
            try:
                return self._client.embed_query(text)
            except Exception as exc:
                if "429" in str(exc) and attempt < 2:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("embed_query retries exhausted")


def code_tokenize(text: str) -> list[str]:
    """面向代码与中文文档的混合分词器。"""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        # 1. 中文片段：输出单字 + 相邻双字（bigram），兼顾召回与词组精度
        if "\u4e00" <= raw[0] <= "\u9fff":
            tokens.extend(list(raw))
            if len(raw) >= 2:
                tokens.extend(raw[i : i + 2] for i in range(len(raw) - 1))
            continue

        # 2. 英文/代码标识符：既保留完整词（精确匹配），又按 _ 和驼峰拆分（语义子词匹配）
        lower_full = raw.lower()
        tokens.append(lower_full)
        sub_parts: list[str] = []
        for underscore_part in raw.split("_"):
            if not underscore_part:
                continue
            camel_parts = _CAMEL_RE.findall(underscore_part)
            sub_parts.extend(p.lower() for p in camel_parts if p)

        # 只有真正拆出了多个子词时才追加，避免重复推入完全相同的单个词
        if len(sub_parts) > 1 or (len(sub_parts) == 1 and sub_parts[0] != lower_full):
            tokens.extend(sub_parts)

    return tokens


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """对二维向量矩阵按行做 L2 归一化，归一化后矩阵点积即等于余弦相似度。"""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # 防止零向量除 0 产生 NaN
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def _chunk_index_text(chunk: Chunk) -> str:
    """拼接路径、符号名与正文作为索引文本，让文件路径和函数名也能被检索命中。"""
    return f"{chunk.file_path}\n{chunk.symbol_name}\n{chunk.content}"


class SearchResult(BaseModel):
    """单条检索命中结果，附带综合分数与两路原始排名，便于调试与评测归因。"""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


class HybridRetriever:
    """代码库混合检索引擎（支持 BM25、向量、RRF 混合三种模式及本地持久化）。"""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder: Embedder,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.embeddings = _l2_normalize(embeddings.astype(np.float32))
        tokenized_corpus = [code_tokenize(_chunk_index_text(c)) for c in chunks]
        # 语料为空时占位一个空文档，避免 BM25Okapi 除零
        self._bm25 = BM25Okapi(tokenized_corpus or [[""]])
        # 当极小仓库只有 1~2 个切片时，标准 BM25Okapi 的 log((N-df+0.5)/(df+0.5)) 会等于 0，
        # 给所有词项的 IDF 设极小正下界，既保证未命中文档仍为 0 分，又保证命中文档得分 > 0。
        for token, idf_val in self._bm25.idf.items():
            if idf_val <= 0.0:
                self._bm25.idf[token] = 1e-3

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], embedder: Embedder) -> "HybridRetriever":
        """从已切好的 Chunk 列表构建双路索引。"""
        if not chunks:
            return cls(chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32), embedder=embedder)

        texts = [_chunk_index_text(c) for c in chunks]
        raw_vectors = embedder.embed_documents(texts)
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        return cls(chunks=chunks, embeddings=matrix, embedder=embedder)

    @classmethod
    def from_repository(
        cls,
        repo_root: Path,
        embedder: Embedder,
        subdir: str = ".",
    ) -> "HybridRetriever":
        """直接对本地仓库完成分块并构建混合检索索引。"""
        chunks = chunk_repository(repo_root, subdir=subdir)
        return cls.from_chunks(chunks=chunks, embedder=embedder)

    def save(self, index_dir: Path, *, fingerprint: str = "") -> None:
        """将切片、向量和仓库指纹一起原子落盘。"""
        index_dir.mkdir(parents=True, exist_ok=True)
        chunks_data = [c.model_dump() for c in self.chunks]
        with NamedTemporaryFile(dir=index_dir, delete_on_close=False) as staged:
            np.savez_compressed(
                staged,
                chunks=json.dumps(chunks_data, ensure_ascii=False).encode("utf-8"),
                embeddings=self.embeddings,
                fingerprint=fingerprint,
            )
            staged.close()
            Path(staged.name).replace(index_dir / "index.npz")

    @classmethod
    def load(
        cls, index_dir: Path, embedder: Embedder, *, fingerprint: str | None = None
    ) -> "HybridRetriever":
        """从本地索引目录快速恢复混合检索器，无需重新调用 Embedding API。"""
        try:
            with np.load(index_dir / "index.npz") as data:
                if fingerprint is not None and data["fingerprint"].item() != fingerprint:
                    raise ValueError("索引与当前仓库不匹配")
                chunks_raw = json.loads(data["chunks"].item())
                embeddings = data["embeddings"]
        except FileNotFoundError:
            if fingerprint is not None:
                raise
            chunks_raw = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
            with np.load(index_dir / "vectors.npz") as data:
                embeddings = data["embeddings"]
        chunks = [Chunk.model_validate(item) for item in chunks_raw]
        return cls(chunks=chunks, embeddings=embeddings, embedder=embedder)

    def _bm25_ranking(self, query: str, limit: int) -> list[tuple[int, float]]:
        """返回 BM25 得分 > 0 的 `(chunk_idx, score)` 降序列表。"""
        query_tokens = code_tokenize(query)
        if not query_tokens or not self.chunks:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = np.argsort(scores)[::-1]
        results: list[tuple[int, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            results.append((int(idx), score))
            if len(results) >= limit:
                break
        return results

    def _vector_ranking(self, query: str, limit: int) -> list[tuple[int, float]]:
        """返回向量余弦相似度降序的 `(chunk_idx, cosine_score)` 列表。"""
        if not self.chunks:
            return []
        q_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []
        q_vec = q_vec / q_norm
        # 归一化后的矩阵点积即余弦相似度，千级切片耗时 < 1ms
        sims = self.embeddings @ q_vec
        ranked_indices = np.argsort(sims)[::-1][:limit]
        return [(int(idx), float(sims[idx])) for idx in ranked_indices]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """执行检索，支持 `bm25` / `vector` / `hybrid`（RRF 融合）三种模式。"""
        if top_k < 1:
            raise ValueError("top_k 必须大于等于 1")
        if not self.chunks or not query.strip():
            return []

        if mode == "bm25":
            bm25_hits = self._bm25_ranking(query, limit=top_k)
            return [
                SearchResult(chunk=self.chunks[idx], score=score, bm25_rank=rank)
                for rank, (idx, score) in enumerate(bm25_hits, start=1)
            ]

        if mode == "vector":
            vec_hits = self._vector_ranking(query, limit=top_k)
            return [
                SearchResult(chunk=self.chunks[idx], score=score, vector_rank=rank)
                for rank, (idx, score) in enumerate(vec_hits, start=1)
            ]

        # hybrid 模式：两路各取较宽候选集（至少 20 条或 4*top_k），再用 RRF 融合重排
        candidate_limit = min(len(self.chunks), max(top_k * 4, 20))
        bm25_hits = self._bm25_ranking(query, limit=candidate_limit)
        vec_hits = self._vector_ranking(query, limit=candidate_limit)

        bm25_rank_map = {idx: rank for rank, (idx, _) in enumerate(bm25_hits, start=1)}
        vec_rank_map = {idx: rank for rank, (idx, _) in enumerate(vec_hits, start=1)}

        all_candidate_ids = set(bm25_rank_map) | set(vec_rank_map)
        fused: list[SearchResult] = []
        for idx in all_candidate_ids:
            b_rank = bm25_rank_map.get(idx)
            v_rank = vec_rank_map.get(idx)
            score = 0.0
            if b_rank is not None:
                score += 1.0 / (rrf_k + b_rank)
            if v_rank is not None:
                score += 1.0 / (rrf_k + v_rank)
            fused.append(
                SearchResult(
                    chunk=self.chunks[idx],
                    score=score,
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )

        fused.sort(key=lambda item: item.score, reverse=True)
        return fused[:top_k]
