"""RAG 索引生命周期管理器（内存缓存 + 磁盘持久化，里程碑 M2 - Task 2.2）。

为什么需要这层管理器？
- 如果每次 Agent 调用 `retrieve_knowledge` 都重新对整个仓库算一遍 Embedding，
  不仅每次多花几秒，还会浪费大量 Embedding Token。
- 本模块采用两级缓存：
  1. 进程内存字典缓存（毫秒级命中）；
  2. 本地磁盘目录 `data/rag_index/<仓库路径哈希>/`（服务重启后直接 load，无需重算）；
  3. 支持 `build_index(..., force_rebuild=True)` 在代码更新后主动重建索引。
"""

import hashlib
from pathlib import Path

from repopilot.config import get_settings
from repopilot.rag.retriever import Embedder, GeminiEmbedder, HybridRetriever


class RagIndexManager:
    """按仓库路径隔离管理混合检索索引（支持依赖注入假 Embedder 用于离线测试）。"""

    def __init__(
        self,
        index_root: Path | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self._index_root = index_root or Path("data/rag_index")
        self._embedder = embedder
        self._cache: dict[str, HybridRetriever] = {}

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = GeminiEmbedder()
        return self._embedder

    def index_dir_for(self, repo_root: Path) -> Path:
        """根据仓库规范化绝对路径生成稳定的索引子目录，避免不同仓库互相覆盖。"""
        resolved_key = str(repo_root.resolve())
        digest = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()[:12]
        return self._index_root / digest

    def build_index(self, repo_root: Path, *, force_rebuild: bool = True) -> HybridRetriever:
        """为指定仓库构建（或从缓存加载）混合检索索引并落盘。"""
        resolved = repo_root.resolve()
        cache_key = str(resolved)
        index_dir = self.index_dir_for(resolved)

        if not force_rebuild:
            if cache_key in self._cache:
                return self._cache[cache_key]
            if (index_dir / "chunks.json").is_file() and (index_dir / "vectors.npz").is_file():
                retriever = HybridRetriever.load(index_dir, embedder=self._get_embedder())
                self._cache[cache_key] = retriever
                return retriever

        retriever = HybridRetriever.from_repository(resolved, embedder=self._get_embedder())
        retriever.save(index_dir)
        self._cache[cache_key] = retriever
        return retriever

    def get_retriever(self, repo_root: Path) -> HybridRetriever:
        """获取仓库的检索器：优先读内存缓存 -> 其次读磁盘 -> 首次使用时自动构建。"""
        return self.build_index(repo_root, force_rebuild=False)


# 默认全局索引管理器（工具层与 FastAPI 共用同一份内存缓存，避免重复建索引）
_default_manager: RagIndexManager | None = None


def get_default_rag_manager() -> RagIndexManager:
    global _default_manager
    if _default_manager is None:
        settings = get_settings()
        index_root = settings.SQLITE_DB_PATH.parent / "rag_index"
        _default_manager = RagIndexManager(index_root=index_root)
    return _default_manager


def set_default_rag_manager(manager: RagIndexManager | None) -> None:
    """允许应用启动或单元测试替换默认索引管理器。"""
    global _default_manager
    _default_manager = manager
