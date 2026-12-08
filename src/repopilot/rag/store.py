"""RAG 索引生命周期管理器（内存缓存 + 磁盘持久化，里程碑 M2 - Task 2.2）。

为什么需要这层管理器？
- 如果每次 Agent 调用 `retrieve_knowledge` 都重新对整个仓库算一遍 Embedding，
  不仅每次多花几秒，还会浪费大量 Embedding Token。
- 本模块采用两级缓存：
  1. 进程内存字典缓存；
  2. 本地磁盘目录 `data/rag_index/<仓库路径哈希>/`（服务重启后直接 load，无需重算）；
  3. 检索前检查索引文件的路径和元数据，发现仓库变化时自动重建。
"""

import hashlib
import json
from pathlib import Path
from threading import Lock
from zipfile import BadZipFile

from repopilot.config import get_settings
from repopilot.rag.chunker import chunk_repository, iter_indexable_files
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
        self._cache: dict[Path, tuple[str, HybridRetriever]] = {}
        self._lock = Lock()

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = GeminiEmbedder()
        return self._embedder

    def index_dir_for(self, repo_root: Path) -> Path:
        """根据仓库规范化绝对路径生成稳定的索引子目录，避免不同仓库互相覆盖。"""
        resolved_key = str(repo_root.resolve())
        digest = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()[:12]
        return self._index_root / digest

    def _fingerprint(self, repo_root: Path, exclude_dir: Path) -> str:
        fingerprint = hashlib.sha256(get_settings().GEMINI_EMBEDDING_MODEL.encode("utf-8"))
        for relative_path, path in iter_indexable_files(repo_root, exclude_dir=exclude_dir):
            try:
                metadata = path.stat()
            except FileNotFoundError:
                continue
            entry = (
                relative_path,
                metadata.st_ino,
                metadata.st_size,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
            )
            fingerprint.update(json.dumps(entry).encode("utf-8") + b"\n")
        return fingerprint.hexdigest()

    def build_index(self, repo_root: Path, *, force_rebuild: bool = True) -> HybridRetriever:
        """为指定仓库构建（或从缓存加载）混合检索索引并落盘。"""
        resolved = repo_root.resolve()
        index_dir = self.index_dir_for(resolved)
        cache_root = self._index_root.resolve()
        exclude_dir = index_dir.resolve() if cache_root == resolved else cache_root

        with self._lock:
            fingerprint = self._fingerprint(resolved, exclude_dir)
            if not force_rebuild:
                cached = self._cache.get(resolved)
                if cached is not None and cached[0] == fingerprint:
                    return cached[1]
                try:
                    retriever = HybridRetriever.load(
                        index_dir, embedder=self._get_embedder(), fingerprint=fingerprint
                    )
                except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                    pass
                else:
                    self._cache[resolved] = (fingerprint, retriever)
                    return retriever

            for _ in range(2):
                chunks = chunk_repository(resolved, exclude_dir=exclude_dir)
                retriever = HybridRetriever.from_chunks(chunks, embedder=self._get_embedder())
                current_fingerprint = self._fingerprint(resolved, exclude_dir)
                if fingerprint == current_fingerprint:
                    retriever.save(index_dir, fingerprint=fingerprint)
                    self._cache[resolved] = (fingerprint, retriever)
                    return retriever
                fingerprint = current_fingerprint
            raise RuntimeError("仓库在索引构建期间持续变化，请稍后重试。")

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
