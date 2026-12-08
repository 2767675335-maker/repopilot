"""M2 Task 2.2 集成测试：RagIndexManager、/index、/retrieve 与 Agent 工具挂载。"""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from repopilot.api.main import create_app
from repopilot.graph.agent import build_agent_graph
from repopilot.rag.store import RagIndexManager, set_default_rag_manager


class SimpleOfflineEmbedder:
    """离线测试用向量器：记录调用次数，便于断言缓存生效。"""

    def __init__(self) -> None:
        self.doc_calls = 0

    def _encode(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            float(any(w in lower for w in ("安全", "越界", "path", "safe"))) + 0.01,
            float(any(w in lower for w in ("数据库", "持久化", "sqlite", "save"))) + 0.01,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakeRagToolChatModel(BaseChatModel):
    """模拟 Agent 调用 `retrieve_knowledge` 工具并总结回答的假模型。"""

    responses: list[AIMessage]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-rag-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeRagToolChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ):
        from langchain_core.outputs import ChatGeneration, ChatResult

        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        msg = self.responses[idx].model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "security.py").write_text(
        "def check_safe_path(p: str) -> bool:\n    # 防止路径越界访问\n    return '..' not in p\n",
        encoding="utf-8",
    )
    (repo / "storage.py").write_text(
        "def save_checkpoint() -> None:\n    # SQLite 数据库持久化保存\n    pass\n",
        encoding="utf-8",
    )
    return repo


def test_rag_index_manager_caches_memory_and_disk(tmp_path: Path) -> None:
    """验证 RagIndexManager 的内存缓存与磁盘恢复都能避免重复调用 Embedding。"""
    repo = _make_repo(tmp_path)
    embedder = SimpleOfflineEmbedder()
    index_root = tmp_path / "rag_cache"

    # 1. 首次构建：调用 1 次 embed_documents 并落盘
    mgr1 = RagIndexManager(index_root=index_root, embedder=embedder)
    r1 = mgr1.get_retriever(repo)
    assert len(r1.chunks) == 2
    assert embedder.doc_calls == 1

    # 2. 再次获取：命中内存缓存，不重算 Embedding
    mgr1.get_retriever(repo)
    assert embedder.doc_calls == 1

    # 3. 新建管理器实例（模拟重启）：从磁盘 load，依然不重算 Embedding
    mgr2 = RagIndexManager(index_root=index_root, embedder=embedder)
    r2 = mgr2.get_retriever(repo)
    assert len(r2.chunks) == 2
    assert embedder.doc_calls == 1

    # 4. 强制重建：才会再次调用 embed_documents
    mgr2.build_index(repo, force_rebuild=True)
    assert embedder.doc_calls == 2


def test_rag_refreshes_after_workspace_changes(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    index_root = repo / "data" / "rag_index"
    embedder = SimpleOfflineEmbedder()
    manager = RagIndexManager(index_root=index_root, embedder=embedder)
    manager.get_retriever(repo)

    # 旧版索引的 JSON 文件不应被当作源码加入新索引。
    (manager.index_dir_for(repo) / "chunks.json").write_text("[]", encoding="utf-8")
    (repo / "security.py").unlink()
    (repo / "storage.py").write_text("def persist_records():\n    pass\n", encoding="utf-8")
    (repo / "guide.md").write_text("# Migration\n", encoding="utf-8")

    restarted = RagIndexManager(index_root=index_root, embedder=embedder)
    updated = restarted.get_retriever(repo)
    assert {chunk.file_path for chunk in updated.chunks} == {"storage.py", "guide.md"}
    hit = updated.search("persist_records", mode="bm25")[0]
    assert "def persist_records():" in hit.chunk.content
    assert restarted.get_retriever(repo) is updated
    assert manager.get_retriever(repo).chunks == updated.chunks
    assert embedder.doc_calls == 2


def test_api_index_and_retrieve_endpoints(tmp_path: Path) -> None:
    """验证 FastAPI /index 与 /retrieve 接口在三种模式下都能正常工作。"""
    repo = _make_repo(tmp_path)
    embedder = SimpleOfflineEmbedder()
    rag_mgr = RagIndexManager(index_root=tmp_path / "rag_api", embedder=embedder)

    app = create_app(
        llm=FakeRagToolChatModel(responses=[]),
        db_path=tmp_path / "api.db",
        rag_manager=rag_mgr,
    )

    with TestClient(app) as client:
        idx_resp = client.post(
            "/index",
            json={"repo_path": str(repo), "force_rebuild": True},
        )
        assert idx_resp.status_code == 200
        idx_body = idx_resp.json()
        assert idx_body["chunk_count"] == 2
        assert idx_body["elapsed_ms"] >= 0

        for mode in ("bm25", "vector", "hybrid"):
            ret_resp = client.post(
                "/retrieve",
                json={
                    "query": "SQLite 持久化",
                    "repo_path": str(repo),
                    "top_k": 2,
                    "mode": mode,
                },
            )
            assert ret_resp.status_code == 200
            ret_body = ret_resp.json()
            assert ret_body["mode"] == mode
            assert ret_body["results"][0]["chunk"]["file_path"] == "storage.py"


async def test_agent_invokes_retrieve_knowledge_tool(tmp_path: Path) -> None:
    """验证 LangGraph Agent 能通过 InjectedState 自动调用 retrieve_knowledge 工具。"""
    repo = _make_repo(tmp_path)
    embedder = SimpleOfflineEmbedder()
    set_default_rag_manager(RagIndexManager(index_root=tmp_path / "rag_agent", embedder=embedder))

    try:
        fake_llm = FakeRagToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "retrieve_knowledge",
                            "args": {"query": "路径越界安全校验", "top_k": 2},
                            "id": "call_rag_1",
                        }
                    ],
                ),
                AIMessage(content="路径越界校验在 `security.py:1-3` 的 `check_safe_path` 实现。"),
            ]
        )
        graph = build_agent_graph(llm=fake_llm)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="路径安全怎么做的？")], "repo_root": str(repo)}
        )

        tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
        assert "security.py:1-3" in str(tool_msg.content)
        assert "check_safe_path" in str(tool_msg.content)
    finally:
        set_default_rag_manager(None)
