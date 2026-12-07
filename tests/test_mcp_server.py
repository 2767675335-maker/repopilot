"""标准 FastMCP 服务端测试（M3 - Task 3.1）。"""

from pathlib import Path

from repopilot.mcp.repo_server import create_repo_mcp_server
from repopilot.rag.store import RagIndexManager


class _DummyEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.1] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.1]


async def test_mcp_server_registers_tools_and_enforces_safety(tmp_path: Path) -> None:
    """验证 MCP Server 注册了 4 个标准工具、支持正常调用并拦截路径穿越。"""
    repo = tmp_path / "mcp_repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", "utf-8")
    (tmp_path / "secret.txt").write_text("SECRET", "utf-8")

    rag_mgr = RagIndexManager(index_root=tmp_path / "rag", embedder=_DummyEmbedder())
    server = create_repo_mcp_server(repo, rag_manager=rag_mgr)

    # 1. 验证 MCP 协议暴露的工具清单
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {"list_files", "read_file", "search_repo_code", "retrieve_knowledge"}

    # 2. 通过标准 MCP call_tool 执行 list_files 与 search_repo_code
    list_res = await server.call_tool("list_files", {"subdir": "."})
    assert "calc.py" in str(list_res)

    search_res = await server.call_tool("search_repo_code", {"pattern": "def add"})
    assert "calc.py:1" in str(search_res)

    # 3. 路径穿越攻击被服务端拦截，不暴露外部文件内容
    escape_res = await server.call_tool("read_file", {"relative_path": "../secret.txt"})
    assert "路径越界" in str(escape_res)
    assert "SECRET" not in str(escape_res)
