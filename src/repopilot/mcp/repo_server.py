"""RepoPilot 标准 MCP Server（基于官方 FastMCP，里程碑 M3 - Task 3.1）。

为什么把仓库工具升级成独立 MCP Server？
1. 工具与大模型彻底解耦：任何支持 MCP 的客户端（LangGraph、Cursor、Claude Desktop 等）
   都能通过标准 stdio 协议复用这套安全读代码 + 混合 RAG 工具，无需重复写胶水代码。
2. 服务端强制安全边界：`repo_root` 在 MCP 服务端启动时锁定（CLI `--repo-root` 或环境变量），
   客户端/模型永远无法在工具参数中篡改根目录。

独立启动方式：
    python -m repopilot.mcp.repo_server --repo-root C:/Users/27676/AI/repopilot
"""

import argparse
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from repopilot.config import get_settings
from repopilot.rag.store import RagIndexManager, get_default_rag_manager
from repopilot.tools.repo_tools import list_repo_files, read_file_lines, search_code


def create_repo_mcp_server(
    repo_root: Path,
    rag_manager: RagIndexManager | None = None,
) -> MCPServer:
    """创建绑定到指定仓库根目录的标准 MCPServer 实例（支持注入测试用 rag_manager）。"""
    resolved_root = repo_root.resolve()
    mcp = MCPServer("repopilot-repo")

    @mcp.tool()
    def list_files(subdir: str = ".", max_files: int = 200) -> str:
        """列出仓库指定子目录下的文件（自动跳过 .git / .venv 等噪音目录）。"""
        try:
            files = list_repo_files(resolved_root, subdir=subdir, max_files=max_files)
        except (ValueError, FileNotFoundError) as exc:
            return f"工具调用失败: {exc}"
        return "\n".join(files) if files else "(该目录下没有找到文件)"

    @mcp.tool()
    def read_file(relative_path: str, start_line: int = 1, end_line: int = 200) -> str:
        """按 1-based 行号区间读取仓库内 UTF-8 文本文件内容（输出带行号）。"""
        try:
            return read_file_lines(
                resolved_root,
                relative_path=relative_path,
                start_line=start_line,
                end_line=end_line,
            )
        except (ValueError, FileNotFoundError) as exc:
            return f"工具调用失败: {exc}"

    @mcp.tool()
    def search_repo_code(pattern: str, subdir: str = ".", max_matches: int = 50) -> str:
        """使用正则表达式在仓库源码中搜索符号或关键词，返回 `路径:行号: 内容`。"""
        try:
            matches = search_code(
                resolved_root,
                pattern=pattern,
                subdir=subdir,
                max_matches=max_matches,
            )
        except (ValueError, FileNotFoundError) as exc:
            return f"工具调用失败: {exc}"
        return "\n".join(matches) if matches else f"(未找到匹配 '{pattern}' 的代码)"

    @mcp.tool()
    def retrieve_knowledge(
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "bm25", "vector"] = "hybrid",
    ) -> str:
        """通过混合 RAG（BM25 + 向量 + RRF 融合）检索最相关的代码与文档切片。"""
        clamped_k = max(1, min(top_k, 10))
        manager = rag_manager or get_default_rag_manager()
        try:
            retriever = manager.get_retriever(resolved_root)
            hits = retriever.search(query, top_k=clamped_k, mode=mode)
        except (ValueError, FileNotFoundError) as exc:
            return f"工具调用失败: {exc}"
        if not hits:
            return f"(混合检索未找到与 '{query}' 相关的内容)"
        return "\n\n".join(
            f"[{i}] {h.chunk.file_path}:{h.chunk.start_line}-{h.chunk.end_line} "
            f"({h.chunk.symbol_name} | score={h.score:.4f})\n{h.chunk.content[:800]}"
            for i, h in enumerate(hits, start=1)
        )

    return mcp


def main() -> None:
    """CLI 入口：默认以 stdio 传输协议运行 MCP Server。"""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run RepoPilot MCP Server over stdio.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="允许 MCP 服务访问的代码仓库根目录（默认读取 .env 中的 TARGET_REPO_PATH）",
    )
    args = parser.parse_args()
    root = args.repo_root or get_settings().TARGET_REPO_PATH
    server = create_repo_mcp_server(root)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
