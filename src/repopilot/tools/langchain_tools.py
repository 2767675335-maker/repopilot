"""将底层的安全仓库工具包装为 LangChain / LangGraph Tool（里程碑 M1 - Task 1.2）。

核心设计亮点：
1. 使用 `InjectedState("repo_root")` 把仓库根目录隐藏在状态注入里：
   LLM 看不到也无法在 tool_calls 参数中伪造 `repo_root`，从 Schema 层杜绝提示词注入越权。
2. 统一捕获 `ValueError / FileNotFoundError` 并返回可读错误文本给 LLM，
   让 Agent 能够自我纠错（例如调整路径或正则），而不是直接把整条请求打崩。
"""

from pathlib import Path
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState

from repopilot.tools.repo_tools import list_repo_files, read_file_lines, search_code


@tool("list_files")
def list_files_tool(
    repo_root: Annotated[str, InjectedState("repo_root")],
    subdir: str = ".",
    max_files: int = 200,
) -> str:
    """列出代码仓库中指定子目录下的文件列表（自动跳过 .git / .venv 等噪音目录）。

    Args:
        subdir: 相对仓库根目录的子目录路径，默认 "." 表示整个仓库。
        max_files: 最多返回的文件数量，默认 200。
    """
    try:
        files = list_repo_files(Path(repo_root), subdir=subdir, max_files=max_files)
    except (ValueError, FileNotFoundError) as exc:
        return f"工具调用失败: {exc}"

    if not files:
        return "(该目录下没有找到文件)"
    return "\n".join(files)


@tool("read_file")
def read_file_tool(
    repo_root: Annotated[str, InjectedState("repo_root")],
    relative_path: str,
    start_line: int = 1,
    end_line: int = 200,
) -> str:
    """按 1-based 行号范围读取仓库内 UTF-8 文本文件内容（输出带行号）。

    Args:
        relative_path: 相对仓库根目录的文件路径，例如 "src/repopilot/config.py"。
        start_line: 起始行号（从 1 开始，含）。
        end_line: 结束行号（含），单次建议不超过 200 行。
    """
    try:
        return read_file_lines(
            Path(repo_root),
            relative_path=relative_path,
            start_line=start_line,
            end_line=end_line,
        )
    except (ValueError, FileNotFoundError) as exc:
        return f"工具调用失败: {exc}"


@tool("search_code")
def search_code_tool(
    repo_root: Annotated[str, InjectedState("repo_root")],
    pattern: str,
    subdir: str = ".",
    max_matches: int = 50,
) -> str:
    """使用正则表达式在仓库源码中搜索关键词或符号定义，返回 `路径:行号: 内容`。

    Args:
        pattern: 正则表达式，例如 "def resolve_safe_path" 或 "class .*Settings"。
        subdir: 限定搜索的子目录，默认 "." 表示整个仓库。
        max_matches: 最多返回的匹配行数，默认 50。
    """
    try:
        matches = search_code(
            Path(repo_root),
            pattern=pattern,
            subdir=subdir,
            max_matches=max_matches,
        )
    except (ValueError, FileNotFoundError) as exc:
        return f"工具调用失败: {exc}"

    if not matches:
        return f"(未找到匹配 '{pattern}' 的代码)"
    return "\n".join(matches)


# 导出给 LangGraph ToolNode 和 LLM bind_tools 使用的工具列表
REPO_TOOLS: list[BaseTool] = [list_files_tool, read_file_tool, search_code_tool]
