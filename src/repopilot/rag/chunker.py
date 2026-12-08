"""结构感知代码与文档分块器（里程碑 M2 - Task 2.1 第 1 步）。

核心设计（面试高频考点）：
1. Python 文件用标准库 `ast.parse` 按完整的函数/类边界切块，连带装饰器一起保留，
   避免固定字数硬切把函数签名和实现切碎。
2. 容错降级机制：
   - 遇到有语法错误（SyntaxError）的 `.py` 文件，不崩溃，自动降级为按行滑窗切块；
   - 遇到只有全局常量、没有任何函数/类的 `.py` 文件，同样降级为按行切块；
   - 遇到超长函数/类（超过 max_lines），保留 symbol_name 并按滑窗细分。
3. Markdown 文件按标题层级（# / ## / ###）切块，保留章节标题与精确行号。
"""

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from repopilot.tools.repo_tools import _iter_safe_files

# 默认只索引常见代码与文档后缀，跳过锁文件与非源码噪音
INDEXABLE_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".md", ".toml", ".yaml", ".yml", ".json", ".txt", ".sql", ".sh"}
)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class Chunk(BaseModel):
    """单个可检索的代码/文档切片，自带溯源所需的精确文件与行号元数据。"""

    chunk_id: str
    file_path: str
    symbol_name: str
    kind: str
    start_line: int
    end_line: int
    content: str


def chunk_by_lines(
    file_path: str,
    text: str,
    *,
    max_lines: int = 60,
    overlap: int = 10,
    kind: str = "text",
    symbol_name: str = "<lines>",
    base_line: int = 1,
) -> list[Chunk]:
    """按固定行数 + 重叠滑窗切分文本（通用兜底分块器）。"""
    if max_lines < 1:
        raise ValueError("max_lines 必须大于等于 1")
    if overlap < 0 or overlap >= max_lines:
        raise ValueError("overlap 必须满足 0 <= overlap < max_lines")

    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[Chunk] = []
    step = max_lines - overlap
    idx = 0
    while idx < len(lines):
        end_idx = min(idx + max_lines, len(lines))
        slice_lines = lines[idx:end_idx]
        start_line = base_line + idx
        end_line = base_line + end_idx - 1
        chunk_text = "\n".join(slice_lines).strip("\n")
        if chunk_text.strip():
            chunks.append(
                Chunk(
                    chunk_id=f"{file_path}:{start_line}-{end_line}",
                    file_path=file_path,
                    symbol_name=symbol_name,
                    kind=kind,
                    start_line=start_line,
                    end_line=end_line,
                    content=chunk_text,
                )
            )
        if end_idx >= len(lines):
            break
        idx += step

    return chunks


def chunk_python_file(
    file_path: str,
    text: str,
    *,
    max_lines: int = 80,
    overlap: int = 10,
) -> list[Chunk]:
    """使用 Python AST 按顶层函数/类边界切分源码；语法错误或无定义时自动降级。"""
    lines = text.splitlines()
    if not lines:
        return []

    # 1. 解析 AST；若文件正在编辑存在语法错误，不抛异常，降级为按行切块
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return chunk_by_lines(
            file_path,
            text,
            max_lines=max_lines,
            overlap=overlap,
            kind="python_fallback",
            symbol_name="<syntax_fallback>",
        )

    # 2. 提取顶层函数（def / async def）和类（class）
    chunks: list[Chunk] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        # 把装饰器行也包含进起始行，防止 @tool / @app.get 与函数定义割裂
        decorator_lines = [d.lineno for d in node.decorator_list]
        start_line = min([node.lineno, *decorator_lines])
        end_line = node.end_lineno or node.lineno

        kind = "python_class" if isinstance(node, ast.ClassDef) else "python_func"
        symbol = f"class {node.name}" if isinstance(node, ast.ClassDef) else f"def {node.name}"
        block_text = "\n".join(lines[start_line - 1 : end_line])

        # 如果单个类或函数超长，在保留 symbol_name 和准确行号的前提下再滑窗细分
        if (end_line - start_line + 1) > max_lines:
            chunks.extend(
                chunk_by_lines(
                    file_path,
                    block_text,
                    max_lines=max_lines,
                    overlap=overlap,
                    kind=kind,
                    symbol_name=symbol,
                    base_line=start_line,
                )
            )
        else:
            chunks.append(
                Chunk(
                    chunk_id=f"{file_path}:{start_line}-{end_line}",
                    file_path=file_path,
                    symbol_name=symbol,
                    kind=kind,
                    start_line=start_line,
                    end_line=end_line,
                    content=block_text,
                )
            )

    # 3. 如果文件里没有任何函数/类（例如 __init__.py 或纯常量配置），降级为模块级切块
    if not chunks:
        return chunk_by_lines(
            file_path,
            text,
            max_lines=max_lines,
            overlap=overlap,
            kind="python_module",
            symbol_name="<module>",
        )

    return chunks


def chunk_markdown_file(
    file_path: str,
    text: str,
    *,
    max_lines: int = 80,
    overlap: int = 10,
) -> list[Chunk]:
    """按 Markdown 标题（# ~ ######）切分文档，保留章节名与起止行号。"""
    lines = text.splitlines()
    if not lines:
        return []

    sections: list[tuple[str, int, list[str]]] = []
    current_title = "<intro>"
    current_start = 1
    current_lines: list[str] = []

    for line_no, line in enumerate(lines, start=1):
        match = _MD_HEADING_RE.match(line)
        if match:
            # 遇到新标题，先封存上一章节
            if current_lines and any(item.strip() for item in current_lines):
                sections.append((current_title, current_start, current_lines))
            current_title = match.group(2).strip()
            current_start = line_no
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and any(item.strip() for item in current_lines):
        sections.append((current_title, current_start, current_lines))

    chunks: list[Chunk] = []
    for title, start_line, sec_lines in sections:
        sec_text = "\n".join(sec_lines).strip("\n")
        if len(sec_lines) > max_lines:
            chunks.extend(
                chunk_by_lines(
                    file_path,
                    sec_text,
                    max_lines=max_lines,
                    overlap=overlap,
                    kind="markdown",
                    symbol_name=title,
                    base_line=start_line,
                )
            )
        else:
            end_line = start_line + len(sec_lines) - 1
            chunks.append(
                Chunk(
                    chunk_id=f"{file_path}:{start_line}-{end_line}",
                    file_path=file_path,
                    symbol_name=title,
                    kind="markdown",
                    start_line=start_line,
                    end_line=end_line,
                    content=sec_text,
                )
            )

    return chunks


def chunk_file(file_path: str, text: str) -> list[Chunk]:
    """根据文件后缀自动分派到最合适的结构感知分块器。"""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".py":
        return chunk_python_file(file_path, text)
    if suffix == ".md":
        return chunk_markdown_file(file_path, text)
    return chunk_by_lines(file_path, text, kind="text", symbol_name=Path(file_path).name)


def iter_indexable_files(
    repo_root: Path, subdir: str = ".", *, exclude_dir: Path | None = None
) -> Iterator[tuple[str, Path]]:
    for rel_posix, abs_path in _iter_safe_files(repo_root, subdir, exclude_dir=exclude_dir):
        if abs_path.suffix.lower() in INDEXABLE_SUFFIXES:
            yield rel_posix, abs_path


def chunk_repository(
    repo_root: Path, subdir: str = ".", *, exclude_dir: Path | None = None
) -> list[Chunk]:
    """安全遍历目标仓库并切分所有可索引的源码与文档文件。"""
    all_chunks: list[Chunk] = []
    for rel_posix, abs_path in iter_indexable_files(repo_root, subdir, exclude_dir=exclude_dir):
        try:
            text = abs_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if "\x00" in text:
            continue
        all_chunks.extend(chunk_file(rel_posix, text))
    return all_chunks
