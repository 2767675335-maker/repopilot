"""安全的仓库只读工具（里程碑 M1 - Task 1.1）。

设计目标（也是 Agent 工程面试高频考点）：
1. 严格防御路径穿越（Path Traversal）：所有路径解析后都必须位于 `repo_root` 之内。
2. 目录剪枝跳过噪音目录（`.git`、`.venv`、`__pycache__`、`node_modules` 等），避免无效扫描。
3. 限制输出规模（最大文件数 / 最大行数 / 最大匹配数），防止大文件或大仓库撑爆 LLM 上下文窗口。
"""

import os
import re
from collections.abc import Iterator
from pathlib import Path

# 遍历时需要直接剪枝跳过的噪音目录名
IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"}
)


def resolve_safe_path(repo_root: Path, relative_path: str) -> Path:
    """将 `relative_path` 解析为 `repo_root` 内的绝对路径；若发生路径穿越则抛出 ValueError。"""
    # 1. 先规范化仓库根目录（解析相对路径、`.`、`..` 以及符号链接）
    root = repo_root.resolve()

    # 2. 拼接目标路径并同样 resolve：
    #    注意在 pathlib 中，如果 relative_path 是绝对路径（如 C:\Windows\win.ini），
    #    `root / relative_path` 会直接变成该绝对路径，下面的 is_relative_to 校验同样能拦截它。
    target = (root / relative_path).resolve()

    # 3. 严格校验解析后的真实路径是否仍在仓库根目录之内
    if not target.is_relative_to(root):
        raise ValueError(f"路径越界，禁止访问仓库外部路径: {relative_path}")

    return target


def _iter_safe_files(
    repo_root: Path, subdir: str = ".", *, exclude_dir: Path | None = None
) -> Iterator[tuple[str, Path]]:
    """安全遍历 `subdir` 下的所有普通文件，返回 `(POSIX相对路径, 绝对路径)` 迭代器。"""
    root = repo_root.resolve()
    base_dir = resolve_safe_path(root, subdir)

    if not base_dir.is_dir():
        raise ValueError(f"目标路径不存在或不是目录: {subdir}")

    # 使用 os.walk 而不是 rglob 的原因：
    # 修改 dirnames[:] 可以原地“剪枝”，不会深入遍历 .venv / node_modules 内部，性能高得多。
    for current_root, dirnames, filenames in os.walk(base_dir):
        # 过滤噪音目录并按字母排序，保证遍历顺序稳定可复现
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and Path(current_root, d) != exclude_dir
        )

        current_path = Path(current_root)
        for filename in sorted(filenames):
            file_path = current_path / filename
            # 防御符号链接逃逸：跳过指向仓库外部的软链接文件
            resolved = file_path.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                continue
            if exclude_dir is not None and resolved.is_relative_to(exclude_dir):
                continue

            # 统一使用 POSIX 风格路径（`/` 分隔），避免 Windows 反斜杠给 LLM 和测试带来差异
            rel_posix = resolved.relative_to(root).as_posix()
            yield rel_posix, resolved


def list_repo_files(repo_root: Path, subdir: str = ".", max_files: int = 200) -> list[str]:
    """返回 `subdir` 下按字母排序的相对文件路径列表，跳过 `IGNORED_DIRS` 并限制上限。"""
    if max_files < 1:
        raise ValueError("max_files 必须大于等于 1")

    results: list[str] = []
    for rel_posix, _ in _iter_safe_files(repo_root, subdir):
        results.append(rel_posix)
        if len(results) >= max_files:
            break

    # 再整体排序一次，确保不同目录层级的结果严格按字母顺序排列
    results.sort()
    return results


def read_file_lines(
    repo_root: Path,
    relative_path: str,
    start_line: int = 1,
    end_line: int = 200,
) -> str:
    """读取 UTF-8 文本文件中 `[start_line, end_line]`（1-based，含两端）并附带行号。"""
    # 1. 校验行号范围参数合法性
    if start_line < 1:
        raise ValueError("start_line 必须大于等于 1")
    if end_line < start_line:
        raise ValueError("end_line 必须大于等于 start_line")

    # 2. 安全解析路径并确认是普通文件
    target = resolve_safe_path(repo_root, relative_path)
    if not target.is_file():
        raise FileNotFoundError(f"文件不存在或不是普通文件: {relative_path}")

    # 3. 读取文本，拦截二进制或非 UTF-8 文件
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"文件不是有效的 UTF-8 文本文件: {relative_path}") from exc

    if "\x00" in content:
        raise ValueError(f"检测到二进制内容（包含 NUL 字节），拒绝读取: {relative_path}")

    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return "(空文件)"
    if start_line > total_lines:
        return f"(起始行 {start_line} 超出文件总行数 {total_lines})"

    # 4. 切片并按 `行号: 内容` 格式化，方便 Agent 在回答中准确引用行号
    selected = lines[start_line - 1 : end_line]
    formatted = [f"{line_no}: {text}" for line_no, text in enumerate(selected, start=start_line)]

    # 5. 超长时追加明确的截断提示，引导 Agent 按需分页继续读取
    if end_line < total_lines:
        formatted.append(
            f"... (已截断，文件共 {total_lines} 行，可调整 start_line/end_line 继续读取)"
        )

    return "\n".join(formatted)


def search_code(
    repo_root: Path,
    pattern: str,
    subdir: str = ".",
    max_matches: int = 50,
) -> list[str]:
    """在 UTF-8 文本文件中按正则 `pattern` 搜索，返回 `相对路径:行号: 行内容` 列表。"""
    if max_matches < 1:
        raise ValueError("max_matches 必须大于等于 1")

    # 1. 提前编译正则表达式，把语法错误统一转成友好的 ValueError
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"非法正则表达式 '{pattern}': {exc}") from exc

    matches: list[str] = []

    # 2. 逐个扫描安全范围内的文件，遇到二进制或无权限文件自动跳过
    for rel_posix, file_path in _iter_safe_files(repo_root, subdir):
        try:
            text = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        # 跳过包含 NUL 字节的二进制文件（某些二进制文件偶发也能通过 UTF-8 解码）
        if "\x00" in text:
            continue

        # 3. 逐行匹配并收集结果，达到 max_matches 立刻停止以保护上下文长度
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{rel_posix}:{line_no}: {line.rstrip()}")
                if len(matches) >= max_matches:
                    return matches

    return matches
