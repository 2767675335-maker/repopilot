"""repo_tools 安全仓库只读工具的单元测试（M1 - Task 1.1）。"""

from pathlib import Path

import pytest

from repopilot.tools.repo_tools import (
    list_repo_files,
    read_file_lines,
    resolve_safe_path,
    search_code,
)


def _create_sample_repo(tmp_path: Path) -> Path:
    """在 pytest 临时目录中构造一个用于测试的微型代码仓库。"""
    repo = tmp_path / "sample_repo"
    repo.mkdir()

    # 正常源码与文档文件
    (repo / "README.md").write_text("# Sample Repo\nHello RepoPilot\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text(
        "def greet(name: str) -> str:\n"
        "    return f'Hello, {name}!'\n"
        "\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    # 噪音目录（应当被 list_repo_files 和 search_code 忽略）
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("greet_in_git_should_be_ignored\n", encoding="utf-8")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "lib.py").write_text("def greet(): pass\n", encoding="utf-8")

    # 二进制文件（应当在 search_code 中被安全跳过，在 read_file_lines 中拒绝读取）
    (repo / "src" / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\xff")

    # 仓库外部的敏感文件（用于验证路径穿越攻击会被拦截）
    (tmp_path / "secret.txt").write_text("TOP_SECRET_DATA\n", encoding="utf-8")

    return repo


def test_resolve_safe_path_allows_internal_and_blocks_traversal(tmp_path: Path) -> None:
    """验证合法路径能正常解析，而 ../ 穿越和外部绝对路径都会被拦截。"""
    repo = _create_sample_repo(tmp_path)

    # 合法相对路径
    safe = resolve_safe_path(repo, "src/app.py")
    assert safe == (repo / "src" / "app.py").resolve()

    # 相对路径向上穿越逃逸
    with pytest.raises(ValueError, match="路径越界"):
        resolve_safe_path(repo, "../secret.txt")

    # 传入仓库外部的绝对路径同样必须拦截
    outside_abs = str((tmp_path / "secret.txt").resolve())
    with pytest.raises(ValueError, match="路径越界"):
        resolve_safe_path(repo, outside_abs)


def test_list_repo_files_ignores_noise_dirs_and_respects_limit(tmp_path: Path) -> None:
    """验证列出文件时会忽略 .git / .venv，支持子目录和数量上限。"""
    repo = _create_sample_repo(tmp_path)

    all_files = list_repo_files(repo)
    assert all_files == ["README.md", "src/app.py", "src/image.bin"]

    # 限定只列 src 子目录
    src_files = list_repo_files(repo, subdir="src")
    assert src_files == ["src/app.py", "src/image.bin"]

    # 限制最大返回数量
    limited = list_repo_files(repo, max_files=2)
    assert len(limited) == 2

    # 子目录路径穿越同样被拦截
    with pytest.raises(ValueError, match="路径越界"):
        list_repo_files(repo, subdir="..")


def test_read_file_lines_formats_line_numbers_and_truncates(tmp_path: Path) -> None:
    """验证带行号切片读取、超长截断提示以及异常参数校验。"""
    repo = _create_sample_repo(tmp_path)

    # 只读前 2 行，应该触发截断提示（总计 5 行）
    snippet = read_file_lines(repo, "src/app.py", start_line=1, end_line=2)
    assert "1: def greet(name: str) -> str:" in snippet
    assert "2:     return f'Hello, {name}!'" in snippet
    assert "已截断" in snippet
    assert "共 5 行" in snippet

    # 读到文件末尾时不应出现截断提示
    tail = read_file_lines(repo, "src/app.py", start_line=4, end_line=10)
    assert "4: def add(a: int, b: int) -> int:" in tail
    assert "5:     return a + b" in tail
    assert "已截断" not in tail

    # 非法行号区间
    with pytest.raises(ValueError):
        read_file_lines(repo, "src/app.py", start_line=0, end_line=5)
    with pytest.raises(ValueError):
        read_file_lines(repo, "src/app.py", start_line=5, end_line=2)

    # 不存在的文件
    with pytest.raises(FileNotFoundError):
        read_file_lines(repo, "src/not_exists.py")

    # 二进制文件拒绝读取
    with pytest.raises(ValueError, match="UTF-8"):
        read_file_lines(repo, "src/image.bin")


def test_search_code_matches_skips_binary_and_validates_regex(tmp_path: Path) -> None:
    """验证正则搜索能正确命中、忽略噪音与二进制文件、限制条数并校验非法正则。"""
    repo = _create_sample_repo(tmp_path)

    # 只应命中 src/app.py，不应命中 .git 和 .venv 中的同名内容
    hits = search_code(repo, r"def \w+\(")
    assert hits == [
        "src/app.py:1: def greet(name: str) -> str:",
        "src/app.py:4: def add(a: int, b: int) -> int:",
    ]

    # 限制最大匹配数
    one_hit = search_code(repo, r"def \w+\(", max_matches=1)
    assert len(one_hit) == 1

    # 非法正则表达式应抛出 ValueError
    with pytest.raises(ValueError, match="非法正则表达式"):
        search_code(repo, "[unclosed_group")
