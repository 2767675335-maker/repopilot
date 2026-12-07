"""AST 与 Markdown 结构感知分块器的单元测试（M2 - Task 2.1 第 1 步）。"""

from pathlib import Path

from repopilot.rag.chunker import (
    chunk_markdown_file,
    chunk_python_file,
    chunk_repository,
)


def test_chunk_python_extracts_functions_classes_and_decorators() -> None:
    """验证 Python AST 分块能完整切出带装饰器的函数与类，且行号准确。"""
    source = (
        "def helper(x: int) -> int:\n"
        "    return x + 1\n"
        "\n"
        "@decorator\n"
        "async def fetch_data() -> str:\n"
        "    return 'ok'\n"
        "\n"
        "class Engine:\n"
        "    def run(self) -> None:\n"
        "        pass\n"
    )
    chunks = chunk_python_file("src/demo.py", source)
    assert [c.symbol_name for c in chunks] == ["def helper", "def fetch_data", "class Engine"]

    # 验证装饰器 @decorator（第 4 行）包含在 fetch_data 的切片起始行中
    assert chunks[1].start_line == 4
    assert chunks[1].end_line == 6
    assert "@decorator" in chunks[1].content

    assert chunks[2].kind == "python_class"
    assert chunks[2].start_line == 8
    assert chunks[2].end_line == 10


def test_chunk_python_falls_back_on_syntax_error_and_module_only() -> None:
    """验证语法错误文件和纯常量模块文件不会崩溃，均能优雅降级切块。"""
    broken_py = "def broken(:\n    pass\n"
    broken_chunks = chunk_python_file("src/broken.py", broken_py)
    assert len(broken_chunks) == 1
    assert broken_chunks[0].kind == "python_fallback"
    assert broken_chunks[0].symbol_name == "<syntax_fallback>"

    constants_py = "VERSION = '1.0'\nDEBUG = True\n"
    mod_chunks = chunk_python_file("src/constants.py", constants_py)
    assert len(mod_chunks) == 1
    assert mod_chunks[0].kind == "python_module"
    assert mod_chunks[0].symbol_name == "<module>"


def test_chunk_markdown_splits_by_headings() -> None:
    """验证 Markdown 按标题切块，保留章节名与起止行号。"""
    md = (
        "# 项目简介\n"
        "这是简介内容。\n"
        "\n"
        "## 安装步骤\n"
        "运行 uv sync。\n"
        "\n"
        "## 运行方法\n"
        "运行 uvicorn。\n"
    )
    chunks = chunk_markdown_file("README.md", md)
    assert [c.symbol_name for c in chunks] == ["项目简介", "安装步骤", "运行方法"]
    assert chunks[1].start_line == 4
    assert "uv sync" in chunks[1].content


def test_chunk_repository_skips_ignored_and_binary_files(tmp_path: Path) -> None:
    """验证整仓分块会复用安全遍历，跳过 .git 和二进制文件。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# Doc\nhello\n", encoding="utf-8")
    (repo / "image.png").write_bytes(b"\x89PNG\x00\xff")
    (repo / ".git").mkdir()
    (repo / ".git" / "ignored.py").write_text("def secret(): pass\n", encoding="utf-8")

    chunks = chunk_repository(repo)
    files = {c.file_path for c in chunks}
    assert files == {"app.py", "README.md"}
