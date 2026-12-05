"""Safe repository inspection tools (Milestone 1 - Task 1.1).

Your implementation goals:
1. Enforce strict path-traversal protection: every path must resolve inside `repo_root`.
2. Skip noise directories (`.git`, `.venv`, `__pycache__`, `node_modules`, `.pytest_cache`).
3. Bound output size (max files / max lines / max matches) to avoid blowing up the LLM context.
"""

from pathlib import Path

IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"}
)


def resolve_safe_path(repo_root: Path, relative_path: str) -> Path:
    """Resolve `relative_path` inside `repo_root`, raising ValueError on path traversal."""
    # TODO (M1 - Task 1.1):
    # 1. Resolve `repo_root` and `(repo_root / relative_path)` via `.resolve()`.
    # 2. Verify `target.is_relative_to(root)`; raise ValueError if it escapes `repo_root`.
    raise NotImplementedError("Milestone 1 - Task 1.1: implement resolve_safe_path")


def list_repo_files(repo_root: Path, subdir: str = ".", max_files: int = 200) -> list[str]:
    """Return sorted relative file paths under `subdir`, skipping `IGNORED_DIRS`."""
    # TODO (M1 - Task 1.1):
    # 1. Use `resolve_safe_path(repo_root, subdir)` to validate directory.
    # 2. Walk files, skip any path containing a directory in `IGNORED_DIRS`.
    # 3. Return POSIX-style relative paths sorted alphabetically, capped at `max_files`.
    raise NotImplementedError("Milestone 1 - Task 1.1: implement list_repo_files")


def read_file_lines(
    repo_root: Path,
    relative_path: str,
    start_line: int = 1,
    end_line: int = 200,
) -> str:
    """Read an inclusive 1-based line range from a UTF-8 text file with line numbers."""
    # TODO (M1 - Task 1.1):
    # 1. Validate `start_line >= 1` and `end_line >= start_line`.
    # 2. Resolve path safely and confirm it is a regular file.
    # 3. Return formatted lines like `12: def foo():` and note truncation if file has more lines.
    raise NotImplementedError("Milestone 1 - Task 1.1: implement read_file_lines")


def search_code(
    repo_root: Path,
    pattern: str,
    subdir: str = ".",
    max_matches: int = 50,
) -> list[str]:
    """Search UTF-8 files for a regex `pattern` and return `path:line: content` entries."""
    # TODO (M1 - Task 1.1):
    # 1. Compile regex `pattern` (raise ValueError on invalid regex).
    # 2. Iterate files via `list_repo_files` (or safe walk), skip unreadable/binary files.
    # 3. Collect up to `max_matches` lines formatted as `<rel_path>:<line_no>: <line_text>`.
    raise NotImplementedError("Milestone 1 - Task 1.1: implement search_code")
