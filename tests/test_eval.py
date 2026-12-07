"""M5 评测集完整性与指标计算逻辑的离线单元测试。"""

from pathlib import Path

from eval.run_eval import compute_metrics, find_match_rank, load_dataset
from repopilot.rag.chunker import Chunk
from repopilot.rag.retriever import SearchResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_golden_dataset_has_30_valid_cases_and_existing_files() -> None:
    """验证 30 条评测题分类均衡且所有 expected_file 在仓库中真实存在。"""
    cases = load_dataset()
    assert len(cases) == 30

    categories = [c.category for c in cases]
    assert categories.count("exact_symbol") == 10
    assert categories.count("semantic_nl") == 10
    assert categories.count("hybrid_mixed") == 10

    for case in cases:
        assert (REPO_ROOT / case.expected_file).is_file(), f"目标文件不存在: {case.expected_file}"


def test_compute_metrics_and_match_rank() -> None:
    """验证 Hit@1、Recall@3/5、MRR@5 与 P95 计算准确。"""
    cases = load_dataset()
    first_case = cases[0]
    hit = SearchResult(
        chunk=Chunk(
            chunk_id="x:1-10",
            file_path=first_case.expected_file,
            symbol_name=f"def {first_case.expected_symbol}",
            kind="python_func",
            start_line=1,
            end_line=10,
            content="pass",
        ),
        score=0.9,
    )
    assert find_match_rank([hit], first_case) == 1

    metrics = compute_metrics([1, 2, None, 4], [10.0, 20.0, 30.0, 100.0])
    assert metrics["hit_at_1"] == 25.0
    assert metrics["recall_at_3"] == 50.0
    assert metrics["recall_at_5"] == 75.0
    # (1/1 + 1/2 + 0 + 1/4) / 4 = 1.75 / 4 = 0.4375
    assert metrics["mrr_at_5"] == 0.4375
    assert metrics["p95_ms"] == 100.0
