"""RepoPilot 自动化离线评测脚本（里程碑 M5）。

在 30 条涵盖「精确符号 / 纯中文语义 / 中英混合架构」的标准评测集上，
对比 `bm25`、`vector`、`hybrid (RRF)` 三种检索模式的：
- Hit@1（Top-1 精确命中率）
- Recall@3 / Recall@5（Top-K 召回率）
- MRR@5（Mean Reciprocal Rank，平均倒数排名）
- P50 / P95 检索耗时（ms）

运行方式：
    python -m uv run python eval/run_eval.py
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from repopilot.rag.retriever import (
    Embedder,
    GeminiEmbedder,
    HybridRetriever,
    SearchMode,
    SearchResult,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
JSON_REPORT_PATH = Path(__file__).resolve().parent / "report.json"
MD_REPORT_PATH = Path(__file__).resolve().parent / "REPORT.md"


@dataclass(slots=True)
class EvalCase:
    """单条评测用例。"""

    id: str
    category: str
    query: str
    expected_file: str
    expected_symbol: str


def load_dataset(path: Path = DATASET_PATH) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


def find_match_rank(results: list[SearchResult], case: EvalCase) -> int | None:
    """检查目标文件与目标符号在 Top-K 中的首次命中排名（1-based），未命中返回 None。"""
    for rank, item in enumerate(results, start=1):
        chunk = item.chunk
        file_ok = chunk.file_path == case.expected_file
        symbol_ok = (
            case.expected_symbol.lower() in chunk.symbol_name.lower()
            or case.expected_symbol in chunk.content
        )
        if file_ok and symbol_ok:
            return rank
    return None


def compute_metrics(ranks: list[int | None], latencies_ms: list[float]) -> dict[str, float]:
    """根据每题命中排名与耗时列表，聚合计算核心评测指标。"""
    total = len(ranks)
    if total == 0:
        return {
            "count": 0,
            "hit_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "mrr_at_5": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
        }

    hit1 = sum(1 for r in ranks if r == 1) / total
    rec3 = sum(1 for r in ranks if r is not None and r <= 3) / total
    rec5 = sum(1 for r in ranks if r is not None and r <= 5) / total
    mrr5 = sum((1.0 / r) if (r is not None and r <= 5) else 0.0 for r in ranks) / total

    sorted_lat = sorted(latencies_ms)
    p50 = sorted_lat[min(total - 1, int(total * 0.50))]
    p95 = sorted_lat[min(total - 1, int(total * 0.95))]

    return {
        "count": total,
        "hit_at_1": round(hit1 * 100, 1),
        "recall_at_3": round(rec3 * 100, 1),
        "recall_at_5": round(rec5 * 100, 1),
        "mrr_at_5": round(mrr5, 4),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
    }


def evaluate_mode(
    retriever: HybridRetriever,
    cases: list[EvalCase],
    mode: SearchMode,
    top_k: int = 5,
) -> dict[str, Any]:
    """在指定检索模式下跑完全部用例，返回总体与分类别指标。"""
    overall_ranks: list[int | None] = []
    overall_latencies: list[float] = []
    by_cat_ranks: dict[str, list[int | None]] = {}
    by_cat_lats: dict[str, list[float]] = {}
    misses: list[dict[str, str]] = []

    for case in cases:
        t0 = time.perf_counter()
        results = retriever.search(case.query, top_k=top_k, mode=mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        rank = find_match_rank(results, case)
        overall_ranks.append(rank)
        overall_latencies.append(elapsed_ms)
        by_cat_ranks.setdefault(case.category, []).append(rank)
        by_cat_lats.setdefault(case.category, []).append(elapsed_ms)

        if rank is None:
            top1 = results[0].chunk.chunk_id if results else "(none)"
            misses.append(
                {
                    "id": case.id,
                    "query": case.query,
                    "expected": f"{case.expected_file}::{case.expected_symbol}",
                    "got_top1": top1,
                }
            )

    by_category = {
        cat: compute_metrics(by_cat_ranks[cat], by_cat_lats[cat])
        for cat in ("exact_symbol", "semantic_nl", "hybrid_mixed")
        if cat in by_cat_ranks
    }
    return {
        "overall": compute_metrics(overall_ranks, overall_latencies),
        "by_category": by_category,
        "misses": misses,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """将评测 JSON 渲染为可直接嵌入 README 与简历参考的 Markdown 报告。"""
    lines = [
        "# RepoPilot 离线混合检索评测报告（M5）",
        "",
        f"- 评测语料：`repopilot` 仓库（共 **{summary['chunk_count']}** 个 AST/Markdown 切片）",
        f"- 评测题数：**{summary['dataset_size']}** 条（精确符号/纯中文语义/中英混合各 10 题）",
        f"- Embedding 模型：`{summary['embedding_model']}`",
        "",
        "## 总体指标对比",
        "",
        "| 检索模式 | Hit@1 | Recall@3 | Recall@5 | MRR@5 | P50 延迟 (ms) | P95 延迟 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    mode_labels = {"bm25": "纯 BM25", "vector": "纯向量", "hybrid": "**混合 RRF**"}
    for mode in ("bm25", "vector", "hybrid"):
        m = summary["modes"][mode]["overall"]
        lines.append(
            f"| {mode_labels[mode]} | {m['hit_at_1']}% | {m['recall_at_3']}% | "
            f"{m['recall_at_5']}% | {m['mrr_at_5']:.4f} | {m['p50_ms']} | {m['p95_ms']} |"
        )

    lines.extend(
        [
            "",
            "## 分类别 Recall@5 / MRR@5 对比",
            "",
            "| 题型类别 | 纯 BM25 (R@5 / MRR) | 纯向量 (R@5 / MRR) | 混合 RRF (R@5 / MRR) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    cat_labels = {
        "exact_symbol": "精确代码符号 (10题)",
        "semantic_nl": "纯中文语义问答 (10题)",
        "hybrid_mixed": "中英混合架构题 (10题)",
    }
    for cat, label in cat_labels.items():
        b = summary["modes"]["bm25"]["by_category"][cat]
        v = summary["modes"]["vector"]["by_category"][cat]
        h = summary["modes"]["hybrid"]["by_category"][cat]
        lines.append(
            f"| {label} | {b['recall_at_5']}% / {b['mrr_at_5']:.3f} | "
            f"{v['recall_at_5']}% / {v['mrr_at_5']:.3f} | "
            f"**{h['recall_at_5']}% / {h['mrr_at_5']:.3f}** |"
        )

    lines.append("")
    return "\n".join(lines)


class _CachedQueryEmbedder:
    """缓存相同 query 的向量，避免 vector 与 hybrid 对比时重复请求 Embedding API。"""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._query_cache: dict[str, list[float]] = {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if text not in self._query_cache:
            self._query_cache[text] = self._inner.embed_query(text)
        return self._query_cache[text]


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    from repopilot.config import get_settings

    cases = load_dataset()
    # 仅对 src/ 生产源码建索引，严格杜绝 eval/golden_dataset.json 与 tests/ 造成数据泄漏
    embedder = _CachedQueryEmbedder(GeminiEmbedder())
    retriever = HybridRetriever.from_repository(REPO_ROOT, embedder=embedder, subdir="src")

    # 一次性批量计算 30 条评测题的 query 向量，大幅减少 API 往返并公平测量纯检索耗时
    query_vecs = embedder.embed_documents([case.query for case in cases])
    for case, vec in zip(cases, query_vecs, strict=True):
        embedder._query_cache[case.query] = vec

    modes_result: dict[str, Any] = {}
    for mode in ("bm25", "vector", "hybrid"):
        modes_result[mode] = evaluate_mode(retriever, cases, mode=mode, top_k=5)

    summary = {
        "dataset_size": len(cases),
        "chunk_count": len(retriever.chunks),
        "embedding_model": get_settings().GEMINI_EMBEDDING_MODEL,
        "modes": modes_result,
    }

    JSON_REPORT_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_text = render_markdown_report(summary)
    MD_REPORT_PATH.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
