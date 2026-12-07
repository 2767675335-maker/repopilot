"""轻量级服务可观测性指标收集器（里程碑 M4）。

记录每个 API 请求的路由、状态码与耗时（毫秒），实时计算：
- 总请求数、平均延迟、P95 延迟；
- 按接口路径聚合的调用次数与平均耗时；
- 最近 20 条请求明细，供前端监控面板与面试演示使用。
"""

from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(slots=True)
class RequestTrace:
    """单次 HTTP 请求的耗时追踪记录。"""

    timestamp: str
    method: str
    path: str
    status_code: int
    elapsed_ms: float


class MetricsTracker:
    """进程内环形缓冲指标统计器（零外部依赖、线程/协程安全、内存有界）。"""

    def __init__(self, max_history: int = 500) -> None:
        self._traces: deque[RequestTrace] = deque(maxlen=max_history)

    def record(self, method: str, path: str, status_code: int, elapsed_ms: float) -> None:
        self._traces.append(
            RequestTrace(
                timestamp=datetime.now(UTC).strftime("%H:%M:%S"),
                method=method,
                path=path,
                status_code=status_code,
                elapsed_ms=round(elapsed_ms, 1),
            )
        )

    def snapshot(self) -> dict[str, Any]:
        """生成当前监控快照，含 P95 延迟与各接口汇总。"""
        items = list(self._traces)
        if not items:
            return {
                "total_requests": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "by_path": [],
                "recent": [],
            }

        latencies = sorted(t.elapsed_ms for t in items)
        avg_ms = round(sum(latencies) / len(latencies), 1)
        p95_idx = min(len(latencies) - 1, int(len(latencies) * 0.95))
        p95_ms = round(latencies[p95_idx], 1)

        grouped: dict[str, list[float]] = {}
        for t in items:
            grouped.setdefault(t.path, []).append(t.elapsed_ms)

        by_path = [
            {
                "path": path,
                "count": len(vals),
                "avg_ms": round(sum(vals) / len(vals), 1),
                "max_ms": round(max(vals), 1),
            }
            for path, vals in sorted(grouped.items())
        ]

        return {
            "total_requests": len(items),
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
            "by_path": by_path,
            "recent": [asdict(t) for t in reversed(items[-20:])],
        }
