"""M4 可观测性指标与 Streamlit SSE 解析工具的单元测试。"""

from pathlib import Path

from fastapi.testclient import TestClient

from repopilot.api.main import create_app
from repopilot.api.metrics import MetricsTracker
from repopilot.ui.app import iter_sse_events


class _FakeStreamResponse:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def iter_lines(self):
        yield from self._lines


def test_metrics_tracker_computes_avg_p95_and_breakdown() -> None:
    """验证 MetricsTracker 能正确计算平均耗时、P95 延迟与分路径统计。"""
    tracker = MetricsTracker()
    for ms in (10.0, 20.0, 30.0, 40.0, 200.0):
        tracker.record("POST", "/chat", 200, ms)
    tracker.record("GET", "/health", 200, 2.0)

    snap = tracker.snapshot()
    assert snap["total_requests"] == 6
    assert snap["p95_latency_ms"] == 200.0
    paths = {row["path"]: row for row in snap["by_path"]}
    assert paths["/chat"]["count"] == 5
    assert paths["/health"]["count"] == 1


def test_metrics_endpoint_tracks_requests_and_excludes_self(tmp_path: Path) -> None:
    """验证 GET /metrics 统计正常业务请求，且不会把自己算进总请求数。"""
    app = create_app(db_path=tmp_path / "metrics.db")
    # 不进入 lifespan 也能直接测 /health 与 /metrics 中间件
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200

    m1 = client.get("/metrics").json()
    assert m1["total_requests"] == 2
    assert m1["by_path"][0]["path"] == "/health"

    # 再次请求 /metrics，总计数不应增加
    m2 = client.get("/metrics").json()
    assert m2["total_requests"] == 2


def test_iter_sse_events_parses_frames() -> None:
    """验证前端 SSE 流式解析器能正确拆分 event 与 JSON payload。"""
    fake_resp = _FakeStreamResponse(
        [
            "event: meta",
            'data: {"thread_id": "t1"}',
            "",
            "event: token",
            'data: {"content": "你好"}',
            "",
            "event: done",
            'data: {"thread_id": "t1"}',
        ]
    )
    events = list(iter_sse_events(fake_resp))  # type: ignore[arg-type]
    assert events == [
        ("meta", {"thread_id": "t1"}),
        ("token", {"content": "你好"}),
        ("done", {"thread_id": "t1"}),
    ]
