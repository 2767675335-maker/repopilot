"""FastAPI 接口、SQLite 持久化与 SSE 流式输出的集成测试（M1 - Task 1.3）。"""

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from repopilot.api.main import create_app
from repopilot.api.schemas import extract_text


class FakeApiChatModel(BaseChatModel):
    """用于 FastAPI 集成测试的离线假模型，支持预设多轮回答与工具调用。"""

    responses: list[AIMessage]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-api-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeApiChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        index = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        msg = self.responses[index].model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """将 SSE 原始文本流解析为 `[(event_name, json_data), ...]` 列表。"""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                data_line = line.removeprefix("data: ").strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def test_extract_text_handles_str_and_gemini_blocks() -> None:
    """验证 extract_text 同时兼容纯字符串和 Gemini 内容块列表。"""
    assert extract_text("hello") == "hello"
    assert extract_text(None) == ""
    gemini_blocks = [
        {"type": "text", "text": "第一段", "index": 0},
        {"type": "reasoning", "text": "应被跳过"},
        {"type": "text", "text": "第二段", "index": 1},
    ]
    assert extract_text(gemini_blocks) == "第一段第二段"


def test_post_chat_runs_tools_and_returns_structured_response(tmp_path: Path) -> None:
    """验证 POST /chat 能执行仓库工具并返回 thread_id、answer 和 tool_calls。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("print('hi')\n", encoding="utf-8")

    fake_llm = FakeApiChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_files", "args": {"subdir": "."}, "id": "call_1"}],
            ),
            AIMessage(content="仓库里包含 `main.py`。"),
        ]
    )
    app = create_app(llm=fake_llm, db_path=tmp_path / "data" / "checkpoints.db")

    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            json={"message": "有哪些文件？", "repo_path": str(repo)},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["thread_id"]
        assert body["answer"] == "仓库里包含 `main.py`。"
        assert body["tool_calls"] == [{"name": "list_files", "args": {"subdir": "."}}]


def test_sqlite_persistence_survives_server_restart(tmp_path: Path) -> None:
    """验证 SQLite Checkpointer 在应用重建（模拟重启）后仍能完整恢复会话历史。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    db_file = tmp_path / "data" / "persist.db"

    # 第一次启动服务：发两轮对话
    app1 = create_app(
        llm=FakeApiChatModel(
            responses=[
                AIMessage(content="收到第一问"),
                AIMessage(content="收到第二问"),
            ]
        ),
        db_path=db_file,
    )
    with TestClient(app1) as client1:
        r1 = client1.post(
            "/chat",
            json={"message": "第一问", "thread_id": "t-persist", "repo_path": str(repo)},
        )
        assert r1.status_code == 200
        r2 = client1.post(
            "/chat",
            json={"message": "第二问", "thread_id": "t-persist", "repo_path": str(repo)},
        )
        assert r2.status_code == 200

    # 第二次重建应用实例（模拟进程重启），从同一 SQLite 文件读取历史
    app2 = create_app(llm=FakeApiChatModel(responses=[]), db_path=db_file)
    with TestClient(app2) as client2:
        hist = client2.get("/threads/t-persist/history")
        assert hist.status_code == 200
        data = hist.json()
        assert data["thread_id"] == "t-persist"
        roles_and_contents = [(m["role"], m["content"]) for m in data["messages"]]
        assert roles_and_contents == [
            ("user", "第一问"),
            ("assistant", "收到第一问"),
            ("user", "第二问"),
            ("assistant", "收到第二问"),
        ]


def test_invalid_repo_path_returns_400(tmp_path: Path) -> None:
    """验证传入不存在的 repo_path 时返回 HTTP 400 而非 500。"""
    app = create_app(
        llm=FakeApiChatModel(responses=[]),
        db_path=tmp_path / "test.db",
    )
    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            json={"message": "hello", "repo_path": str(tmp_path / "does_not_exist")},
        )
        assert resp.status_code == 400


def test_post_chat_stream_emits_sse_events(tmp_path: Path) -> None:
    """验证 POST /chat/stream 正确输出 meta -> tool_call -> tool_result -> token -> done。"""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "demo.py").write_text("VALUE = 42\n", encoding="utf-8")

    fake_llm = FakeApiChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_code", "args": {"pattern": "VALUE"}, "id": "call_s1"}
                ],
            ),
            AIMessage(content="在 `demo.py:1` 找到 `VALUE = 42`。"),
        ]
    )
    app = create_app(llm=fake_llm, db_path=tmp_path / "stream.db")

    with TestClient(app) as client:
        resp = client.post(
            "/chat/stream",
            json={"message": "搜一下 VALUE", "thread_id": "t-sse", "repo_path": str(repo)},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse_events(resp.text)
        event_names = [name for name, _ in events]

        assert event_names[0] == "meta"
        assert "tool_call" in event_names
        assert "tool_result" in event_names
        assert "token" in event_names
        assert event_names[-1] == "done"

        # 校验推送的工具结果里确实包含源码命中内容，且拼合的 token 文本正确
        tool_result_data = next(data for name, data in events if name == "tool_result")
        assert "demo.py:1" in tool_result_data["preview"]

        streamed_text = "".join(data["content"] for name, data in events if name == "token")
        assert "VALUE = 42" in streamed_text
