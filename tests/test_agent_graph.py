"""LangGraph ReAct 状态图的离线单元测试（M1 - Task 1.2）。

通过自定义 `FakeToolChatModel` 模拟 LLM 的工具调用与最终回答，
实现零网络、零 Token 消耗、毫秒级验证整个 Agent 状态机与安全边界。
"""

from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver

from repopilot.graph.agent import build_agent_graph
from repopilot.tools.langchain_tools import REPO_TOOLS


class FakeToolChatModel(BaseChatModel):
    """按预设列表顺序返回 AIMessage 的测试用假模型，支持 `bind_tools`。"""

    responses: list[AIMessage]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":
        # 测试用假模型不真正向远端发送 tool schema，直接返回自身即可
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
        # 每次调用返回独立副本并清空 id，避免 add_messages 按相同 id 原地覆盖旧消息
        msg = self.responses[index].model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_injected_state_hides_repo_root_from_llm_schema() -> None:
    """验证所有暴露给 LLM 的工具 Schema 中都不包含 `repo_root` 参数（防越权注入）。"""
    for tool_obj in REPO_TOOLS:
        schema = tool_obj.tool_call_schema.model_json_schema()
        properties = schema.get("properties", {})
        assert "repo_root" not in properties, f"{tool_obj.name} 不应向 LLM 暴露 repo_root"


async def test_agent_executes_tool_loop_and_returns_answer(tmp_path: Path) -> None:
    """验证完整 ReAct 闭环：agent 发起工具调用 -> ToolNode 执行真实工具 -> agent 汇总回答。"""
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    (repo / "hello.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    # 第 1 轮：假模型决定调用 list_files 工具；第 2 轮：看到工具结果后给出最终回答
    fake_llm = FakeToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_files", "args": {"subdir": "."}, "id": "call_1"}],
            ),
            AIMessage(content="仓库中存在文件 `hello.py`。"),
        ]
    )

    graph = build_agent_graph(llm=fake_llm)
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="列出仓库里的文件")],
            "repo_root": str(repo),
        }
    )

    # 断言 ToolNode 执行了真实 list_repo_files 并返回 hello.py
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "hello.py" in str(tool_messages[0].content)

    # 断言最终回复来自第 2 轮推理
    assert result["messages"][-1].content == "仓库中存在文件 `hello.py`。"


async def test_agent_handles_tool_error_gracefully(tmp_path: Path) -> None:
    """验证当模型尝试路径穿越时，工具返回错误文本而不是崩溃，模型可优雅收尾。"""
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    (tmp_path / "outside.txt").write_text("SECRET", encoding="utf-8")

    fake_llm = FakeToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"relative_path": "../outside.txt"},
                        "id": "call_escape",
                    }
                ],
            ),
            AIMessage(content="无法读取仓库外部文件，已按安全策略拒绝。"),
        ]
    )

    graph = build_agent_graph(llm=fake_llm)
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="读取 ../outside.txt")],
            "repo_root": str(repo),
        }
    )

    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "工具调用失败" in str(tool_msg.content)
    assert "路径越界" in str(tool_msg.content)
    assert "SECRET" not in str(tool_msg.content)


async def test_agent_stops_gracefully_on_remaining_steps_limit(tmp_path: Path) -> None:
    """验证当模型陷入死循环不断调工具时，`RemainingSteps` 熔断生效且不抛异常。"""
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")

    # 假模型每次都死循环调用 list_files，永远不停止
    looping_llm = FakeToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_files", "args": {}, "id": "call_loop"}],
            )
        ]
    )

    graph = build_agent_graph(llm=looping_llm)
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="测试死循环保护")],
            "repo_root": str(repo),
        },
        config={"recursion_limit": 4},
    )

    final_msg = result["messages"][-1]
    assert isinstance(final_msg, AIMessage)
    assert not final_msg.tool_calls
    assert "最大步数上限" in str(final_msg.content)


async def test_agent_persists_multi_turn_memory_with_checkpointer(tmp_path: Path) -> None:
    """验证挂载 Checkpointer 后，同一 thread_id 的多轮对话会自动保留历史上下文。"""
    repo = tmp_path / "demo_repo"
    repo.mkdir()

    fake_llm = FakeToolChatModel(
        responses=[
            AIMessage(content="第一轮回答完毕。"),
            AIMessage(content="第二轮回答完毕。"),
        ]
    )

    checkpointer = MemorySaver()
    graph = build_agent_graph(llm=fake_llm, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "thread-test-1"}}

    await graph.ainvoke(
        {"messages": [HumanMessage(content="你好")], "repo_root": str(repo)},
        config=config,
    )
    second = await graph.ainvoke(
        {"messages": [HumanMessage(content="继续")], "repo_root": str(repo)},
        config=config,
    )

    # 同一 thread_id 下应累计 4 条消息（2 问 2 答）
    assert len(second["messages"]) == 4
    assert second["messages"][0].content == "你好"
    assert second["messages"][-1].content == "第二轮回答完毕。"
