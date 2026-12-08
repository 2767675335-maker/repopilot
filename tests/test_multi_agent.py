"""M3 多智能体协同（Planner / Researcher / Coder / Reviewer）与 HITL 人工审批测试。"""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from repopilot.api.main import create_app
from repopilot.graph.multi_agent import build_multi_agent_graph
from repopilot.rag.store import RagIndexManager


class _OfflineEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.2] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.2]


class ScriptedChatModel(BaseChatModel):
    """按脚本顺序依次返回预设回复的离线测试模型。"""

    responses: list[str]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-multi-agent-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        msg = AIMessage(content=self.responses[idx])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _setup_repo(tmp_path: Path) -> tuple[Path, RagIndexManager]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "math_utils.py").write_text(
        "def divide(a: float, b: float) -> float:\n    return a / b\n",
        encoding="utf-8",
    )
    rag_mgr = RagIndexManager(index_root=tmp_path / "rag", embedder=_OfflineEmbedder())
    return repo, rag_mgr


async def test_multi_agent_qa_route_skips_coder_and_approval(tmp_path: Path) -> None:
    """验证只读问答任务走 planner -> researcher -> responder，不触发人工审批。"""
    repo, rag_mgr = _setup_repo(tmp_path)
    llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {
                    "intent": "qa",
                    "steps": ["检索 math_utils.py", "总结函数功能"],
                    "target_files": ["math_utils.py"],
                }
            ),
            "`divide` 定义在 `math_utils.py:1`，目前缺少除数为 0 的校验。",
        ]
    )

    graph = build_multi_agent_graph(llm=llm, checkpointer=MemorySaver(), rag_manager=rag_mgr)
    res = await graph.ainvoke(
        {"user_task": "divide 函数有什么隐患？", "repo_root": str(repo)},
        config={"configurable": {"thread_id": "qa-1"}},
    )

    assert "__interrupt__" not in res
    assert res["intent"] == "qa"
    assert "math_utils.py:1" in res["final_answer"]


async def test_multi_agent_edit_auto_revises_syntax_error_and_waits_hitl(tmp_path: Path) -> None:
    """验证 Coder 语法报错 -> Reviewer AST 拦截打回修订 -> interrupt() 挂起 -> 批准落盘全流程。"""
    repo, rag_mgr = _setup_repo(tmp_path)
    fixed_code = (
        "def divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        raise ValueError('除数不能为 0')\n"
        "    return a / b\n"
    )
    llm = ScriptedChatModel(
        responses=[
            # 1. Planner 判定为 edit
            json.dumps(
                {
                    "intent": "edit",
                    "steps": ["读取 math_utils.py", "补充除零校验"],
                    "target_files": ["math_utils.py"],
                }
            ),
            # 2. Coder 第 1 版故意写出语法错误，测试 Reviewer AST 拦截并打回
            json.dumps(
                {
                    "file_path": "math_utils.py",
                    "summary": "加入除零校验（含语法错误版）",
                    "new_content": "def divide(a, b:\n    return a / b\n",
                }
            ),
            # 3. Coder 第 2 版收到 Reviewer 反馈后产出正确代码
            json.dumps(
                {
                    "file_path": "math_utils.py",
                    "summary": "增加 b == 0 参数校验",
                    "new_content": fixed_code,
                }
            ),
            # 4. Reviewer 逻辑审查通过
            json.dumps({"approved": True, "feedback": "补丁清晰且已通过语法检查。"}),
        ]
    )

    graph = build_multi_agent_graph(llm=llm, checkpointer=MemorySaver(), rag_manager=rag_mgr)
    config = {"configurable": {"thread_id": "edit-approve-1"}}

    # 阶段 1：运行至 interrupt() 挂起
    paused = await graph.ainvoke(
        {"user_task": "给 divide 加上除数为 0 的校验", "repo_root": str(repo)},
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["revision_count"] == 2  # 证明 Reviewer 成功打回并触发了第 2 次修订
    interrupt_payload = paused["__interrupt__"][0].value
    assert interrupt_payload["file_path"] == "math_utils.py"
    assert "+    if b == 0:" in interrupt_payload["unified_diff"]

    # 关键安全断言：未点批准前，磁盘原文件绝对不能被改动！
    assert "if b == 0" not in (repo / "math_utils.py").read_text(encoding="utf-8")

    # 阶段 2：人工批准，从断点恢复并落盘写入
    resumed = await graph.ainvoke(
        Command(resume={"approved": True, "comment": "LGTM"}),
        config=config,
    )
    assert "已获人工批准" in resumed["final_answer"]
    assert "if b == 0:" in (repo / "math_utils.py").read_text(encoding="utf-8")


async def test_multi_agent_edit_rejected_leaves_disk_untouched(tmp_path: Path) -> None:
    """验证人工审批拒绝时，工作流安全终止且原文件保持 100% 不变。"""
    repo, rag_mgr = _setup_repo(tmp_path)
    original = (repo / "math_utils.py").read_text(encoding="utf-8")

    llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {"intent": "edit", "steps": ["修改文件"], "target_files": ["math_utils.py"]}
            ),
            json.dumps(
                {
                    "file_path": "math_utils.py",
                    "summary": "改为返回 0",
                    "new_content": "def divide(a: float, b: float) -> float:\n    return 0.0\n",
                }
            ),
            json.dumps({"approved": True, "feedback": "通过"}),
        ]
    )

    graph = build_multi_agent_graph(llm=llm, checkpointer=MemorySaver(), rag_manager=rag_mgr)
    config = {"configurable": {"thread_id": "edit-reject-1"}}

    paused = await graph.ainvoke(
        {"user_task": "把 divide 改成返回 0", "repo_root": str(repo)},
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = await graph.ainvoke(
        Command(resume={"approved": False, "comment": "逻辑不对，不能返回 0"}),
        config=config,
    )
    assert "已取消" in resumed["final_answer"]
    assert (repo / "math_utils.py").read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    ("draft_code", "review_reply", "expected_feedback"),
    [
        ("return 0\n", None, "Python 语法错误"),
        ("value = 0\n", "无法审查", "审查结果格式无效"),
        ("value = 0\n", '{"approved": false, "feedback": "不符合需求"}', "不符合需求"),
    ],
)
async def test_workflow_aborts_after_repeated_review_failure(
    tmp_path: Path, draft_code: str, review_reply: str | None, expected_feedback: str
) -> None:
    repo, rag_mgr = _setup_repo(tmp_path)
    target = repo / "math_utils.py"
    original = target.read_bytes()
    draft = json.dumps(
        {"file_path": target.name, "summary": "更新计算逻辑", "new_content": draft_code}
    )
    attempt = [draft] if review_reply is None else [draft, review_reply]
    llm = ScriptedChatModel(responses=[json.dumps({"intent": "edit"}), *attempt, *attempt])
    graph = build_multi_agent_graph(llm=llm, checkpointer=MemorySaver(), rag_manager=rag_mgr)

    result = await graph.ainvoke(
        {"user_task": "更新计算逻辑", "repo_root": str(repo)},
        config={"configurable": {"thread_id": "edit-review-failure"}},
    )

    assert "__interrupt__" not in result
    assert result["revision_count"] == 2
    assert "自动审查未通过" in result["final_answer"]
    assert expected_feedback in result["final_answer"]
    assert target.read_bytes() == original


@pytest.mark.parametrize("external_edit", [False, True])
def test_workflow_api_hitl_persists_across_server_restart(
    tmp_path: Path, external_edit: bool
) -> None:
    """验证跨重启恢复审批，以及审批等待期间的外部改动保护。"""
    repo, rag_mgr = _setup_repo(tmp_path)
    db_file = tmp_path / "hitl.db"
    patched_code = (
        "def divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        raise ValueError('zero division')\n"
        "    return a / b\n"
    )

    # 进程 1：发起改代码请求，进入 waiting_approval 挂起态
    llm1 = ScriptedChatModel(
        responses=[
            json.dumps(
                {"intent": "edit", "steps": ["加除零检查"], "target_files": ["math_utils.py"]}
            ),
            json.dumps(
                {
                    "file_path": "math_utils.py",
                    "summary": "添加除零检查",
                    "new_content": patched_code,
                }
            ),
            json.dumps({"approved": True, "feedback": "OK"}),
        ]
    )
    app1 = create_app(llm=llm1, db_path=db_file, rag_manager=rag_mgr)
    with TestClient(app1) as client1:
        r1 = client1.post(
            "/workflow/run",
            json={
                "task": "给 divide 加除零检查",
                "thread_id": "wf-restart-1",
                "repo_path": str(repo),
            },
        )
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["status"] == "waiting_approval"
        assert body1["pending_approval"]["file_path"] == "math_utils.py"
        assert "+    if b == 0:" in body1["pending_approval"]["unified_diff"]

    target = repo / "math_utils.py"
    external_code = b"# Manual edit\r\n" + target.read_bytes()
    if external_edit:
        target.write_bytes(external_code)

    # 进程 2（模拟服务重启）：恢复审批并检查补丁基线
    app2 = create_app(llm=ScriptedChatModel(responses=[]), db_path=db_file, rag_manager=rag_mgr)
    with TestClient(app2) as client2:
        r2 = client2.post(
            "/workflow/resume",
            json={"thread_id": "wf-restart-1", "approved": True, "comment": "确认无误"},
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["status"] == "completed"
        if external_edit:
            assert "目标文件已变化" in body2["final_answer"]
            assert "审批新的 Diff" in body2["final_answer"]
            assert target.read_bytes() == external_code
        else:
            assert "已获人工批准" in body2["final_answer"]
            assert target.read_bytes() == patched_code.encode("utf-8")
            refreshed = client2.post(
                "/retrieve",
                json={"query": "zero division", "repo_path": str(repo), "mode": "bm25"},
            )
            assert refreshed.status_code == 200
            assert "zero division" in refreshed.json()["results"][0]["chunk"]["content"]
