"""RepoPilot M3 多智能体协同与人工审批工作流（里程碑 M3 - Task 3.2）。

状态图拓扑：
    START -> planner -> researcher
      |--(intent == "qa")---> responder -> END
      |--(intent == "edit")--> coder -> reviewer
                                 |--(未通过且修订次数 < 1)--> coder（自动打回修订）
                                 |--(通过或达到上限)-------> human_approval [interrupt()]
                                                               |--(批准)--> apply_patch -> END
                                                               |--(拒绝)--> abort_patch -> END

核心面试亮点：
1. 角色分工（Role Specialization）：Planner 意图路由与拆解、Researcher 混合 RAG 取证、
   Coder 生成补丁与标准 Unified Diff、Reviewer 双层审查（AST 语法硬校验 + LLM 逻辑审查）。
2. 自动自修订闭环：Reviewer 发现语法或逻辑漏洞时自动打回 Coder 修订（限制最大重试防死循环）。
3. Human-in-the-Loop（LangGraph `interrupt()` + `Command(resume=...)`）：
   任何写文件操作都在落盘前挂起并持久化到 SQLite；即便服务端重启，用户在前端点击
   【批准 / 拒绝】后仍可从断点精确恢复，拒绝时磁盘文件 0 改动。
"""

import ast
import difflib
import json
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from repopilot.api.schemas import extract_text
from repopilot.llm import get_llm
from repopilot.rag.store import RagIndexManager, get_default_rag_manager
from repopilot.tools.repo_tools import list_repo_files, read_file_lines, resolve_safe_path

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class PlanOutput(BaseModel):
    """Planner 节点输出的结构化执行计划。"""

    intent: Literal["qa", "edit"] = "qa"
    steps: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)


class PatchDraft(BaseModel):
    """Coder 节点输出的结构化修改草案。"""

    file_path: str
    summary: str
    new_content: str


class ReviewDecision(BaseModel):
    """Reviewer 节点输出的审查结论。"""

    approved: bool
    feedback: str


class MultiAgentState(TypedDict, total=False):
    """多智能体工作流共享状态（全字段可 JSON/msgpack 序列化，兼容 SQLite Checkpointer）。"""

    repo_root: str
    user_task: str
    intent: Literal["qa", "edit"]
    plan: list[str]
    target_files: list[str]
    research_context: str
    proposed_patch: dict[str, Any] | None
    review_approved: bool
    review_feedback: str
    revision_count: int
    approval_status: Literal["pending", "approved", "rejected"]
    approval_comment: str
    final_answer: str


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    """从 LLM 回复中稳健提取 JSON 对象（兼容 ```json 代码块与纯 JSON）。"""
    match = _JSON_BLOCK_RE.search(raw_text)
    candidate = match.group(1) if match else raw_text.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = candidate[start : end + 1]
    return json.loads(candidate)


def _compute_unified_diff(file_path: str, old_text: str, new_text: str) -> str:
    """生成标准 Git 风格的 Unified Diff，供审查节点与人工审批界面展示。"""
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{file_path}",
        tofile=f"b/{file_path}",
    )
    return "".join(diff_lines)


def build_multi_agent_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    rag_manager: RagIndexManager | None = None,
) -> CompiledStateGraph:
    """构建并编译多智能体协同 + 人工审批（HITL）状态图。"""
    model = llm or get_llm()

    async def planner_node(state: MultiAgentState) -> dict[str, Any]:
        """角色 1 — Planner：识别意图（问答 vs 改代码）并拆解执行步骤与目标文件。"""
        repo_root = Path(state["repo_root"])
        files_preview = "\n".join(list_repo_files(repo_root, max_files=80))
        prompt = (
            "你是研发团队的 Planner（任务规划专家）。\n"
            "根据用户需求和仓库文件列表，判断任务类型并输出严格 JSON（不要输出多余解释）：\n"
            '{"intent": "qa" 或 "edit", "steps": ["步骤1", "步骤2"], '
            '"target_files": ["相对路径1"]}\n'
            "- 只咨询/分析代码原理时 intent 填 qa；明确要求修改/新增代码文件时填 edit。\n"
            f"\n仓库文件列表：\n{files_preview}"
        )
        resp = await model.ainvoke(
            [SystemMessage(content=prompt), HumanMessage(content=state["user_task"])]
        )
        raw = extract_text(resp.content)
        try:
            plan_obj = PlanOutput.model_validate(_parse_json_payload(raw))
        except Exception:
            # 兜底策略：解析失败时默认按只读问答处理，绝不误触发写文件
            plan_obj = PlanOutput(intent="qa", steps=["检索仓库并回答用户问题"], target_files=[])

        return {
            "intent": plan_obj.intent,
            "plan": plan_obj.steps,
            "target_files": plan_obj.target_files,
            "revision_count": 0,
        }

    async def researcher_node(state: MultiAgentState) -> dict[str, Any]:
        """角色 2 — Researcher：调用 M2 混合 RAG 召回 + 安全精读目标文件，整理上下文。"""
        repo_root = Path(state["repo_root"])
        manager = rag_manager or get_default_rag_manager()

        sections: list[str] = []
        # 1. 混合 RAG 召回相关切片
        retriever = manager.get_retriever(repo_root)
        hits = retriever.search(state["user_task"], top_k=5, mode="hybrid")
        if hits:
            rag_lines = [
                f"- {h.chunk.file_path}:{h.chunk.start_line}-{h.chunk.end_line} "
                f"({h.chunk.symbol_name})\n{h.chunk.content[:600]}"
                for h in hits
            ]
            sections.append("### 混合 RAG 召回结果\n" + "\n\n".join(rag_lines))

        # 2. 对 Planner 指定的重点文件做带行号精读
        for rel_path in state.get("target_files", [])[:3]:
            try:
                snippet = read_file_lines(repo_root, rel_path, start_line=1, end_line=200)
                sections.append(f"### 目标文件 `{rel_path}`\n{snippet}")
            except (ValueError, FileNotFoundError):
                continue

        context = "\n\n".join(sections) if sections else "(未检索到相关源码上下文)"
        return {"research_context": context}

    async def responder_node(state: MultiAgentState) -> dict[str, Any]:
        """只读问答汇总节点（intent == 'qa' 时直接输出带引用的回答，跳过写文件链路）。"""
        prompt = (
            "你是资深研发助手。请严格基于下面检索到的真实源码回答用户问题，"
            "标注 `文件路径:行号`，用简洁中文回答。"
        )
        user_msg = (
            f"用户问题：{state['user_task']}\n"
            f"执行计划：{state.get('plan', [])}\n\n"
            f"检索上下文：\n{state.get('research_context', '')}"
        )
        resp = await model.ainvoke([SystemMessage(content=prompt), HumanMessage(content=user_msg)])
        return {
            "approval_status": "approved",
            "final_answer": extract_text(resp.content),
        }

    async def coder_node(state: MultiAgentState) -> dict[str, Any]:
        """角色 3 — Coder：基于上下文和审查反馈生成完整修改草案与标准 Diff。"""
        repo_root = Path(state["repo_root"])
        feedback = state.get("review_feedback", "")
        feedback_section = (
            f"\n上次审查未通过，请务必修复以下问题：\n{feedback}\n" if feedback else ""
        )

        prompt = (
            "你是资深 Python 编码工程师（Coder）。请严格输出 JSON 格式的代码修改方案：\n"
            '{"file_path": "相对仓库根目录的路径", '
            '"summary": "一句话说明改动点", '
            '"new_content": "修改后的完整文件内容"}\n'
            "要求：保持代码风格整洁、语法正确，不要在 JSON 外输出多余文本。"
        )
        user_msg = (
            f"用户需求：{state['user_task']}\n"
            f"执行计划：{state.get('plan', [])}\n"
            f"{feedback_section}\n"
            f"参考源码上下文：\n{state.get('research_context', '')}"
        )
        resp = await model.ainvoke([SystemMessage(content=prompt), HumanMessage(content=user_msg)])
        draft = PatchDraft.model_validate(_parse_json_payload(extract_text(resp.content)))

        # 安全校验路径并计算标准 Unified Diff
        target = resolve_safe_path(repo_root, draft.file_path)
        old_text = target.read_text(encoding="utf-8") if target.is_file() else ""
        diff_text = _compute_unified_diff(draft.file_path, old_text, draft.new_content)

        return {
            "proposed_patch": {
                "file_path": draft.file_path,
                "summary": draft.summary,
                "new_content": draft.new_content,
                "unified_diff": diff_text,
            },
            "revision_count": state.get("revision_count", 0) + 1,
        }

    async def reviewer_node(state: MultiAgentState) -> dict[str, Any]:
        """角色 4 — Reviewer：双层审查（路径/AST语法硬校验 + LLM 逻辑审查）。"""
        repo_root = Path(state["repo_root"])
        patch = state.get("proposed_patch") or {}
        file_path = patch.get("file_path", "")
        new_content = patch.get("new_content", "")
        diff_text = patch.get("unified_diff", "")

        # 硬校验 1：路径穿越检查
        try:
            resolve_safe_path(repo_root, file_path)
        except ValueError as exc:
            return {"review_approved": False, "review_feedback": f"安全拦截：{exc}"}

        # 硬校验 2：必须产生有效改动
        if not diff_text.strip():
            return {
                "review_approved": False,
                "review_feedback": "生成内容与原文件完全一致，无有效 Diff。",
            }

        # 硬校验 3：Python 文件强制通过 AST 语法解析校验
        if file_path.endswith(".py"):
            try:
                ast.parse(new_content)
            except SyntaxError as exc:
                return {
                    "review_approved": False,
                    "review_feedback": f"Python 语法错误（第 {exc.lineno} 行）：{exc.msg}",
                }

        # 软校验：LLM 审查代码逻辑与边界安全性
        prompt = (
            "你是严谨的 Code Reviewer。请检查以下补丁是否满足需求且无明显隐患，"
            '严格返回 JSON：{"approved": true 或 false, "feedback": "简短审查意见"}'
        )
        review_input = (
            f"需求：{state['user_task']}\n"
            f"改动摘要：{patch.get('summary', '')}\n"
            f"Unified Diff：\n{diff_text}"
        )
        resp = await model.ainvoke(
            [SystemMessage(content=prompt), HumanMessage(content=review_input)]
        )
        try:
            parsed = _parse_json_payload(extract_text(resp.content))
            decision = ReviewDecision.model_validate(parsed)
        except Exception:
            decision = ReviewDecision(approved=True, feedback="已通过语法与安全基线检查。")

        return {
            "review_approved": decision.approved,
            "review_feedback": decision.feedback,
        }

    def human_approval_node(state: MultiAgentState) -> dict[str, Any]:
        """人工审批断点（HITL）：调用 `interrupt()` 挂起状态机，等待人工确认 Diff。"""
        patch = state.get("proposed_patch") or {}
        # interrupt() 会把待审批载荷返回给调用方，并将当前状态持久化到 Checkpointer；
        # 直到调用方用 Command(resume={"approved": ..., "comment": ...}) 恢复才会继续往下执行。
        human_reply = interrupt(
            {
                "action": "apply_patch",
                "file_path": patch.get("file_path", ""),
                "summary": patch.get("summary", ""),
                "unified_diff": patch.get("unified_diff", ""),
                "review_feedback": state.get("review_feedback", ""),
            }
        )
        approved = bool(human_reply.get("approved")) if isinstance(human_reply, dict) else bool(
            human_reply
        )
        comment = (
            str(human_reply.get("comment", "")) if isinstance(human_reply, dict) else ""
        )
        return {
            "approval_status": "approved" if approved else "rejected",
            "approval_comment": comment,
        }

    def apply_patch_node(state: MultiAgentState) -> dict[str, Any]:
        """获得人工批准后执行真正的文件落盘写入（再次校验安全路径）。"""
        repo_root = Path(state["repo_root"])
        patch = state.get("proposed_patch") or {}
        file_path = patch["file_path"]
        target = resolve_safe_path(repo_root, file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(patch["new_content"], encoding="utf-8")

        return {
            "final_answer": (
                f"已获人工批准并将修改写入 `{file_path}`。\n"
                f"改动摘要：{patch.get('summary', '')}"
            )
        }

    def abort_patch_node(state: MultiAgentState) -> dict[str, Any]:
        """人工拒绝修改：安全终止，不对磁盘做任何改动。"""
        patch = state.get("proposed_patch") or {}
        reason = state.get("approval_comment") or "人工审批未通过"
        return {
            "final_answer": (
                f"已取消对 `{patch.get('file_path', '')}` 的修改（磁盘文件未改动）。"
                f"原因：{reason}"
            )
        }

    def _route_after_research(state: MultiAgentState) -> Literal["responder", "coder"]:
        return "coder" if state.get("intent") == "edit" else "responder"

    def _route_after_review(state: MultiAgentState) -> Literal["coder", "human_approval"]:
        if not state.get("review_approved", False) and state.get("revision_count", 0) < 2:
            return "coder"
        return "human_approval"

    def _route_after_approval(state: MultiAgentState) -> Literal["apply_patch", "abort_patch"]:
        return "apply_patch" if state.get("approval_status") == "approved" else "abort_patch"

    # 组装多智能体状态图
    builder = StateGraph(MultiAgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("responder", responder_node)
    builder.add_node("coder", coder_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("apply_patch", apply_patch_node)
    builder.add_node("abort_patch", abort_patch_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_conditional_edges(
        "researcher",
        _route_after_research,
        {"responder": "responder", "coder": "coder"},
    )
    builder.add_edge("responder", END)
    builder.add_edge("coder", "reviewer")
    builder.add_conditional_edges(
        "reviewer",
        _route_after_review,
        {"coder": "coder", "human_approval": "human_approval"},
    )
    builder.add_conditional_edges(
        "human_approval",
        _route_after_approval,
        {"apply_patch": "apply_patch", "abort_patch": "abort_patch"},
    )
    builder.add_edge("apply_patch", END)
    builder.add_edge("abort_patch", END)

    return builder.compile(checkpointer=checkpointer)
