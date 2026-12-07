"""RepoPilot FastAPI 后端服务入口（里程碑 M1 & M2）。

核心工程设计：
1. 应用工厂 `create_app(llm=..., db_path=..., rag_manager=...)`：
   - 生产环境通过 `uvicorn repopilot.api.main:app` 启动，使用 `.env` 的 Gemini、SQLite 与 RAG 索引；
   - 单元测试可注入假模型、临时 SQLite 文件与假 Embedder，离线完整测试所有路由。
2. `lifespan` 生命周期管理：
   - 启动时初始化 `AsyncSqliteSaver` 与 `RagIndexManager`，并挂载到 `app.state`；
   - 关闭时自动释放数据库连接，避免 Windows 文件句柄泄漏。
3. 路由一览：
   - `GET /health`：健康检查
   - `POST /chat` & `POST /chat/stream`：非流式与 SSE 流式对话（支持工具调用与混合 RAG）
   - `GET /threads/{thread_id}/history`：读取 SQLite 持久化的多轮历史
   - `POST /index` & `POST /retrieve`：构建仓库混合索引与对比 bm25 / vector / hybrid 检索结果
"""

import json
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from repopilot import __version__
from repopilot.api.metrics import MetricsTracker
from repopilot.api.schemas import (
    ChatRequest,
    ChatResponse,
    HistoryMessage,
    IndexRequest,
    IndexResponse,
    PendingApproval,
    RetrieveRequest,
    RetrieveResponse,
    ThreadHistoryResponse,
    ToolCallRecord,
    WorkflowResponse,
    WorkflowResumeRequest,
    WorkflowRunRequest,
    extract_text,
)
from repopilot.config import get_settings
from repopilot.graph.agent import build_agent_graph
from repopilot.graph.multi_agent import build_multi_agent_graph
from repopilot.rag.store import (
    RagIndexManager,
    get_default_rag_manager,
    set_default_rag_manager,
)

# 模块加载时先读取 .env（同时确保 NO_PROXY / GOOGLE_API_KEY 进入环境变量）
load_dotenv()


def _resolve_repo_path(repo_path: str | None) -> Path:
    """校验并规范化目标仓库目录；不存在或非目录时直接返回 HTTP 400。"""
    settings = get_settings()
    raw_path = Path(repo_path) if repo_path else settings.TARGET_REPO_PATH
    resolved = raw_path.resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise HTTPException(status_code=400, detail=f"仓库目录不存在或不可用: {raw_path}")
    return resolved


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """按标准 Server-Sent Events 协议封装单帧消息。"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _get_graph(request: Request) -> CompiledStateGraph:
    """从 FastAPI app.state 获取已完成初始化的 Agent 状态图。"""
    graph: CompiledStateGraph | None = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Agent 服务尚未完成初始化")
    return graph


def _get_rag_manager(request: Request) -> RagIndexManager:
    """获取当前应用挂载的 RAG 索引管理器。"""
    manager: RagIndexManager | None = getattr(request.app.state, "rag_manager", None)
    return manager if manager is not None else get_default_rag_manager()


def _get_workflow(request: Request) -> CompiledStateGraph:
    """获取已完成初始化的多智能体协同工作流图。"""
    workflow: CompiledStateGraph | None = getattr(request.app.state, "workflow", None)
    if workflow is None:
        raise HTTPException(status_code=503, detail="多智能体工作流尚未完成初始化")
    return workflow


def _format_workflow_response(thread_id: str, result: dict[str, Any]) -> WorkflowResponse:
    """将多智能体图执行结果统一转换为完成态或待审批挂起态响应。"""
    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        return WorkflowResponse(
            thread_id=thread_id,
            status="waiting_approval",
            intent=result.get("intent"),
            plan=result.get("plan", []),
            pending_approval=PendingApproval(
                file_path=payload.get("file_path", ""),
                summary=payload.get("summary", ""),
                unified_diff=payload.get("unified_diff", ""),
                review_feedback=payload.get("review_feedback", ""),
            ),
        )
    return WorkflowResponse(
        thread_id=thread_id,
        status="completed",
        intent=result.get("intent"),
        plan=result.get("plan", []),
        final_answer=result.get("final_answer", ""),
    )


def create_app(
    llm: BaseChatModel | None = None,
    db_path: Path | None = None,
    rag_manager: RagIndexManager | None = None,
) -> FastAPI:
    """创建并配置 FastAPI 应用实例（支持依赖注入用于测试）。"""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
        settings = get_settings()
        sqlite_path = db_path or settings.SQLITE_DB_PATH
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        active_rag = rag_manager or RagIndexManager(index_root=sqlite_path.parent / "rag_index")
        app_instance.state.rag_manager = active_rag
        # 同步给 Agent 工具层共用同一份索引管理器（共享内存与磁盘缓存）
        set_default_rag_manager(active_rag)

        async with AsyncSqliteSaver.from_conn_string(str(sqlite_path)) as checkpointer:
            await checkpointer.setup()
            app_instance.state.graph = build_agent_graph(llm=llm, checkpointer=checkpointer)
            app_instance.state.workflow = build_multi_agent_graph(
                llm=llm,
                checkpointer=checkpointer,
                rag_manager=active_rag,
            )
            yield

    application = FastAPI(
        title="RepoPilot API",
        version=__version__,
        lifespan=lifespan,
    )

    # 挂载轻量级耗时监控中间件（排除 /metrics 自身避免统计自循环）
    tracker = MetricsTracker()
    application.state.metrics = tracker

    @application.middleware("http")
    async def track_request_metrics(request: Request, call_next: Any) -> Any:
        t0 = time.perf_counter()
        response = await call_next(request)
        if request.url.path not in {"/metrics", "/docs", "/openapi.json", "/favicon.ico"}:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            tracker.record(request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @application.get("/metrics")
    async def get_metrics(request: Request) -> dict[str, Any]:
        """返回服务请求计数、平均/P95 延迟与最近调用轨迹。"""
        return request.app.state.metrics.snapshot()

    @application.get("/health")
    async def health() -> dict[str, str]:
        """基础健康检查接口（不依赖外部 API Key）。"""
        settings = get_settings()
        return {
            "status": "ok",
            "version": __version__,
            "model": settings.GEMINI_MODEL,
        }

    @application.post("/index", response_model=IndexResponse)
    async def build_repo_index(req: IndexRequest, request: Request) -> IndexResponse:
        """构建或刷新目标代码仓库的混合 RAG 索引，并返回切片数与耗时。"""
        repo_root = _resolve_repo_path(req.repo_path)
        manager = _get_rag_manager(request)

        t0 = time.perf_counter()
        retriever = manager.build_index(repo_root, force_rebuild=req.force_rebuild)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        return IndexResponse(
            repo_path=str(repo_root),
            chunk_count=len(retriever.chunks),
            index_dir=str(manager.index_dir_for(repo_root)),
            elapsed_ms=elapsed_ms,
        )

    @application.post("/retrieve", response_model=RetrieveResponse)
    async def retrieve_chunks(req: RetrieveRequest, request: Request) -> RetrieveResponse:
        """直接调用混合检索引擎，支持在 Swagger 中对比 bm25 / vector / hybrid 效果。"""
        repo_root = _resolve_repo_path(req.repo_path)
        manager = _get_rag_manager(request)
        retriever = manager.get_retriever(repo_root)
        results = retriever.search(req.query, top_k=req.top_k, mode=req.mode)
        return RetrieveResponse(query=req.query, mode=req.mode, results=results)

    @application.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, request: Request) -> ChatResponse:
        """非流式对话接口：等待 Agent 完成工具调用与汇总后一次性返回。"""
        graph = _get_graph(request)
        repo_root = _resolve_repo_path(req.repo_path)
        thread_id = req.thread_id or str(uuid4())

        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=req.message)],
                "repo_root": str(repo_root),
            },
            config={"configurable": {"thread_id": thread_id}},
        )

        messages = result["messages"]
        last_human_idx = 0
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx

        tool_calls: list[ToolCallRecord] = []
        for msg in messages[last_human_idx + 1 :]:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append(ToolCallRecord(name=tc["name"], args=tc.get("args", {})))

        final_answer = extract_text(messages[-1].content) if messages else ""
        return ChatResponse(thread_id=thread_id, answer=final_answer, tool_calls=tool_calls)

    @application.post("/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        """SSE 流式对话接口：实时推送工具调用状态与模型生成的文本片段。"""
        graph = _get_graph(request)
        repo_root = _resolve_repo_path(req.repo_path)
        thread_id = req.thread_id or str(uuid4())

        async def event_generator() -> AsyncGenerator[str, None]:
            yield _format_sse("meta", {"thread_id": thread_id})
            emitted_tokens = False

            try:
                async for mode, chunk in graph.astream(
                    {
                        "messages": [HumanMessage(content=req.message)],
                        "repo_root": str(repo_root),
                    },
                    config={"configurable": {"thread_id": thread_id}},
                    stream_mode=["messages", "updates"],
                ):
                    if mode == "messages":
                        msg_chunk, metadata = chunk
                        if (
                            isinstance(msg_chunk, AIMessageChunk)
                            and metadata.get("langgraph_node") == "agent"
                        ):
                            delta = extract_text(msg_chunk.content)
                            if delta:
                                emitted_tokens = True
                                yield _format_sse("token", {"content": delta})

                    elif mode == "updates":
                        for node_name, payload in chunk.items():
                            node_messages = payload.get("messages", [])
                            for msg in node_messages:
                                if node_name == "agent" and isinstance(msg, AIMessage):
                                    for tc in msg.tool_calls:
                                        yield _format_sse(
                                            "tool_call",
                                            {"name": tc["name"], "args": tc.get("args", {})},
                                        )
                                    if not msg.tool_calls and not emitted_tokens:
                                        text = extract_text(msg.content)
                                        if text:
                                            yield _format_sse("token", {"content": text})

                                elif node_name == "tools" and isinstance(msg, ToolMessage):
                                    raw_text = extract_text(msg.content)
                                    preview = (
                                        raw_text[:300] + "..."
                                        if len(raw_text) > 300
                                        else raw_text
                                    )
                                    yield _format_sse(
                                        "tool_result",
                                        {"name": msg.name or "tool", "preview": preview},
                                    )

                yield _format_sse("done", {"thread_id": thread_id})
            except Exception as exc:
                yield _format_sse("error", {"detail": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/threads/{thread_id}/history", response_model=ThreadHistoryResponse)
    async def get_thread_history(thread_id: str, request: Request) -> ThreadHistoryResponse:
        """从 SQLite Checkpointer 读取指定会话的历史消息（重启后仍可恢复）。"""
        graph = _get_graph(request)
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        raw_messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []

        history: list[HistoryMessage] = []
        for msg in raw_messages:
            if isinstance(msg, HumanMessage):
                history.append(HistoryMessage(role="user", content=extract_text(msg.content)))
            elif isinstance(msg, AIMessage):
                text = extract_text(msg.content)
                if text:
                    history.append(HistoryMessage(role="assistant", content=text))
            elif isinstance(msg, ToolMessage):
                history.append(
                    HistoryMessage(
                        role=f"tool:{msg.name or 'unknown'}",
                        content=extract_text(msg.content),
                    )
                )

        return ThreadHistoryResponse(thread_id=thread_id, messages=history)

    @application.post("/workflow/run", response_model=WorkflowResponse)
    async def run_workflow(req: WorkflowRunRequest, request: Request) -> WorkflowResponse:
        """启动多智能体协作流程；若为改代码任务，将在写入前自动挂起等待人工审批。"""
        workflow = _get_workflow(request)
        repo_root = _resolve_repo_path(req.repo_path)
        thread_id = req.thread_id or str(uuid4())

        try:
            result = await workflow.ainvoke(
                {"user_task": req.task, "repo_root": str(repo_root)},
                config={"configurable": {"thread_id": thread_id}},
            )
        except Exception as exc:
            raise HTTPException(status_code=504, detail=f"模型调用超时或上游异常: {exc}") from exc
        return _format_workflow_response(thread_id, result)

    @application.post("/workflow/resume", response_model=WorkflowResponse)
    async def resume_workflow(req: WorkflowResumeRequest, request: Request) -> WorkflowResponse:
        """对挂起的补丁提交人工审批结果（approved=true 落盘写入，false 安全取消）。"""
        workflow = _get_workflow(request)
        result = await workflow.ainvoke(
            Command(resume={"approved": req.approved, "comment": req.comment}),
            config={"configurable": {"thread_id": req.thread_id}},
        )
        return _format_workflow_response(req.thread_id, result)

    return application


# 供 uvicorn repopilot.api.main:app 直接启动的默认应用实例
app = create_app()
