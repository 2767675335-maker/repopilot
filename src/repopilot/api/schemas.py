"""FastAPI 请求/响应数据模型与消息内容解析工具（里程碑 M1 - Task 1.3）。"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from repopilot.rag.retriever import SearchMode, SearchResult


def extract_text(content: Any) -> str:
    """将 LangChain 消息的 content 统一提取为纯文本。

    兼容两类常见返回结构：
    1. 普通字符串（如 OpenAI 或假模型返回 `"OK"`）；
    2. 多模态/推理内容块列表（如 Gemini 3.8 返回 `[{'type': 'text', 'text': '...'}]`）。
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


class ChatRequest(BaseModel):
    """非流式与流式对话接口共用的请求体。"""

    message: str = Field(..., min_length=1, description="用户输入的问题")
    thread_id: str | None = Field(
        default=None,
        description="会话 ID；传入相同 ID 可延续上下文，不传则由服务端自动生成",
    )
    repo_path: str | None = Field(
        default=None,
        description="本次提问要分析的代码仓库路径；不传则使用 .env 中的 TARGET_REPO_PATH",
    )


class ToolCallRecord(BaseModel):
    """记录本轮对话中 Agent 实际调用的工具名与参数，便于前端展示与调试。"""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """POST /chat 的结构化返回。"""

    thread_id: str
    answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class HistoryMessage(BaseModel):
    """会话历史中的单条消息摘要。"""

    role: str
    content: str


class ThreadHistoryResponse(BaseModel):
    """GET /threads/{thread_id}/history 的返回结构。"""

    thread_id: str
    messages: list[HistoryMessage] = Field(default_factory=list)


class IndexRequest(BaseModel):
    """POST /index 请求体：触发仓库分块与双路向量/BM25 建索引。"""

    repo_path: str | None = Field(
        default=None,
        description="目标仓库目录；不传则使用 .env 中的 TARGET_REPO_PATH",
    )
    force_rebuild: bool = Field(
        default=True,
        description="是否强制重建索引（代码改动后设为 true；false 则优先复用磁盘缓存）",
    )


class IndexResponse(BaseModel):
    """POST /index 返回结构。"""

    repo_path: str
    chunk_count: int
    index_dir: str
    elapsed_ms: float


class RetrieveRequest(BaseModel):
    """POST /retrieve 请求体：用于调试与对比 bm25 / vector / hybrid 检索效果。"""

    query: str = Field(..., min_length=1, description="自然语言或带代码符号的检索问题")
    repo_path: str | None = Field(
        default=None,
        description="目标仓库目录；不传则使用 .env 中的 TARGET_REPO_PATH",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="返回前 K 条最相关代码块")
    mode: SearchMode = Field(
        default="hybrid",
        description="检索模式：hybrid（BM25+向量 RRF 融合）、bm25、vector",
    )


class RetrieveResponse(BaseModel):
    """POST /retrieve 返回结构。"""

    query: str
    mode: SearchMode
    results: list[SearchResult] = Field(default_factory=list)


class WorkflowRunRequest(BaseModel):
    """POST /workflow/run 请求体：启动多智能体协作流程（问答或改代码）。"""

    task: str = Field(..., min_length=1, description="自然语言研发需求（咨询原理或修改代码）")
    thread_id: str | None = Field(
        default=None,
        description="工作流会话 ID；当进入人工审批挂起时，恢复审批需传入同一 thread_id",
    )
    repo_path: str | None = Field(
        default=None,
        description="目标仓库路径；不传则使用 .env 中的 TARGET_REPO_PATH",
    )


class WorkflowResumeRequest(BaseModel):
    """POST /workflow/resume 请求体：对挂起的补丁做出人工批准或拒绝。"""

    thread_id: str = Field(..., min_length=1, description="待审批的工作流 thread_id")
    approved: bool = Field(..., description="true=批准落盘写入，false=拒绝并保持原文件不变")
    comment: str = Field(default="", description="可选审批备注或拒绝原因")


class PendingApproval(BaseModel):
    """挂起等待人工确认的补丁详情。"""

    file_path: str
    summary: str
    unified_diff: str
    review_feedback: str = ""


class WorkflowResponse(BaseModel):
    """多智能体工作流统一返回结构。"""

    thread_id: str
    status: Literal["completed", "waiting_approval"]
    intent: str | None = None
    plan: list[str] = Field(default_factory=list)
    final_answer: str = ""
    pending_approval: PendingApproval | None = None
