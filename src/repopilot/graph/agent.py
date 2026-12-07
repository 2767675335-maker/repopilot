"""RepoPilot M1 单 Agent ReAct 状态图（里程碑 M1 - Task 1.2）。

图拓扑结构：
    START -> agent --(有 tool_calls)--> tools -> agent
                   --(无 tool_calls)--> END

核心工程设计：
1. 依赖注入（`llm` 与 `checkpointer` 均支持外部传入）：
   - 单元测试可注入假模型 + `MemorySaver`，离线 0 成本毫秒级验证整条状态机；
   - 生产环境默认使用 `get_llm()`，并在 FastAPI `lifespan` 中注入 `AsyncSqliteSaver`。
2. `RemainingSteps` 步数熔断：
   - 当剩余步数 `<= 2` 且模型仍想继续调用工具时，主动终止循环并返回兜底提示，
     防止触发 `GraphRecursionError` 导致接口 500 报错或无限烧 Token。
"""

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from repopilot.graph.state import RepoPilotState
from repopilot.llm import get_llm
from repopilot.tools.langchain_tools import REPO_TOOLS

SYSTEM_PROMPT = """你是 RepoPilot，一名严谨的资深 Python / 软件架构研发助手。

工作规范：
1. 回答代码库相关问题前，必须先用工具（retrieve_knowledge / list_files / search_code / read_file）
   查证源码，严禁凭空猜测或编造文件路径、函数名和行号。
2. 遇到架构原理、业务流程或自然语言描述类问题，优先调用 retrieve_knowledge 做混合 RAG 召回；
   遇到精确符号或正则查找，使用 search_code；最后用 read_file 按行号精读关键实现。
3. 最终回答中，尽量给出精确的引用位置（格式如 `src/repopilot/tools/repo_tools.py:19`）。
4. 如果工具返回错误（如路径不存在或正则非法），请根据报错修正参数后重试。
5. 默认使用简洁、专业的中文回答。
"""


def _should_continue(state: RepoPilotState) -> Literal["tools", "__end__"]:
    """路由决策函数：检查最后一条 AI 消息是否包含工具调用请求。"""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END


def build_agent_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """构建并编译 RepoPilot 的 ReAct Agent 状态图。"""
    base_model = llm or get_llm()
    # 将只读仓库工具绑定到模型，使模型能够输出结构化的 tool_calls
    model_with_tools = base_model.bind_tools(REPO_TOOLS)

    async def call_model(state: RepoPilotState) -> dict[str, list[AIMessage]]:
        """Agent 推理节点：拼接系统提示词与历史消息，调用 LLM 决定下一步动作。"""
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await model_with_tools.ainvoke(messages)

        # 步数熔断保护：如果剩余步数不足以再走完“tools -> agent”这一轮，直接收尾返回
        remaining = state.get("remaining_steps", 99)
        if remaining <= 2 and isinstance(response, AIMessage) and response.tool_calls:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "已达到单次推理的最大步数上限，为避免死循环已主动停止工具调用。"
                            "请缩小问题范围或拆分为更具体的子问题后重试。"
                        )
                    )
                ]
            }

        return {"messages": [response]}

    # 1. 注册状态与节点
    graph_builder = StateGraph(RepoPilotState)
    graph_builder.add_node("agent", call_model)
    graph_builder.add_node("tools", ToolNode(REPO_TOOLS))

    # 2. 连接边与条件路由
    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges(
        "agent",
        _should_continue,
        {"tools": "tools", END: END},
    )
    graph_builder.add_edge("tools", "agent")

    # 3. 编译为可执行状态图（可选挂载 Checkpointer 实现多轮会话持久化）
    return graph_builder.compile(checkpointer=checkpointer)
