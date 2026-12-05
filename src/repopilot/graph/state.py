"""LangGraph 全局状态定义。"""

from langgraph.graph import MessagesState
from langgraph.managed import RemainingSteps


class RepoPilotState(MessagesState, total=False):
    """RepoPilot 工作流共享状态。

    继承自 LangGraph 内置的 `MessagesState`（自带 `messages` 字段与自动追加 Reducer）：
    - `repo_root`: 当前会话允许访问的仓库根目录，通过 InjectedState 注入工具，禁止 LLM 自行篡改。
    - `remaining_steps`: LangGraph 托管字段，记录距离 recursion_limit 还剩多少步，用于防死循环。
    后续里程碑将在此扩展 `retrieved_docs`（M2）、`plan / pending_patch`（M3）等字段。
    """

    repo_root: str
    remaining_steps: RemainingSteps
