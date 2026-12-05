from langgraph.graph import MessagesState
from langgraph.managed import RemainingSteps


class RepoPilotState(MessagesState, total=False):
    """Shared LangGraph state for RepoPilot workflows.

    Extend this state in later milestones (e.g., retrieved_docs in M2,
    plan / pending_patch / review_feedback in M3).
    """

    repo_root: str
    remaining_steps: RemainingSteps
