from dotenv import load_dotenv
from fastapi import FastAPI

from repopilot import __version__
from repopilot.config import get_settings

load_dotenv()

app = FastAPI(title="RepoPilot API", version=__version__)


@app.get("/health")
async def health() -> dict[str, str]:
    """Basic health check endpoint."""
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "model": settings.GEMINI_MODEL,
    }


# TODO (M1 - Task 1.3):
# 1. Add FastAPI `lifespan` to initialize `AsyncSqliteSaver` (`settings.SQLITE_DB_PATH`)
#    and bind it as the compiled LangGraph checkpointer.
# 2. Implement `POST /chat` accepting `{thread_id, message, repo_path?}` and returning
#    structured response with citations.
# 3. Implement `POST /chat/stream` returning Server-Sent Events (SSE) streaming tokens
#    and tool call events.
