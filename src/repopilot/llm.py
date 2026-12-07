from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from repopilot.config import get_settings


def get_llm(
    model_name: str | None = None,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model with streaming, timeout, and bounded retries."""
    settings = get_settings()
    if settings.GOOGLE_API_KEY is None:
        raise ValueError("GOOGLE_API_KEY is not configured in .env or environment variables.")

    kwargs: dict[str, Any] = {
        "model": model_name or settings.GEMINI_MODEL,
        "google_api_key": settings.GOOGLE_API_KEY.get_secret_value(),
        "streaming": True,
        "timeout": 60,
        "max_retries": 3,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**kwargs)
