from langchain_google_genai import ChatGoogleGenerativeAI

from repopilot.config import get_settings


def get_llm(
    model_name: str | None = None,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model with streaming enabled."""
    settings = get_settings()
    if settings.GOOGLE_API_KEY is None:
        raise ValueError("GOOGLE_API_KEY is not configured in .env or environment variables.")

    return ChatGoogleGenerativeAI(
        model=model_name or settings.GEMINI_MODEL,
        google_api_key=settings.GOOGLE_API_KEY.get_secret_value(),
        temperature=temperature,
        streaming=True,
    )
