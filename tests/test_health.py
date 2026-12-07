from fastapi.testclient import TestClient

from repopilot.api.main import app
from repopilot.config import Settings


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.PORT == 8000
    assert settings.GEMINI_MODEL == "gemini-3.5-flash-lite"
