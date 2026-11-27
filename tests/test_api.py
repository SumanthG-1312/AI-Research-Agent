
import app.main as main_module
from fastapi.testclient import TestClient


client = TestClient(main_module.app)


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["version"] == "0.2.0"


def test_research_rejects_short_query():
    response = client.post(
        "/api/v1/research",
        json={"query": "a"},
    )

    assert response.status_code == 422


def test_research_rejects_long_query():
    response = client.post(
        "/api/v1/research",
        json={"query": "a" * 5001},
    )

    assert response.status_code == 422


def test_research_success(monkeypatch):
    monkeypatch.setattr(
        main_module.settings,
        "OPENAI_API_KEY",
        "test-key",
    )

    monkeypatch.setattr(
        main_module,
        "run_research",
        lambda query: {
            "answer": "AI agents can use tools to complete tasks.",
            "sources": [
                {
                    "title": "Example source",
                    "url": "https://example.com/article",
                    "snippet": "An example research result.",
                }
            ],
            "tools_called": ["search_web"],
        },
    )

    response = client.post(
        "/api/v1/research",
        json={"query": "Explain AI agents"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "completed"
    assert data["answer"].startswith("AI agents")
    assert len(data["sources"]) == 1
    assert data["tools_called"] == ["search_web"]


def test_research_requires_api_key(monkeypatch):
    monkeypatch.setattr(
        main_module.settings,
        "OPENAI_API_KEY",
        "",
    )

    response = client.post(
        "/api/v1/research",
        json={"query": "Explain AI agents"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "OpenAI API key is not configured."
