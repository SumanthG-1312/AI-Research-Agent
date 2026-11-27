
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_research_rejects_short_query():
    response = client.post(
        "/api/v1/research",
        json={"query": "a"}
    )

    assert response.status_code == 422
