from fastapi.testclient import TestClient

from app.api.main import app
from app.api.auth import verify_api_key
from app.api.client_registry import APIClient


client = TestClient(app)

TEST_CLIENT = APIClient(
    client_id="test-client",
    allowed_knowledge_bases=frozenset({"default", "test-kb"}),
)


def override_auth():
    return TEST_CLIENT


def test_health_is_public():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_requires_authentication():
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 401


def test_models_requires_authentication():
    response = client.get("/v1/models")

    assert response.status_code == 401


def test_chat_with_invalid_auth_header():
    response = client.post(
        "/v1/chat",
        headers={"Authorization": "Basic invalid"},
        json={
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid authorization header"


def test_chat_with_knowledge_base_returns_response(monkeypatch):
    from app.api.routes import rag_service

    def fake_answer(messages, knowledge_base_id, model, client):
        assert knowledge_base_id == "test-kb"
        assert model == "qwen"
        assert client.client_id == "test-client"
        return "The answer is grounded in the test document."

    monkeypatch.setattr(rag_service, "answer", fake_answer)
    app.dependency_overrides[verify_api_key] = override_auth

    try:
        response = client.post(
            "/v1/chat",
            json={
                "model": "qwen",
                "knowledge_base_id": "test-kb",
                "messages": [{"role": "user", "content": "Ask a question"}],
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "qwen"
    assert data["content"] == "The answer is grounded in the test document."
    assert data["id"].startswith("chatcmpl-")


def test_chat_maps_knowledge_base_access_error_to_404(monkeypatch):
    from app.api.routes import rag_service
    from app.api.client_registry import KnowledgeBaseAccessError

    def fake_answer(**kwargs):
        raise KnowledgeBaseAccessError()

    monkeypatch.setattr(rag_service, "answer", fake_answer)
    app.dependency_overrides[verify_api_key] = override_auth

    try:
        response = client.post(
            "/v1/chat",
            json={
                "model": "qwen",
                "knowledge_base_id": "restricted-kb",
                "messages": [{"role": "user", "content": "Ask a question"}],
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 404
    assert response.json()["detail"] == "Knowledge base not found"


def test_knowledge_base_listing_filters_to_client_access(monkeypatch):
    from types import SimpleNamespace
    from app.api import routes

    monkeypatch.setattr(
        routes,
        "list_knowledge_bases",
        lambda status: [
            SimpleNamespace(id="default", name="Default"),
            SimpleNamespace(id="test-kb", name="Test KB"),
            SimpleNamespace(id="private-kb", name="Private KB"),
        ],
    )
    app.dependency_overrides[verify_api_key] = override_auth

    try:
        response = client.get("/v1/knowledge-bases")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    ids = [kb["id"] for kb in response.json()["knowledge_bases"]]
    assert ids == ["default", "test-kb"]
    assert "private-kb" not in ids


def test_upload_rejects_non_pdf_extension(monkeypatch):
    from app.api import routes

    monkeypatch.setattr(routes, "authorize_knowledge_base", lambda *args: None)
    app.dependency_overrides[verify_api_key] = override_auth

    try:
        response = client.post(
            "/v1/knowledge-bases/test-kb/documents",
            files={"file": ("notes.txt", b"not a PDF", "text/plain")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 415
    assert response.json()["detail"] == "Only PDF uploads are supported"


def test_upload_rejects_invalid_pdf_header(monkeypatch):
    from app.api import routes

    monkeypatch.setattr(routes, "authorize_knowledge_base", lambda *args: None)
    app.dependency_overrides[verify_api_key] = override_auth

    try:
        response = client.post(
            "/v1/knowledge-bases/test-kb/documents",
            files={"file": ("fake.pdf", b"not really a PDF", "application/pdf")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 415
    assert response.json()["detail"] == "Uploaded file is not a valid PDF"
