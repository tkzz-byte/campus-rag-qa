from app.server import create_app
from campus_rag.config import Config
from campus_rag.pipeline import RAGPipeline


def test_health_endpoint():
    config = Config.load()
    config.chunk.size = 256
    app = create_app(RAGPipeline(config))
    client = app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_ask_endpoint_rejects_empty_question():
    config = Config.load()
    config.chunk.size = 256
    app = create_app(RAGPipeline(config))
    client = app.test_client()
    response = client.post("/api/ask", json={"question": ""})
    assert response.status_code == 400
