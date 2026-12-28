"""These run without Ollama: the model and the vector search are replaced with fakes."""

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

import main

client = TestClient(main.app)


def test_chunks_keep_their_page_number():
    chunks = main.load_chunks(main.PDF_PATH)
    assert {c.metadata["page"] for c in chunks} == {1, 2, 3}
    assert any("annual leave" in c.page_content.lower() for c in chunks if c.metadata["page"] == 2)


def test_web_context_prefers_chunks_about_the_question():
    text = "\n\n".join(["filler " * 150] * 6 + ["Parcels ship from the Penang warehouse."])
    assert "Penang" in main.pick_web_context("Which warehouse ships parcels?", text, limit=1)


def test_ask_sends_the_extracts_and_returns_their_pages(monkeypatch):
    seen = {}

    class FakeLlm:
        def invoke(self, messages):
            seen["system"] = messages[0][1]
            return AIMessage("14 days")

    documents = [Document(page_content="Annual leave is 14 days.", metadata={"page": 2})]
    monkeypatch.setattr(main, "retrieve", lambda question: documents)
    monkeypatch.setattr(main, "llm", FakeLlm())

    response = client.post("/ask", json={"question": "How much leave do I get?"})
    assert response.json() == {"answer": "14 days", "pages": [2]}
    assert "Annual leave is 14 days." in seen["system"]


def test_bad_input_is_refused():
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/summarize-website", json={"question": "hi", "url": "file:///etc/hosts"}).status_code == 422
