"""Exercise the MCP stdio protocol and the existing research loop together."""

import asyncio
import json
import sys
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.domains.ai_tasks.api import dependencies
from app.domains.ai_tasks.application.tool_runner import ToolRunner
from app.domains.ai_tasks.domain.ports import (
    CompletionResult,
    ToolCall,
    ToolCompletionResult,
)
from app.domains.ai_tasks.infrastructure.mcp_tool_runner import connect_research_tools
from app.domains.documents.api.mcp_server import build_server
from app.domains.documents.application.ingest_document_service import (
    IngestDocumentService,
)
from app.domains.documents.application.search_documents_service import (
    SearchDocumentsService,
)
from app.domains.documents.infrastructure.in_memory_vector_store import (
    InMemoryVectorStore,
)
from app.main import app
from tests.integration.fakes import FakeEmbeddingProvider, FakeLLMProvider

pytestmark = pytest.mark.integration
QUESTION = "What happens to the retry delay after a failure?"


async def document_search() -> SearchDocumentsService:
    store = InMemoryVectorStore()
    embeddings = FakeEmbeddingProvider()
    await IngestDocumentService(
        embedding_provider=embeddings,
        vector_store=store,
        chunk_size=500,
        chunk_overlap=0,
    ).execute(
        filename="research.md",
        content="The retry delay doubles after each failed attempt.",
        request_id="seed",
    )
    return SearchDocumentsService(embedding_provider=embeddings, vector_store=store)


@pytest.fixture
def test_server() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable, args=["-m", "tests.integration.test_mcp_research"]
    )


async def test_independent_client_discovers_and_calls_server(test_server):
    async with stdio_client(test_server) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=10) as client:
            await client.initialize()
            assert [tool.name for tool in (await client.list_tools()).tools] == [
                "search_docs"
            ]
            found = await client.call_tool("search_docs", {"query": QUESTION})
            assert not found.is_error
            assert "doubles" in found.structured_content["results"][0]["text"]
            invalid = await client.call_tool(
                "search_docs", {"query": QUESTION, "top_k": 0}
            )
            assert invalid.is_error


async def test_mcp_runner_maps_errors_and_enforces_allowlist(test_server):
    async with connect_research_tools(test_server, timeout=10) as runner:
        invalid = await runner.execute(
            ToolCall("bad-search", "search_docs", '{"query":"retries","top_k":0}'),
            request_id="request",
        )
        assert invalid.status == "failed"
        assert invalid.tool_call_id == "bad-search"
        assert invalid.result["error"] == invalid.error

        malformed = await runner.execute(
            ToolCall("bad-json", "search_docs", "[]"), request_id="request"
        )
        assert malformed.status == "failed"
        assert "expected a JSON object" in malformed.result["error"]

        rejected = await runner.execute(
            ToolCall("unknown", "unknown_tool", "{}"),
            request_id="request",
        )
        assert rejected.status == "rejected"


@pytest.fixture
def research_client(monkeypatch, test_server):
    model = FakeLLMProvider()
    model.complete = AsyncMock(
        side_effect=[
            CompletionResult('{"steps":["Search for retries"]}', "fake", 10),
            CompletionResult('{"steps":["Search for retries"]}', "fake", 10),
        ]
    )

    async def research_step(*, messages, tools, **_):
        if messages[-1]["role"] == "tool":
            result = json.loads(messages[-1]["content"])
            report = (
                "The retry delay doubles (research.md)."
                if "doubles" in result["results"][0]["text"]
                else "Insufficient evidence."
            )
            return ToolCompletionResult(report, "fake", 10, [])
        return ToolCompletionResult(
            "",
            "fake",
            10,
            [ToolCall("search-1", "search_docs", json.dumps({"query": QUESTION}))],
        )

    model.complete_with_tools = AsyncMock(side_effect=research_step)
    search = asyncio.run(document_search())
    settings = dependencies.get_settings().model_copy(
        update={"AGENT_ENABLE_REFLECTION": False}
    )
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    monkeypatch.setattr(dependencies, "get_search_documents_service", lambda: search)
    monkeypatch.setattr(dependencies, "OpenAILLMProvider", lambda _: model)
    monkeypatch.setattr(dependencies, "research_mcp_server", lambda _: test_server)
    dependencies.get_research_agent_service.cache_clear()
    try:
        with TestClient(app) as client:
            yield client, model
    finally:
        dependencies.get_research_agent_service.cache_clear()


def test_plain_and_mcp_research_use_the_same_evidence(research_client):
    client, model = research_client
    local = client.post("/research-agent", json={"topic": QUESTION})
    remote = client.post("/research-agent-mcp", json={"topic": QUESTION})
    assert local.status_code == remote.status_code == 200
    local_body, remote_body = local.json(), remote.json()
    assert (
        local_body["report"]
        == remote_body["report"]
        == "The retry delay doubles (research.md)."
    )
    assert remote_body["tool_calls"][0]["status"] == "executed"
    assert (
        remote_body["tool_calls"][0]["result"] == local_body["tool_calls"][0]["result"]
    )
    mcp_tools = model.complete_with_tools.call_args.kwargs["tools"]
    assert [tool["function"]["name"] for tool in mcp_tools] == ["search_docs"]


def test_unavailable_mcp_server_returns_503(research_client, monkeypatch, tmp_path):
    client, model = research_client
    monkeypatch.setattr(
        dependencies,
        "research_mcp_server",
        lambda _: StdioServerParameters(command=str(tmp_path / "missing-server")),
    )
    response = client.post("/research-agent-mcp", json={"topic": QUESTION})
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]
    model.complete.assert_not_awaited()


if __name__ == "__main__":
    search = asyncio.run(document_search())
    build_server(lambda: ToolRunner(document_search=search)).run("stdio")
