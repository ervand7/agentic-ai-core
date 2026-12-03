"""Expose the app's document search over MCP stdio."""

import json
from collections.abc import Callable
from typing import Annotated, Any
from uuid import uuid4

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from app.domains.ai_tasks.application.tool_runner import (
    SEARCH_DOCS_TOOL_NAME,
    ToolRunner,
)
from app.domains.ai_tasks.domain.ports import ToolCall


def build_server(get_tool_runner: Callable[[], ToolRunner]) -> MCPServer:
    server = MCPServer("agentic-ai-core")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    async def search_docs(
        ctx: Context,
        query: Annotated[str, Field(min_length=1)],
        top_k: Annotated[int, Field(ge=1, le=5)] = 3,
        filename: str | None = None,
        keyword: str | None = None,
        min_similarity: Annotated[float, Field(ge=0, le=1)] | None = None,
    ) -> dict[str, Any]:
        """Search uploaded documents by semantic meaning and return source snippets."""
        arguments = {
            "query": query,
            "top_k": top_k,
            "filename": filename,
            "keyword": keyword,
            "min_similarity": min_similarity,
        }
        meta = ctx.request_context.meta or {}
        request_id = meta.get("request_id")
        execution = await get_tool_runner().execute(
            ToolCall(
                id=f"mcp_{ctx.request_id}",
                name=SEARCH_DOCS_TOOL_NAME,
                arguments=json.dumps(arguments),
            ),
            request_id=request_id if isinstance(request_id, str) else uuid4().hex,
        )
        if execution.status != "executed" or "error" in execution.result:
            raise ToolError(
                str(execution.result.get("error", "Document search failed."))
            )
        return execution.result

    return server


def main() -> None:
    from app.domains.documents.api.dependencies import get_search_documents_service

    build_server(
        lambda: ToolRunner(document_search=get_search_documents_service())
    ).run("stdio")


if __name__ == "__main__":
    main()
