"""MCP adapter for the handwritten research agent's tool runner."""

import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, cast

from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError

from app.domains.ai_tasks.api.schemas import ToolExecutionResult
from app.domains.ai_tasks.application.tool_runner import SEARCH_DOCS_TOOL_NAME
from app.domains.ai_tasks.domain.ports import ToolCall
from app.shared.config import Settings
from app.shared.exceptions import LLMTemporaryError

logger = logging.getLogger(__name__)
CONNECTION_ERRORS = (
    MCPError,
    OSError,
    BrokenResourceError,
    ClosedResourceError,
    EndOfStream,
)


def research_mcp_server(settings: Settings) -> StdioServerParameters:
    """Launch the bundled server with settings shared by API document search."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.domains.documents.api.mcp_server"],
        env={
            "OPENAI_API_KEY": settings.OPENAI_API_KEY,
            "OPENAI_EMBEDDING_MODEL": settings.OPENAI_EMBEDDING_MODEL,
            "OPENAI_TIMEOUT_SECONDS": str(settings.OPENAI_TIMEOUT_SECONDS),
            "OPENAI_MAX_RETRIES": str(settings.OPENAI_MAX_RETRIES),
            "OPENAI_RETRY_BASE_DELAY_SECONDS": str(
                settings.OPENAI_RETRY_BASE_DELAY_SECONDS
            ),
            "QDRANT_URL": settings.QDRANT_URL,
            "QDRANT_COLLECTION_NAME": settings.QDRANT_COLLECTION_NAME,
        },
    )


class MCPResearchToolRunner:
    def __init__(self, session: ClientSession, tool: types.Tool):
        self._session = session
        self.tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
        ]

    async def execute(
        self,
        call: ToolCall,
        *,
        request_id: str,
        approved_tool_call_ids: set[str] | None = None,
    ) -> ToolExecutionResult:
        # The approval argument is part of the shared runner contract.
        # This runner only accepts read-only search, regardless of approvals.
        allowed = call.name == SEARCH_DOCS_TOOL_NAME
        if allowed:
            arguments, result = await self._search(call.arguments, request_id)
            status = "failed" if "error" in result else "executed"
        else:
            arguments = {}
            result = {"error": f"Tool not allowed: {call.name}"}
            status = "rejected"

        return ToolExecutionResult(
            name=call.name,
            arguments=arguments,
            result=result,
            tool_call_id=call.id,
            risk="read_only" if allowed else "unknown",
            approved=allowed,
            status=status,
            error=result.get("error"),
        )

    async def _search(
        self, raw_arguments: str, request_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            arguments = None
        if not isinstance(arguments, dict):
            return {}, {"error": "Invalid tool arguments: expected a JSON object."}

        # Carry our HTTP request ID through MCP for the server's audit log.
        meta = cast(types.RequestParamsMeta, cast(object, {"request_id": request_id}))
        try:
            reply = await self._session.call_tool(
                SEARCH_DOCS_TOOL_NAME, arguments, meta=meta
            )
        except CONNECTION_ERRORS as exc:
            logger.warning("mcp_tool_failed request_id=%s error=%s", request_id, exc)
            return arguments, {"error": "The MCP document search call failed."}

        if reply.is_error:
            for item in reply.content:
                if isinstance(item, types.TextContent):
                    return arguments, {"error": item.text}
            return arguments, {"error": "MCP document search failed."}

        if not isinstance(reply.structured_content, dict):
            return arguments, {
                "error": "MCP document search returned an invalid result."
            }
        return arguments, reply.structured_content


@asynccontextmanager
async def connect_research_tools(
    server: StdioServerParameters, *, timeout: float
) -> AsyncIterator[MCPResearchToolRunner]:
    # Close the MCP session and process without wrapping unrelated agent errors.
    stack = AsyncExitStack()
    try:
        try:
            read, write = await stack.enter_async_context(stdio_client(server))
            session = await stack.enter_async_context(
                ClientSession(read, write, read_timeout_seconds=timeout)
            )
            await session.initialize()
            discovered = await session.list_tools()
        except CONNECTION_ERRORS as exc:
            logger.warning("mcp_connection_failed error=%s", exc)
            raise LLMTemporaryError(
                "The MCP document search server is unavailable."
            ) from exc

        for tool in discovered.tools:
            if tool.name == SEARCH_DOCS_TOOL_NAME:
                yield MCPResearchToolRunner(session, tool)
                return
        raise LLMTemporaryError("The MCP server does not expose search_docs.")
    finally:
        await stack.aclose()
