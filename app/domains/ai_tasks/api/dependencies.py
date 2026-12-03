"""FastAPI dependencies that wire concrete implementations into the API."""

from contextlib import asynccontextmanager
from functools import lru_cache
from secrets import compare_digest
from typing import AsyncIterator, cast

from agents import OpenAIProvider
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from openai import AsyncOpenAI

from app.domains.ai_tasks.application.langgraph_research_agent_service import (
    LangGraphResearchAgentService,
)
from app.domains.ai_tasks.application.agents_sdk_research_service import (
    AgentsSDKResearchService,
)
from app.domains.ai_tasks.application.research_agent_service import ResearchAgentService
from app.domains.ai_tasks.application.ai_tasks_service import AITasksService
from app.domains.ai_tasks.infrastructure.langgraph_checkpointer import (
    open_checkpointer,
)
from app.domains.ai_tasks.infrastructure.mcp_tool_runner import (
    connect_research_tools,
    research_mcp_server,
)
from app.domains.ai_tasks.infrastructure.openai_llm_provider import OpenAILLMProvider
from app.domains.documents.api.dependencies import get_search_documents_service
from app.shared.config import get_settings
from app.shared.infrastructure.openai_client import get_openai_client

reviewer_bearer = HTTPBearer(auto_error=False)


async def require_langgraph_reviewer(
    authorization: HTTPAuthorizationCredentials | None = Depends(reviewer_bearer),
) -> None:
    """Only holders of the configured reviewer token can resume paused runs."""
    token = get_settings().LANGGRAPH_REVIEWER_TOKEN.get_secret_value()
    presented = authorization.credentials if authorization is not None else ""
    if not token or not compare_digest(presented, token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid LangGraph reviewer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@lru_cache
def get_ai_tasks_service() -> AITasksService:
    """Compose the AI tasks service with the OpenAI LLM provider."""
    return AITasksService(
        llm_provider=OpenAILLMProvider(get_openai_client()),
        settings=get_settings(),
        document_search=get_search_documents_service(),
    )


@lru_cache
def get_research_agent_service() -> ResearchAgentService:
    """Compose the research agent with the OpenAI provider and doc search tool."""
    return ResearchAgentService(
        llm_provider=OpenAILLMProvider(get_openai_client()),
        settings=get_settings(),
        document_search=get_search_documents_service(),
    )


async def get_mcp_research_agent_service() -> AsyncIterator[ResearchAgentService]:
    """Use the same agent loop with one MCP session for this request."""
    settings = get_settings()
    async with connect_research_tools(
        research_mcp_server(settings), timeout=settings.OPENAI_TIMEOUT_SECONDS
    ) as runner:
        yield ResearchAgentService(
            llm_provider=OpenAILLMProvider(get_openai_client()),
            settings=settings,
            tool_runner=runner,
            tools=runner.tools,
        )


@lru_cache
def get_agents_sdk_research_service() -> AgentsSDKResearchService:
    """Compose the research workflow implemented with the OpenAI Agents SDK."""
    return AgentsSDKResearchService(
        settings=get_settings(),
        document_search=get_search_documents_service(),
        model_provider=OpenAIProvider(
            openai_client=cast(AsyncOpenAI, cast(object, get_openai_client()))
        ),
    )


@asynccontextmanager
async def langgraph_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the LangGraph agent on a checkpointer that stays open for the app's life."""
    settings = get_settings()
    async with open_checkpointer(settings.LANGGRAPH_POSTGRES_URL) as checkpointer:
        app.state.langgraph_research_agent_service = LangGraphResearchAgentService(
            llm_provider=OpenAILLMProvider(get_openai_client()),
            settings=settings,
            document_search=get_search_documents_service(),
            checkpointer=checkpointer,
        )
        yield


def get_langgraph_research_agent_service(
    request: Request,
) -> LangGraphResearchAgentService:
    """The LangGraph agent built at startup, so all requests share its checkpoints."""
    return request.app.state.langgraph_research_agent_service
