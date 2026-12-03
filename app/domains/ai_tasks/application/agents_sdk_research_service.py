"""Research workflow implemented with the OpenAI Agents SDK."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional
from uuid import uuid4

from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    ModelProvider,
    OpenAIProvider,
    RunConfig,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    gen_trace_id,
    handoff,
    input_guardrail,
    output_guardrail,
)
from agents.exceptions import AgentsException
from pydantic import BaseModel, Field

from app.domains.ai_tasks.api.schemas import (
    AgentHandoffResult,
    AgentIterationResult,
    AgentsSDKResearchResponse,
    ToolExecutionResult,
)
from app.domains.ai_tasks.application.tool_runner import ToolRunner
from app.domains.ai_tasks.domain.agent import ResearchPlan
from app.domains.ai_tasks.domain.ports import ToolCall
from app.domains.ai_tasks.domain.prompts import get_prompts
from app.domains.documents.application.search_documents_service import (
    SearchDocumentsService,
)
from app.shared.config import Settings
from app.shared.exceptions import LLMServiceError

logger = logging.getLogger(__name__)

PROMPT_VERSION = "agents_sdk_research_v1"
WORKFLOW_NAME = "Agents SDK Research"


class AgentsResearchOutput(BaseModel):
    """Structured final output produced by the critic."""

    report: str = Field(..., min_length=1)
    critique: str = Field(..., min_length=1)


class DraftReport(BaseModel):
    """Writer output passed to the critic during a typed handoff."""

    report: str = Field(..., min_length=1)


@dataclass
class AgentsTraceEvent:
    """One application-visible event emitted by the SDK workflow."""

    thought: str
    tool_call: Optional[ToolExecutionResult] = None


@dataclass
class AgentsResearchContext:
    """Local dependencies and audit state shared by all specialist agents."""

    topic: str
    request_id: str
    tool_runner: ToolRunner
    plan: list[str] = field(default_factory=list)
    draft_report: str = ""
    handoffs: list[AgentHandoffResult] = field(default_factory=list)
    tool_calls: list[ToolExecutionResult] = field(default_factory=list)
    trace: list[AgentsTraceEvent] = field(default_factory=list)

    def record_handoff(self, source: str, target: str) -> None:
        self.handoffs.append(AgentHandoffResult(source=source, target=target))
        self.trace.append(AgentsTraceEvent(thought=f"Handoff: {source} → {target}"))


@input_guardrail(name="non_empty_research_topic", run_in_parallel=False)
async def research_topic_guardrail(
    context: RunContextWrapper[AgentsResearchContext],
    _: Agent[AgentsResearchContext],
    __: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:
    """Reject direct service calls that bypass the API's topic validation."""
    valid = bool(context.context.topic.strip())
    return GuardrailFunctionOutput(
        output_info={"topic_present": valid},
        tripwire_triggered=not valid,
    )


@output_guardrail(name="grounded_report_present")
async def research_output_guardrail(
    _: RunContextWrapper[AgentsResearchContext],
    __: Agent[AgentsResearchContext],
    output: AgentsResearchOutput,
) -> GuardrailFunctionOutput:
    """Require the final specialist to return a non-empty report."""
    valid = bool(output.report.strip())
    return GuardrailFunctionOutput(
        output_info={"report_present": valid},
        tripwire_triggered=not valid,
    )


@function_tool(name_override="search_docs")
async def search_docs_tool(
    context: RunContextWrapper[AgentsResearchContext],
    query: str,
    top_k: int = 3,
    filename: Optional[str] = None,
    keyword: Optional[str] = None,
    min_similarity: Optional[float] = None,
) -> str:
    """Search uploaded documents by semantic meaning.

    Args:
        context: SDK run context with the shared research state and tool runner.
        query: The concrete research question to search for.
        top_k: Number of document snippets to return, from 1 to 5.
        filename: Optional exact filename filter.
        keyword: Optional keyword that matching snippets must contain.
        min_similarity: Optional minimum similarity score from 0 to 1.
    """
    call = ToolCall(
        id=f"agents_{uuid4().hex}",
        name="search_docs",
        arguments=json.dumps(
            {
                "query": query,
                "top_k": top_k,
                "filename": filename,
                "keyword": keyword,
                "min_similarity": min_similarity,
            }
        ),
    )
    execution = await context.context.tool_runner.execute(
        call,
        request_id=context.context.request_id,
    )
    context.context.tool_calls.append(execution)
    context.context.trace.append(
        AgentsTraceEvent(
            thought=f"Searched documents for: {query}",
            tool_call=execution,
        )
    )
    return json.dumps(execution.result)


async def _planner_to_researcher(
    context: RunContextWrapper[AgentsResearchContext],
    plan: ResearchPlan,
) -> None:
    context.context.plan = plan.steps
    context.context.record_handoff("planner", "researcher")


async def _researcher_to_writer(
    context: RunContextWrapper[AgentsResearchContext],
) -> None:
    context.context.record_handoff("researcher", "writer")


async def _writer_to_critic(
    context: RunContextWrapper[AgentsResearchContext],
    draft: DraftReport,
) -> None:
    context.context.draft_report = draft.report
    context.context.record_handoff("writer", "critic")


class AgentsSDKResearchService:
    """Planner → researcher → writer → critic workflow using SDK handoffs."""

    def __init__(
        self,
        *,
        settings: Settings,
        document_search: Optional[SearchDocumentsService] = None,
        tool_runner: Optional[ToolRunner] = None,
        model_provider: Optional[ModelProvider] = None,
    ):
        self._settings = settings
        self._tool_runner = tool_runner or ToolRunner(document_search=document_search)
        self._model_provider = model_provider or OpenAIProvider(
            api_key=settings.OPENAI_API_KEY
        )
        self._starting_agent = self._build_agents()

    def _build_agents(self) -> Agent[AgentsResearchContext]:
        prompts = get_prompts()
        model = self._settings.OPENAI_MODEL

        def critic_instructions(
            context: RunContextWrapper[AgentsResearchContext],
            _: Agent[AgentsResearchContext],
        ) -> str:
            return (
                prompts["research_agent_critic_v1"].system_prompt
                + "\nReview this writer draft:\n"
                + context.context.draft_report
                + "\nReturn the best final report and a concise critique as "
                "structured output. Correct the report yourself when needed."
            )

        critic = Agent[AgentsResearchContext](
            name="Critic",
            handoff_description="Review the draft and return the final corrected report.",
            instructions=critic_instructions,
            model=model,
            model_settings=ModelSettings(
                temperature=0.0,
                max_tokens=self._settings.AGENT_CRITIC_MAX_TOKENS,
            ),
            output_type=AgentsResearchOutput,
            output_guardrails=[research_output_guardrail],
        )

        writer = Agent[AgentsResearchContext](
            name="Writer",
            handoff_description="Write a grounded report from the gathered evidence.",
            instructions=(
                prompts["research_agent_writer_v1"].system_prompt
                + "\nAfter drafting the report, you MUST call transfer_to_critic "
                "and pass the complete draft in the handoff arguments. Do not end "
                "the workflow yourself."
            ),
            model=model,
            model_settings=ModelSettings(
                temperature=self._settings.AGENT_TEMPERATURE,
                max_tokens=self._settings.AGENT_REPORT_MAX_TOKENS,
            ),
            handoffs=[
                handoff(
                    critic,
                    on_handoff=_writer_to_critic,
                    input_type=DraftReport,
                )
            ],
        )

        researcher = Agent[AgentsResearchContext](
            name="Researcher",
            handoff_description="Search uploaded documents and gather evidence.",
            instructions=(
                prompts["research_agent_v1"].system_prompt
                + "\nUse search_docs to gather grounded evidence. When research is "
                "complete, you MUST call transfer_to_writer. Do not write the final "
                "report yourself."
            ),
            model=model,
            model_settings=ModelSettings(
                temperature=self._settings.AGENT_TEMPERATURE,
            ),
            tools=[search_docs_tool],
            handoffs=[
                handoff(
                    writer,
                    on_handoff=_researcher_to_writer,
                )
            ],
        )

        planner = Agent[AgentsResearchContext](
            name="Planner",
            instructions=(
                prompts["research_agent_planner_v1"].system_prompt
                + "\nCreate the plan, then MUST call transfer_to_researcher exactly "
                "once and pass the ordered steps as the handoff arguments. Do not "
                "research or answer the topic yourself."
            ),
            model=model,
            model_settings=ModelSettings(
                temperature=0.0,
                max_tokens=self._settings.AGENT_PLAN_MAX_TOKENS,
            ),
            handoffs=[
                handoff(
                    researcher,
                    on_handoff=_planner_to_researcher,
                    input_type=ResearchPlan,
                )
            ],
            input_guardrails=[research_topic_guardrail],
        )
        self._agents = {
            "planner": planner,
            "researcher": researcher,
            "writer": writer,
            "critic": critic,
        }
        return planner

    async def run(
        self,
        topic: str,
        request_id: str,
        *,
        max_iterations: Optional[int] = None,
    ) -> AgentsSDKResearchResponse:
        """Run the multi-agent workflow and translate the SDK result to the API DTO."""
        context = AgentsResearchContext(
            topic=topic,
            request_id=request_id,
            tool_runner=self._tool_runner,
        )
        trace_id = gen_trace_id()
        run_config = RunConfig(
            model_provider=self._model_provider,
            workflow_name=WORKFLOW_NAME,
            trace_id=trace_id,
            group_id=request_id,
            tracing_disabled=not self._settings.AGENTS_SDK_TRACING_ENABLED,
            trace_include_sensitive_data=False,
        )
        research_turns = max_iterations or self._settings.AGENT_MAX_ITERATIONS

        try:
            result = await Runner.run(
                self._starting_agent,
                f"Research topic:\n{topic}",
                context=context,
                max_turns=research_turns + 3,
                run_config=run_config,
            )
        except AgentsException as exc:
            logger.warning(
                "openai_agents_research_failed request_id=%s error=%s",
                request_id,
                exc,
            )
            raise LLMServiceError(f"OpenAI Agents SDK workflow failed: {exc}") from exc

        output = result.final_output
        if not isinstance(output, AgentsResearchOutput):
            raise LLMServiceError(
                "OpenAI Agents SDK workflow returned an invalid final output."
            )

        context.trace.append(AgentsTraceEvent(thought=output.report))
        iterations = [
            AgentIterationResult(
                iteration=index,
                thought=event.thought,
                tool_calls=[event.tool_call] if event.tool_call else [],
            )
            for index, event in enumerate(context.trace, start=1)
        ]
        usage = result.context_wrapper.usage

        logger.info(
            (
                "openai_agents_research_completed request_id=%s requests=%s "
                "tokens=%s tool_calls=%s handoffs=%s trace_id=%s"
            ),
            request_id,
            usage.requests,
            usage.total_tokens,
            len(context.tool_calls),
            len(context.handoffs),
            trace_id,
        )

        return AgentsSDKResearchResponse(
            topic=topic,
            report=output.report,
            plan=context.plan,
            iterations=iterations,
            tool_calls=context.tool_calls,
            critique=output.critique,
            stop_reason="completed",
            iterations_used=usage.requests,
            model=self._settings.OPENAI_MODEL,
            tokens_used=usage.total_tokens,
            prompt_version=PROMPT_VERSION,
            handoffs=context.handoffs,
            trace_id=trace_id,
            tracing_enabled=self._settings.AGENTS_SDK_TRACING_ENABLED,
        )
