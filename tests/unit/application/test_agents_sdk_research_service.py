"""Unit tests for the OpenAI Agents SDK research workflow."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from agents import RunContextWrapper, Runner
from agents.exceptions import MaxTurnsExceeded

from app.domains.ai_tasks.api.schemas import ToolExecutionResult
from app.domains.ai_tasks.application.agents_sdk_research_service import (
    AgentsResearchContext,
    AgentsResearchOutput,
    AgentsSDKResearchService,
    DraftReport,
    _planner_to_researcher,
    _researcher_to_writer,
    _writer_to_critic,
    search_docs_tool,
)
from app.domains.ai_tasks.domain.agent import ResearchPlan
from app.shared.config import Settings
from app.shared.exceptions import LLMServiceError


def _result(output: object, *, requests: int = 5, tokens: int = 123):
    return SimpleNamespace(
        final_output=output,
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(requests=requests, total_tokens=tokens)
        ),
    )


def _service(**settings) -> AgentsSDKResearchService:
    return AgentsSDKResearchService(settings=Settings(**settings))


class TestWorkflow:
    async def test_returns_sdk_output_handoffs_usage_and_trace(self, monkeypatch):
        runner = MagicMock()

        async def run(*_, context, **__):
            wrapped = RunContextWrapper(context=context)
            await _planner_to_researcher(
                wrapped, ResearchPlan(steps=["Search retries", "Summarize"])
            )
            await _researcher_to_writer(wrapped)
            await _writer_to_critic(wrapped, DraftReport(report="Draft"))
            return _result(
                AgentsResearchOutput(
                    report="Final grounded report [1].",
                    critique="Added a citation.",
                )
            )

        runner.run = AsyncMock(side_effect=run)
        monkeypatch.setattr(Runner, "run", runner.run)
        response = await _service().run(
            "retry behavior", "req-1", max_iterations=2
        )

        assert response.report == "Final grounded report [1]."
        assert response.plan == ["Search retries", "Summarize"]
        assert response.critique == "Added a citation."
        assert response.iterations_used == 5
        assert response.tokens_used == 123
        assert response.prompt_version == "agents_sdk_research_v1"
        assert [handoff.target for handoff in response.handoffs] == [
            "researcher",
            "writer",
            "critic",
        ]
        assert response.trace_id.startswith("trace_")
        assert response.tracing_enabled is True
        assert runner.run.await_args.kwargs["max_turns"] == 5
        run_config = runner.run.await_args.kwargs["run_config"]
        assert run_config.workflow_name == "Agents SDK Research"
        assert run_config.trace_include_sensitive_data is False

    async def test_rejects_invalid_final_output(self, monkeypatch):
        runner = MagicMock()
        runner.run = AsyncMock(return_value=_result("not structured"))
        monkeypatch.setattr(Runner, "run", runner.run)

        with pytest.raises(LLMServiceError, match="invalid final output"):
            await _service().run("topic", "req-1")

    async def test_maps_sdk_failures_to_shared_llm_error(self, monkeypatch):
        runner = MagicMock()
        runner.run = AsyncMock(side_effect=MaxTurnsExceeded("too many turns"))
        monkeypatch.setattr(Runner, "run", runner.run)

        with pytest.raises(LLMServiceError, match="too many turns"):
            await _service().run("topic", "req-1")

    def test_builds_four_specialists_with_tools_and_guardrails(self):
        service = _service()
        planner = service._agents["planner"]
        researcher = service._agents["researcher"]
        writer = service._agents["writer"]
        critic = service._agents["critic"]

        assert [planner.name, researcher.name, writer.name, critic.name] == [
            "Planner",
            "Researcher",
            "Writer",
            "Critic",
        ]
        assert researcher.tools[0].name == "search_docs"
        assert planner.input_guardrails
        assert critic.output_guardrails
        assert critic.output_type is AgentsResearchOutput


class TestTools:
    async def test_search_docs_reuses_project_tool_policy_and_audit_result(self):
        tool_runner = MagicMock()
        execution = ToolExecutionResult(
            name="search_docs",
            arguments={"query": "retry"},
            result={"results": [{"text": "Use backoff."}]},
            tool_call_id="call-1",
            risk="read_only",
            status="executed",
        )
        tool_runner.execute = AsyncMock(return_value=execution)
        context = AgentsResearchContext(
            topic="retries",
            request_id="req-1",
            tool_runner=tool_runner,
        )

        result = await search_docs_tool.__wrapped__(
            RunContextWrapper(context=context),
            query="retry",
            top_k=2,
        )

        assert "Use backoff." in result
        assert context.tool_calls == [execution]
        assert context.trace[0].tool_call is execution
        tool_runner.execute.assert_awaited_once()
