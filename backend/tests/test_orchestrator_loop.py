"""The mission Orchestrator loop end-to-end over ``scenarios/simple`` with the
fake model and the fake call provider: spec → strategies → swarm → research →
gaps → call plan → (stop for authorization) → call → evidence → replan →
second call round driven by prior evidence → optimizer → critic FAIL → replan
→ optimizer → critic PASS → PLAN_OPTIONS_READY."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from callswarm.api.app import create_app
from callswarm.calls.fake import FakeCallProvider, FakeScript
from callswarm.config.settings import Settings
from callswarm.llm import FakeLLMProvider
from callswarm.models import (
    ActivityEventType,
    AuthorityPolicy,
    CallBudget,
    GapStatus,
    HardConstraint,
    Mission,
    MissionSpec,
    MissionStatus,
    ReplanAction,
    ScheduledJobType,
    SoftPreference,
)
from callswarm.models.mission import ConstraintOperator
from callswarm.optimizer import EVALUATED_BEST_WORDING
from callswarm.orchestrator.loop import USER_NEEDED_STATES
from callswarm.persistence import (
    ActivityEventRepository,
    AgentSpecRepository,
    CallIntentRepository,
    CallRunRepository,
    CandidateEntityRepository,
    Database,
    EvidenceClaimRepository,
    InformationGapRepository,
    MissionRepository,
    MissionTransitionRepository,
    PlanOptionRepository,
    ReplanDecisionRepository,
    ScheduledJobRepository,
)

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"
FIXTURE_PHONE = "+15550100001"  # the placeholder number in scenarios/simple/research.json

AGENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "finding": {"type": "string"},
        "status": {"type": "string", "enum": ["done", "unknown"]},
    },
    "required": ["finding", "status"],
    "additionalProperties": False,
}

STRATEGIES = {
    "strategies": [
        {
            "title": "Direct booking",
            "description": "One provider covers the whole need.",
            "objective_axis": "cost",
            "assumptions": ["one provider covers the need"],
            "required_information": ["service provider listing"],
            "expected_dependencies": ["service provider"],
        },
        {
            "title": "Split across two providers",
            "description": "Two smaller providers combined.",
            "objective_axis": "capacity",
            "assumptions": ["two smaller providers combined"],
            "required_information": [],
            "expected_dependencies": ["service provider"],
        },
        {
            "title": "Premium provider",
            "description": "Pay more for reliability.",
            "objective_axis": "reliability",
            "assumptions": ["pay more for reliability"],
            "required_information": [],
            "expected_dependencies": ["service provider"],
        },
    ]
}

SWARM = {
    "agents": [
        {
            "name": "Provider Analyst",
            "role": "comparison analyst",
            "objective": "compare the researched providers on capacity and price",
            "why_needed": "the mission needs a like-for-like comparison",
            "owns": "comparison of providers",
            "allowed_tools": ["evidence.read"],
            "expected_output_schema": AGENT_SCHEMA,
            "strategy_title": "Direct booking",
        }
    ]
}

AGENT_TURN = {
    "summary": "Compared the researched providers.",
    "tool_calls": [],
    "output": {"finding": "two providers meet the capacity requirement", "status": "done"},
}


def entity(
    index: int,
    name: str,
    attributes: dict[str, Any],
    phone: str | None = None,
    website: str | None = None,
) -> dict[str, Any]:
    return {
        "source_index": index,
        "kind": "service provider",
        "display_name": name,
        "attributes": attributes,
        "phone": phone,
        "website": website,
        "extracted_claims": [
            {"predicate": k, "value": v, "quote": ""} for k, v in attributes.items()
        ],
    }


# The fixture search for "service provider listing" returns, in order:
# Northwind listing, Eastgate, Southbank, Westfield, Northwind review.
NORMALIZATION = {
    "entities": [
        entity(
            0,
            "Northwind Services",
            {
                "capacity": 80,
                "price_per_unit": 120,
                "currency": "USD",
                "service_area": "north district",
            },
            phone=FIXTURE_PHONE,
        ),
        entity(
            1,
            "Eastgate Provider Co",
            {"capacity": 150, "price_per_unit": 95, "currency": "USD", "weekend_available": True},
            phone="555-0100-002 ext 4",
        ),
        entity(2, "Southbank Provider Group", {"service_area": "south district"}),
        entity(
            3,
            "Westfield Provider Ltd",
            {"capacity": 40, "price_per_unit": 60, "currency": "USD", "weekend_available": False},
            phone="+15550100004",
        ),
        entity(
            4,
            "Northwind Services",
            {"price_per_unit": 135, "capacity": 80, "currency": "USD"},
            website="https://example.test/northwind",
        ),
    ]
}


def intent_proposal(purpose: str, pattern: str = "one_shot") -> dict[str, Any]:
    return {
        "purpose": purpose,
        "call_goal": (
            "You are an AI assistant calling on behalf of a customer. Ask about weekend "
            "availability and the current price per unit, then thank them."
        ),
        "expected_decision_impact": "decides whether this provider is shortlisted",
        "call_pattern": pattern,
        "factors": {
            "mission_impact": 0.9,
            "uncertainty": 0.8,
            "time_sensitivity": 0.5,
            "expected_value": 0.8,
            "strategy_change_potential": 0.6,
            "evidence_importance": 0.8,
            "redundancy": 0.1,
            "call_cost": 0.2,
        },
    }


SCHEMA_PROPOSAL = {
    "fields": [
        {
            "name": "weekend_available",
            "kind": "enum",
            "enum_values": ["yes", "no", "unknown"],
            "description": "Whether weekend service is available",
            "required": True,
        },
        {
            "name": "quoted_price_status",
            "kind": "enum",
            "enum_values": ["quoted", "refused", "unknown"],
            "description": "Whether a price was given",
            "required": True,
        },
        {
            "name": "quoted_price",
            "kind": "number",
            "description": "The price per unit quoted, if given",
            "required": False,
        },
        {
            "name": "remark",
            "kind": "string",
            "description": "What the other party actually said",
            "required": False,
        },
    ]
}

CLEAN_CRITIC = {"would_call_help": "no", "gap_ids": [], "goal_solved": "yes", "missing": []}


@pytest.fixture
async def loop_app(settings: Settings, fake_llm: FakeLLMProvider) -> AsyncIterator[FastAPI]:
    configured = settings.model_copy(update={"research_fixture_dir": str(SCENARIOS)})
    application = create_app(configured, llm_provider=fake_llm)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def client(loop_app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=loop_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as http:
        yield http


@pytest.fixture
async def mission(loop_app: FastAPI) -> Mission:
    database: Database = loop_app.state.database
    mission = Mission(
        user_goal="Choose a service provider for 60 units, weekends preferred",
        status=MissionStatus.MISSION_SPEC_READY,
        authority_policy=AuthorityPolicy(
            calls_allowed=True, max_call_count=3, negotiation_allowed=True
        ),
        call_budget=CallBudget(max_calls=3),
    )
    mission.spec = MissionSpec(
        mission_id=mission.id,
        summary="select a service provider that can handle 60 units",
        objectives=["select a service provider with enough capacity"],
        hard_constraints=[HardConstraint(key="capacity", operator=ConstraintOperator.GE, value=50)],
        soft_preferences=[
            SoftPreference(key="weekend_available", direction="maximize", weight=1.0)
        ],
        priority_weights={"capacity": 1.0},
    )
    async with database.session() as session:
        return await MissionRepository(session).add(mission)


async def status_of(database: Database, mission_id: str) -> MissionStatus:
    async with database.session() as session:
        mission = await MissionRepository(session).get(mission_id)
    assert mission is not None
    return mission.status


async def approve_all(client: AsyncClient, mission_id: str) -> int:
    response = await client.get(f"/api/missions/{mission_id}/approvals")
    pending = [a for a in response.json() if a["status"] == "PENDING"]
    for approval in pending:
        decided = await client.post(
            f"/api/missions/{mission_id}/approvals/{approval['id']}/decision",
            json={"decision": "APPROVED", "decided_by": "tester"},
        )
        assert decided.status_code == 200, decided.text
    return len(pending)


async def test_loop_end_to_end_over_the_simple_scenario(
    loop_app: FastAPI, client: AsyncClient, fake_llm: FakeLLMProvider, mission: Mission
) -> None:
    database: Database = loop_app.state.database
    provider: FakeCallProvider = loop_app.state.call_provider

    # --- phase 1: spec → strategies → swarm → research → gaps → call plan → authorization ---
    fake_llm.enqueue(STRATEGIES, SWARM, AGENT_TURN, NORMALIZATION)
    fake_llm.enqueue(intent_proposal("confirm weekend availability and price"), SCHEMA_PROPOSAL)
    run = await client.post(f"/api/missions/{mission.id}/run")
    assert run.status_code == 200, run.text
    assert run.json()["status"] == "CALL_AUTHORIZATION_PENDING"
    assert run.json()["stopped_because"].startswith("user needed")
    assert fake_llm.remaining == 0

    async with database.session() as session:
        agents = await AgentSpecRepository(session).list_by_mission(mission.id)
        candidates = await CandidateEntityRepository(session).list_by_mission(mission.id)
        intents = await CallIntentRepository(session).list_by_mission(mission.id)
        gaps = await InformationGapRepository(session).list_by_mission(mission.id)
        jobs = await ScheduledJobRepository(session).list_by_mission(mission.id)
    assert [a.name for a in agents] == ["Provider Analyst"]
    assert agents[0].state.value == "COMPLETE"
    by_name = {c.display_name: c for c in candidates}
    assert by_name["Westfield Provider Ltd"].passed_hard_constraints is False
    northwind = by_name["Northwind Services"]
    assert northwind.passed_hard_constraints is True
    assert len(intents) == 1 and intents[0].recipients[0].entity_id == northwind.id
    assert intents[0].authorization_state.value == "PENDING"
    assert [j.job_type for j in jobs] == [ScheduledJobType.APPROVAL_EXPIRY.value]
    # Advancing while the user is needed does not skip authorization.
    assert (await client.post(f"/api/missions/{mission.id}/advance")).json()["status"] == (
        "CALL_AUTHORIZATION_PENDING"
    )
    listing_gap = next(
        g
        for g in gaps
        if g.entity_id == northwind.id and g.attribute_key == "service_provider_listing"
    )
    weekend_gap = next(
        g for g in gaps if g.entity_id == northwind.id and g.attribute_key == "weekend_available"
    )
    assert weekend_gap.status is GapStatus.OPEN

    # --- phase 2: approve → first call → evidence → replan opens a second round ---------
    provider.script(
        FakeScript(
            structured_result={
                "weekend_available": "yes",
                "quoted_price_status": "quoted",
                "quoted_price": 110,
                "contact_again": "unknown",
            },
            summary="Weekend service available; 110 per unit quoted.",
        ),
        intent_id=intents[0].id,
    )
    assert await approve_all(client, mission.id) == 1
    assert await status_of(database, mission.id) is MissionStatus.CALL_AUTHORIZED
    fake_llm.enqueue(
        {
            "action": "CALL_ROUND",
            "rationale": "One open question on the leading provider is worth a second call.",
            "gap_ids": [listing_gap.id],
        },
        intent_proposal("negotiate the quoted price", pattern="negotiation"),
        SCHEMA_PROPOSAL,
    )
    run = await client.post(f"/api/missions/{mission.id}/run")
    assert run.json()["status"] == "CALL_AUTHORIZATION_PENDING", run.json()
    assert fake_llm.remaining == 0

    async with database.session() as session:
        runs = await CallRunRepository(session).list_by_mission(mission.id)
        intents = await CallIntentRepository(session).list_by_mission(mission.id)
        decisions = await ReplanDecisionRepository(session).list_by_mission(mission.id)
        gaps = await InformationGapRepository(session).list_by_mission(mission.id)
        mission_row = await MissionRepository(session).get(mission.id)
    assert len(runs) == 1 and runs[0].is_simulated
    assert mission_row is not None and mission_row.call_budget.calls_used == 1
    assert [d.action for d in decisions] == [ReplanAction.CALL_ROUND]
    # The first call answered the weekend question: its gap is resolved, not re-asked.
    assert next(g for g in gaps if g.id == weekend_gap.id).status is GapStatus.RESOLVED
    second = next(i for i in intents if i.id != runs[0].call_intent_id)
    assert second.call_pattern.value == "NEGOTIATION_ROUND"
    assert second.information_gaps == [listing_gap.id]

    # --- phase 3: approve → negotiation call carries the prior quote → optimizer → critic ---
    assert await approve_all(client, mission.id) == 1
    provider.script(
        FakeScript(
            structured_result={
                "weekend_available": "yes",
                "quoted_price_status": "quoted",
                "quoted_price": 110,
                "counter_offer_status": "unchanged",
                "contact_again": "unknown",
            },
            summary="Price unchanged at 110 per unit.",
        ),
        intent_id=second.id,
    )
    fake_llm.enqueue(
        {"action": "PROCEED_TO_OPTIMIZATION", "rationale": "Enough evidence to build options."},
        {"assessments": []},
        # Seeded critic FAIL: the model says one more call would help on an open gap.
        {
            "would_call_help": "yes",
            "gap_ids": [listing_gap.id],
            "goal_solved": "yes",
            "missing": [],
        },
        {"action": "PROCEED_TO_OPTIMIZATION", "rationale": "Nothing further to gain."},
        {"assessments": []},
        CLEAN_CRITIC,
    )
    run = await client.post(f"/api/missions/{mission.id}/run")
    assert run.json()["status"] == "PLAN_OPTIONS_READY", run.json()
    assert fake_llm.remaining == 0

    async with database.session() as session:
        history = await MissionTransitionRepository(session).list_by_mission(mission.id)
        runs = await CallRunRepository(session).list_by_mission(mission.id)
        options = [
            o
            for o in await PlanOptionRepository(session).list_by_mission(mission.id)
            if not o.stale
        ]
        claims = await EvidenceClaimRepository(session).list_by_mission(mission.id)
        events = await ActivityEventRepository(session).list_by_mission(mission.id)
        second_intent = await CallIntentRepository(session).get(second.id)
        decisions = await ReplanDecisionRepository(session).list_by_mission(mission.id)
    visited = [t.to_status for t in history]
    assert visited.count(MissionStatus.CALL_AUTHORIZATION_PENDING) == 2
    assert visited.count(MissionStatus.CALL_AUTHORIZED) == 2
    assert visited.count(MissionStatus.REVIEW_FAILED) == 1
    assert visited.count(MissionStatus.REVIEW_PASSED) == 1
    assert visited[-1] is MissionStatus.PLAN_OPTIONS_READY
    # No authorization was ever skipped: every CALL_AUTHORIZED follows CALL_AUTHORIZATION_PENDING.
    for index, status in enumerate(visited):
        if status is MissionStatus.CALL_AUTHORIZED:
            assert visited[index - 1] is MissionStatus.CALL_AUTHORIZATION_PENDING
    assert len(runs) == 2
    # The second call was driven by the first call's evidence (negotiation context).
    assert second_intent is not None and "110" in second_intent.call_goal
    assert [d.action for d in decisions] == [
        ReplanAction.CALL_ROUND,
        ReplanAction.PROCEED_TO_OPTIMIZATION,
        ReplanAction.PROCEED_TO_OPTIMIZATION,
    ]
    assert decisions[2].trigger.value == "CRITIC_FAIL"
    # The negotiation round re-quoted the same recipient: the earlier statement
    # is superseded (kept, STALE) and the later one stands alone. The same
    # recipient twice is one source, never multi-source corroboration.
    quoted = sorted(
        (c for c in claims if c.predicate == "quoted_price" and c.entity_id == northwind.id),
        key=lambda c: (c.timestamp, c.id),
    )
    assert len(quoted) == 2
    assert quoted[0].evidence_status.value == "STALE"
    assert quoted[0].superseded_by == quoted[1].id
    assert quoted[1].evidence_status.value == "PHONE_SUPPORTED"

    # Options: distinct, every figure traced, simulated/fixture lineage flagged.
    assert 2 <= len(options) <= 3
    assert len({tuple(sorted(c.entity_id or "" for c in o.components)) for o in options}) == len(
        options
    )
    known = {c.id for c in claims}
    for option in options:
        assert option.hard_constraints_passed
        assert option.constraint_keys == ["capacity"]
        assert option.contains_simulated_or_fixture
        assert EVALUATED_BEST_WORDING in option.evidence_summary
        for component in option.components:
            if component.cost is not None:
                assert component.claim_ids and set(component.claim_ids) <= known
    northwind_option = next(
        o for o in options if any(c.entity_id == northwind.id for c in o.components)
    )
    assert northwind_option.total_cost == 110  # the corroborated phone quote, not the web figures

    # The plan endpoint carries the options and the passing verdict.
    plan = await client.get(f"/api/missions/{mission.id}/plan")
    assert plan.status_code == 200
    body = plan.json()
    assert body["status"] == "PLAN_OPTIONS_READY"
    assert {o["id"] for o in body["options"]} == {o.id for o in options}
    assert body["critic_verdict"]["verdict"] == "PASS"
    assert body["wording"] == EVALUATED_BEST_WORDING

    # Every step left a concise mission-feed event; no raw number leaked anywhere.
    summaries = [e.summary for e in events]
    assert any(s.startswith("Orchestrator: generating solution strategies") for s in summaries)
    assert any(s.startswith("Orchestrator: research pass") for s in summaries)
    assert any("await your authorization" in s for s in summaries)
    assert any(s.startswith("Orchestrator: call round complete") for s in summaries)
    assert any(s.startswith("Critic FAIL") for s in summaries)
    assert any(s.startswith("Critic PASS") for s in summaries)
    assert any(e.event_type is ActivityEventType.OPTIMIZER_UPDATE for e in events)
    assert not any(FIXTURE_PHONE in e.summary or FIXTURE_PHONE in str(e.payload) for e in events)
    # Running again while options are ready is a no-op that stops immediately.
    again = await client.post(f"/api/missions/{mission.id}/run")
    assert again.json()["steps"] == 0 and again.json()["status"] == "PLAN_OPTIONS_READY"


async def test_blocked_stops_the_loop_with_a_plain_reason(
    loop_app: FastAPI, client: AsyncClient, mission: Mission
) -> None:
    # Nothing scripted: the Strategy Architect's model call fails.
    run = await client.post(f"/api/missions/{mission.id}/run")
    assert run.status_code == 200
    assert run.json()["status"] == "BLOCKED"
    assert run.json()["stopped_because"] == "terminal state BLOCKED"
    database: Database = loop_app.state.database
    async with database.session() as session:
        stored = await MissionRepository(session).get(mission.id)
        history = await MissionTransitionRepository(session).list_by_mission(mission.id)
    assert stored is not None and stored.blocker is not None
    assert stored.blocker.startswith("step from MISSION_SPEC_READY failed: FakeLLMExhausted")
    assert [t.to_status for t in history][-2:] == [
        MissionStatus.STRATEGY_DISCOVERY_RUNNING,
        MissionStatus.BLOCKED,
    ]
    # A blocked mission does not advance.
    assert (await client.post(f"/api/missions/{mission.id}/advance")).json()["status"] == "BLOCKED"


async def test_max_steps_bounds_a_run(
    client: AsyncClient, fake_llm: FakeLLMProvider, mission: Mission
) -> None:
    fake_llm.enqueue(STRATEGIES, SWARM)
    run = await client.post(f"/api/missions/{mission.id}/run", json={"max_steps": 1})
    assert run.json() == {
        "mission_id": mission.id,
        "status": "STRATEGY_SET_READY",
        "steps": 1,
        "stopped_because": "max_steps reached",
    }
    # One more explicit step.
    step = await client.post(f"/api/missions/{mission.id}/advance")
    assert step.json()["status"] == "SWARM_READY"
    assert fake_llm.remaining == 0


async def test_requested_max_steps_is_clamped_to_the_configured_ceiling(
    settings: Settings, fake_llm: FakeLLMProvider
) -> None:
    configured = settings.model_copy(
        update={"research_fixture_dir": str(SCENARIOS), "orchestrator_max_steps": 2}
    )
    application = create_app(configured, llm_provider=fake_llm)
    async with application.router.lifespan_context(application):
        database: Database = application.state.database
        mission = Mission(
            user_goal="Choose a service provider for 60 units",
            status=MissionStatus.MISSION_SPEC_READY,
            authority_policy=AuthorityPolicy(calls_allowed=True, max_call_count=3),
            call_budget=CallBudget(max_calls=3),
        )
        mission.spec = MissionSpec(
            mission_id=mission.id,
            summary="select a service provider that can handle 60 units",
            objectives=["select a service provider with enough capacity"],
        )
        async with database.session() as session:
            await MissionRepository(session).add(mission)
        fake_llm.enqueue(STRATEGIES, SWARM)
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://testserver") as http:
            run = await http.post(f"/api/missions/{mission.id}/run", json={"max_steps": 50})
    assert run.status_code == 200, run.text
    assert run.json()["steps"] == 2 and run.json()["stopped_because"] == "max_steps reached"
    assert run.json()["status"] == "SWARM_READY"


async def test_intake_states_are_not_advanced_by_the_loop(
    loop_app: FastAPI, client: AsyncClient
) -> None:
    database: Database = loop_app.state.database
    async with database.session() as session:
        created = await MissionRepository(session).add(Mission(user_goal="fresh"))
    assert (await client.post(f"/api/missions/{created.id}/advance")).status_code == 409
    assert (await client.post(f"/api/missions/{created.id}/run")).status_code == 409
    assert (await client.post("/api/missions/missing/advance")).status_code == 404
    assert (await client.get("/api/missions/missing/plan")).status_code == 404
    assert MissionStatus.CALL_AUTHORIZATION_PENDING in USER_NEEDED_STATES
