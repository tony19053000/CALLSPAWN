"""CS-044: the Critic — seeded flaws are caught per check class; a clean plan passes."""

from __future__ import annotations

from typing import Any

import pytest

from callswarm.agents.critic import (
    CHECK_CALL_BUDGET,
    CHECK_CALL_RESULT_MISUSE,
    CHECK_CALL_WOULD_HELP,
    CHECK_CONTRADICTORY_EVIDENCE,
    CHECK_GOAL_COVERAGE,
    CHECK_GOAL_SOLVED,
    CHECK_HARD_CONSTRAINTS,
    CHECK_PRICE_INCONSISTENCY,
    CHECK_SELECTION_BIAS,
    CHECK_SIMULATED_UNFLAGGED,
    CHECK_STALE_CLAIM,
    CHECK_UNRESOLVED_UNKNOWN,
    CHECK_UNSUPPORTED_FIGURE,
    Critic,
    CriticVerdict,
)
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.llm import FakeLLMProvider
from callswarm.models import (
    ActivityEventType,
    AuthorityPolicy,
    CallBudget,
    CallRun,
    CallStatus,
    CandidateEntity,
    ContactInfo,
    EvidenceClaim,
    EvidenceStatus,
    HardConstraint,
    Importance,
    InformationGap,
    Mission,
    MissionSpec,
    PlanComponent,
    PlanOption,
    ReplanAction,
    SourceType,
)
from callswarm.models.mission import ConstraintOperator
from callswarm.optimizer import EVALUATED_BEST_WORDING
from callswarm.persistence import (
    ActivityEventRepository,
    CallRunRepository,
    CandidateEntityRepository,
    Database,
    MissionRepository,
)
from callswarm.research.gaps import GapReport
from tests.conftest import TEST_PHONE

PRIMARY = "primary service"
CLEAN_MODEL = {"would_call_help": "no", "gap_ids": [], "goal_solved": "yes", "missing": []}


@pytest.fixture
async def world(database: Database) -> dict[str, Any]:
    """A mission allowing two calls, one shortlisted candidate with a phone,
    one price claim, and a clean option built on it."""
    async with database.session() as session:
        mission = await MissionRepository(session).add(
            Mission(
                user_goal="select a primary service",
                authority_policy=AuthorityPolicy(calls_allowed=True, max_call_count=2),
                call_budget=CallBudget(max_calls=2, calls_used=1),
            )
        )
        spec = MissionSpec(
            mission_id=mission.id,
            objectives=["select a primary service"],
            hard_constraints=[
                HardConstraint(key="capacity", operator=ConstraintOperator.GE, value=50)
            ],
        )
        mission = await MissionRepository(session).update(mission.model_copy(update={"spec": spec}))
        alpha = await CandidateEntityRepository(session).add(
            CandidateEntity(
                mission_id=mission.id,
                kind=PRIMARY,
                display_name="Alpha Co",
                attributes={"capacity": 100},
                contact=ContactInfo(phone_e164=TEST_PHONE, region="SG"),
                passed_hard_constraints=True,
            )
        )
    price = EvidenceClaim(
        mission_id=mission.id,
        subject="Alpha Co",
        predicate="price",
        value=900,
        source_type=SourceType.WEB,
        source_reference="artifact:1",
        evidence_status=EvidenceStatus.WEB_SUPPORTED,
        entity_id=alpha.id,
    )
    capacity = price.model_copy(update={"id": "cap-1", "predicate": "capacity", "value": 100})
    option = PlanOption(
        mission_id=mission.id,
        name="Lowest Cost",
        components=[
            PlanComponent(
                name="primary service",
                entity_id=alpha.id,
                cost=900,
                source_types=[SourceType.WEB],
                claim_ids=[price.id],
            )
        ],
        total_cost=900,
        hard_constraints_passed=True,
        evidence_summary=f"{EVALUATED_BEST_WORDING}; primary service = 900 [{price.id}]",
        constraint_keys=["capacity"],
    )
    return {
        "mission": mission,
        "alpha": alpha,
        "price": price,
        "capacity": capacity,
        "option": option,
    }


@pytest.fixture
def critic(
    database: Database, emitter: ActivityEventEmitter, fake_llm: FakeLLMProvider, settings: Settings
) -> Critic:
    return Critic(database, emitter, fake_llm, settings)


async def review(
    critic: Critic,
    world: dict[str, Any],
    *,
    option: PlanOption | None = None,
    claims: list[EvidenceClaim] | None = None,
    gaps: list[InformationGap] | None = None,
    budget: CallBudget | None = None,
    mission: Mission | None = None,
) -> CriticVerdict:
    m = mission or world["mission"]
    return await critic.review(
        m,
        [option or world["option"]],
        claims if claims is not None else [world["price"], world["capacity"]],
        budget or m.call_budget,
        GapReport(gaps=gaps or []),
    )


def checks(verdict: CriticVerdict) -> set[str]:
    return {f.check for f in verdict.findings}


def gap(world: dict[str, Any], **overrides: Any) -> InformationGap:
    base: dict[str, Any] = {
        "mission_id": world["mission"].id,
        "question": "What is 'delivery_window' for Alpha Co?",
        "affected_decision": "hard constraint: delivery_window",
        "importance": Importance.HIGH,
        "possible_resolution_methods": ["web", "call", "user"],
        "entity_id": world["alpha"].id,
    }
    return InformationGap(**{**base, **overrides})


# --- clean plan ---------------------------------------------------------------------------


async def test_clean_plan_passes_without_invented_objections(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider, database: Database
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    verdict = await review(critic, world)
    assert verdict.verdict == "PASS"
    assert verdict.findings == []
    assert verdict.suggested_action is None
    assert verdict.reviewed_option_ids == [world["option"].id]
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(world["mission"].id)
    result = [e for e in events if e.event_type is ActivityEventType.REVIEW_RESULT]
    assert result and result[-1].payload["verdict"]["verdict"] == "PASS"


async def test_clean_plan_passes_even_without_the_model(
    critic: Critic, world: dict[str, Any]
) -> None:
    verdict = await review(critic, world)  # nothing enqueued: the model call fails
    assert verdict.verdict == "PASS" and verdict.findings == []


# --- seeded flaws, one per check class -------------------------------------------------------


async def test_hard_constraint_is_recomputed_not_trusted(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    small = world["capacity"].model_copy(update={"value": 40})
    verdict = await review(critic, world, claims=[world["price"], small])
    assert verdict.verdict == "FAIL" and CHECK_HARD_CONSTRAINTS in checks(verdict)
    assert verdict.suggested_action is ReplanAction.RESEARCH_PASS


async def test_unsupported_figure(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    option = world["option"].model_copy(deep=True)
    option.components[0].claim_ids = []
    verdict = await review(critic, world, option=option)
    assert CHECK_UNSUPPORTED_FIGURE in checks(verdict) and verdict.verdict == "FAIL"
    # A claim id that does not exist is equally unsupported.
    option.components[0].claim_ids = ["ghost"]
    assert CHECK_UNSUPPORTED_FIGURE in checks(await review(critic, world, option=option))


async def test_price_inconsistencies(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL, CLEAN_MODEL)
    option = world["option"].model_copy(deep=True)
    option.components[0].cost = 850  # the cited claim says 900
    verdict = await review(critic, world, option=option)
    assert CHECK_PRICE_INCONSISTENCY in checks(verdict) and verdict.verdict == "FAIL"
    option = world["option"].model_copy(update={"total_cost": 1200})
    verdict = await review(critic, world, option=option)
    assert any(
        f.check == CHECK_PRICE_INCONSISTENCY and f.severity == "high" for f in verdict.findings
    )


async def test_unresolved_high_impact_unknown(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL, CLEAN_MODEL, CLEAN_MODEL)
    verdict = await review(critic, world, gaps=[gap(world)])
    assert verdict.verdict == "FAIL" and CHECK_UNRESOLVED_UNKNOWN in checks(verdict)
    assert verdict.suggested_action is ReplanAction.CALL_ROUND
    # Medium/low gaps are not high impact.
    verdict = await review(critic, world, gaps=[gap(world, importance=Importance.MEDIUM)])
    assert verdict.verdict == "PASS"
    # With no call path left the unknown is advisory: it is carried, not blocking.
    exhausted = world["mission"].model_copy(
        update={"call_budget": CallBudget(max_calls=2, calls_used=2)}
    )
    verdict = await review(critic, world, gaps=[gap(world)], mission=exhausted)
    assert verdict.verdict == "PASS"
    assert [f.severity for f in verdict.findings if f.check == CHECK_UNRESOLVED_UNKNOWN] == ["low"]


async def test_contradictory_evidence(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    conflicted = world["price"].model_copy(update={"evidence_status": EvidenceStatus.CONFLICTED})
    verdict = await review(critic, world, claims=[conflicted, world["capacity"]])
    assert verdict.verdict == "FAIL"
    finding = next(f for f in verdict.findings if f.check == CHECK_CONTRADICTORY_EVIDENCE)
    assert finding.claim_ids == [conflicted.id] and finding.severity == "medium"


async def test_stale_claim_used(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    stale = world["price"].model_copy(update={"evidence_status": EvidenceStatus.STALE})
    verdict = await review(critic, world, claims=[stale, world["capacity"]])
    assert verdict.verdict == "FAIL" and CHECK_STALE_CLAIM in checks(verdict)


async def test_call_result_misuse(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL, CLEAN_MODEL)
    phone = world["price"].model_copy(
        update={
            "evidence_status": EvidenceStatus.PHONE_SUPPORTED,
            "source_type": SourceType.PHONE,
            "source_reference": "call_run:1",
        }
    )
    option = world["option"].model_copy(deep=True)
    option.components[0].notes = "price verified by phone"
    option.components[0].source_types = [SourceType.PHONE]
    verdict = await review(critic, world, option=option, claims=[phone, world["capacity"]])
    assert verdict.verdict == "FAIL" and CHECK_CALL_RESULT_MISUSE in checks(verdict)
    # The same claim worded honestly passes.
    option.components[0].notes = "price as stated on the call"
    verdict = await review(critic, world, option=option, claims=[phone, world["capacity"]])
    assert verdict.verdict == "PASS"


async def test_call_budget_respected(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider, database: Database
) -> None:
    fake_llm.enqueue(CLEAN_MODEL, CLEAN_MODEL)
    over = CallBudget(max_calls=2, calls_used=3)
    verdict = await review(critic, world, budget=over)
    assert verdict.verdict == "FAIL" and CHECK_CALL_BUDGET in checks(verdict)
    # Executed runs above the effective cap are caught even when the counter looks fine.
    async with database.session() as session:
        for _ in range(3):
            await CallRunRepository(session).add(
                CallRun(
                    mission_id=world["mission"].id,
                    call_intent_id="intent",
                    status=CallStatus.COMPLETED,
                    is_simulated=True,
                )
            )
    verdict = await review(critic, world)
    assert CHECK_CALL_BUDGET in checks(verdict)


async def test_candidate_selection_bias(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider, database: Database
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    async with database.session() as session:
        await CandidateEntityRepository(session).update(
            world["alpha"].model_copy(update={"passed_hard_constraints": False})
        )
    verdict = await review(critic, world)
    assert verdict.verdict == "FAIL" and CHECK_SELECTION_BIAS in checks(verdict)


async def test_simulated_lineage_unflagged(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL, CLEAN_MODEL)
    simulated = world["price"].model_copy(update={"source_type": SourceType.SIMULATED})
    verdict = await review(critic, world, claims=[simulated, world["capacity"]])
    assert verdict.verdict == "FAIL" and CHECK_SIMULATED_UNFLAGGED in checks(verdict)
    flagged = world["option"].model_copy(deep=True)
    flagged.components[0].source_types = [SourceType.SIMULATED]
    verdict = await review(critic, world, option=flagged, claims=[simulated, world["capacity"]])
    assert verdict.verdict == "PASS"


async def test_goal_coverage(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider, database: Database
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    async with database.session() as session:
        other = await CandidateEntityRepository(session).add(
            CandidateEntity(mission_id=world["mission"].id, kind="add on", display_name="X")
        )
    option = world["option"].model_copy(
        update={
            "components": [
                PlanComponent(name="add on", entity_id=other.id, cost=None, claim_ids=[])
            ],
            "total_cost": None,
        }
    )
    verdict = await review(critic, world, option=option)
    assert verdict.verdict == "FAIL" and CHECK_GOAL_COVERAGE in checks(verdict)


async def test_no_options_fails(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    verdict = await critic.review(
        world["mission"], [], [world["price"]], world["mission"].call_budget, GapReport()
    )
    assert verdict.verdict == "FAIL" and CHECK_GOAL_COVERAGE in checks(verdict)


# --- the bounded model call --------------------------------------------------------------


async def test_model_says_a_call_would_help_only_with_valid_gap_ids(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    open_gap = gap(world, importance=Importance.MEDIUM)
    fake_llm.enqueue(
        {"would_call_help": "yes", "gap_ids": ["nonexistent"], "goal_solved": "yes", "missing": []},
        {"would_call_help": "yes", "gap_ids": [open_gap.id], "goal_solved": "yes", "missing": []},
        {"would_call_help": "yes", "gap_ids": [open_gap.id], "goal_solved": "yes", "missing": []},
    )
    assert (await review(critic, world, gaps=[open_gap])).verdict == "PASS"
    verdict = await review(critic, world, gaps=[open_gap])
    assert verdict.verdict == "FAIL" and CHECK_CALL_WOULD_HELP in checks(verdict)
    assert verdict.suggested_action is ReplanAction.CALL_ROUND
    # Without budget the same opinion cannot fail the plan.
    exhausted = world["mission"].model_copy(
        update={"call_budget": CallBudget(max_calls=2, calls_used=2)}
    )
    assert (await review(critic, world, gaps=[open_gap], mission=exhausted)).verdict == "PASS"


async def test_model_goal_solved_no_and_partial(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(
        {
            "would_call_help": "no",
            "gap_ids": [],
            "goal_solved": "no",
            "missing": ["a second component"],
        },
        {"would_call_help": "no", "gap_ids": [], "goal_solved": "partial", "missing": ["detail"]},
    )
    verdict = await review(critic, world)
    assert verdict.verdict == "FAIL"
    finding = next(f for f in verdict.findings if f.check == CHECK_GOAL_SOLVED)
    assert finding.severity == "high" and "a second component" in finding.detail
    verdict = await review(critic, world)
    assert verdict.verdict == "PASS"
    assert [f.severity for f in verdict.findings] == ["low"]


async def test_model_inputs_carry_no_option_ids_or_numbers_from_the_model(
    critic: Critic, world: dict[str, Any], fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue(CLEAN_MODEL)
    await review(critic, world)
    call = fake_llm.calls[-1]
    assert call.schema_name == "CriticAssessment"
    assert set(call.inputs) == {"mission", "options", "open_gaps"}
