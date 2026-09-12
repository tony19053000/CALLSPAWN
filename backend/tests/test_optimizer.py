"""CS-043: the global optimizer — complete plans, evidence-only figures, code-enforced
constraints."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.llm import FakeLLMProvider
from callswarm.models import (
    CandidateEntity,
    EvidenceClaim,
    EvidenceStatus,
    HardConstraint,
    Mission,
    MissionSpec,
    PlanComponent,
    PlanOption,
    SoftPreference,
    SourceType,
    StrategyCandidate,
)
from callswarm.models.mission import ConstraintOperator
from callswarm.optimizer import (
    EVALUATED_BEST_WORDING,
    OPTION_NAMES,
    Optimizer,
    assemble,
    check_hard_constraints,
    component_keys,
    cost_figure,
    effective_total,
    resolve_locks,
    select_options,
)
from callswarm.optimizer.engine import evaluate
from callswarm.persistence import (
    ActivityEventRepository,
    Database,
    MissionRepository,
    PlanOptionRepository,
)

PRIMARY = "primary service"
ADD_ON = "add on"


def make_spec(
    mission_id: str,
    *,
    constraints: list[HardConstraint] | None = None,
    prefs: list[SoftPreference] | None = None,
    priority: dict[str, float] | None = None,
) -> MissionSpec:
    return MissionSpec(
        mission_id=mission_id,
        summary="choose a complete package",
        objectives=["select a primary service and any add on it needs"],
        hard_constraints=constraints or [],
        soft_preferences=prefs or [],
        priority_weights=priority or {},
    )


def strategy(mission_id: str, deps: list[str], title: str = "bundle") -> StrategyCandidate:
    return StrategyCandidate(
        mission_id=mission_id, title=title, objective_axis=title, expected_dependencies=deps
    )


def candidate(mission_id: str, name: str, kind: str, **attrs: Any) -> CandidateEntity:
    return CandidateEntity(
        mission_id=mission_id,
        kind=kind,
        display_name=name,
        attributes=attrs,
        passed_hard_constraints=True,
    )


def claim(
    cand: CandidateEntity,
    predicate: str,
    value: Any,
    *,
    status: EvidenceStatus = EvidenceStatus.WEB_SUPPORTED,
    source: SourceType = SourceType.WEB,
    reference: str = "artifact:a",
    lineage: bool = False,
) -> EvidenceClaim:
    return EvidenceClaim(
        mission_id=cand.mission_id,
        subject=cand.display_name,
        predicate=predicate,
        value=value,
        source_type=source,
        source_reference=reference,
        evidence_status=status,
        entity_id=cand.id,
        simulated_lineage=lineage,
    )


@pytest.fixture
def world(mission: Mission) -> dict[str, Any]:
    """Two primary candidates, one add-on. A is costlier but includes the add-on."""
    mid = mission.id
    a = candidate(mid, "Alpha Co", PRIMARY, capacity=100)
    b = candidate(mid, "Beta Co", PRIMARY, capacity=100)
    x = candidate(mid, "Extra Ltd", ADD_ON)
    claims = [
        claim(a, "price", 900),
        claim(a, "includes_add_on", "yes"),
        claim(a, "capacity", 100),
        claim(b, "price", 700),
        claim(b, "capacity", 100),
        claim(x, "price", 300),
    ]
    return {"mission": mission, "a": a, "b": b, "x": x, "claims": claims}


@pytest.fixture
def optimizer(
    database: Database, emitter: ActivityEventEmitter, fake_llm: FakeLLMProvider, settings: Settings
) -> Optimizer:
    return Optimizer(database, emitter, fake_llm, settings)


# --- pure pieces ---------------------------------------------------------------------------


def test_component_keys_come_from_strategy_dependencies_and_objectives(
    world: dict[str, Any],
) -> None:
    spec = make_spec(world["mission"].id)
    keys = component_keys(
        spec, strategy(world["mission"].id, [PRIMARY, ADD_ON]), [world["a"], world["x"]]
    )
    assert keys == ["primary_service", "add_on"]
    # No dependencies at all: one component per researched kind.
    assert component_keys(
        make_spec(world["mission"].id), strategy(world["mission"].id, []), [world["a"], world["x"]]
    ) == ["primary_service", "add_on"]


def test_cost_figure_prefers_better_supported_status(world: dict[str, Any]) -> None:
    a = world["a"]
    claims = [
        claim(a, "price", 900),
        claim(
            a,
            "quoted_price",
            850,
            status=EvidenceStatus.PHONE_SUPPORTED,
            source=SourceType.PHONE,
            reference="call_run:1",
        ),
    ]
    figure = cost_figure(a, claims)
    assert figure.value == 850
    assert figure.predicate == "quoted_price"
    assert figure.status is EvidenceStatus.PHONE_SUPPORTED


def test_conflicted_cost_uses_higher_value_and_records_uncertainty(world: dict[str, Any]) -> None:
    a = world["a"]
    c1 = claim(a, "price", 900, status=EvidenceStatus.CONFLICTED, reference="artifact:1")
    c2 = claim(a, "price", 950, status=EvidenceStatus.CONFLICTED, reference="artifact:2")
    figure = cost_figure(a, [c1, c2])
    assert figure.value == 950
    assert set(figure.claim_ids) == {c1.id, c2.id}
    assert figure.uncertainty is not None and "higher value is used" in figure.uncertainty


def test_unknown_and_derived_claims_never_price(world: dict[str, Any]) -> None:
    a = world["a"]
    claims = [
        claim(a, "price", 900, status=EvidenceStatus.UNKNOWN),
        claim(a, "price", 800, source=SourceType.DERIVED, status=EvidenceStatus.WEB_SUPPORTED),
        claim(a, "price", 700, status=EvidenceStatus.STALE),
    ]
    figure = cost_figure(a, claims)
    assert figure.value is None and figure.uncertainty is not None


def test_inclusive_option_wins_on_effective_total(world: dict[str, Any]) -> None:
    """A costlier candidate whose ``includes_add_on=yes`` removes the separate
    add-on wins when the separate add-on costs more than the difference."""
    mid = world["mission"].id
    spec = make_spec(mid)
    plans = assemble(
        spec,
        [strategy(mid, [PRIMARY, ADD_ON])],
        [world["a"], world["b"], world["x"]],
        world["claims"],
        max_combinations=100,
    )
    evaluated = evaluate(spec, plans, [world["a"], world["b"], world["x"]], world["claims"])
    totals = {
        tuple(sorted(p.plan.assignments[k].display_name for k in p.plan.assignments)): p.total
        for p in evaluated
    }
    assert totals[("Alpha Co", "Extra Ltd")] == 900  # add-on included, not paid twice
    assert totals[("Beta Co", "Extra Ltd")] == 1000
    options = select_options(mid, evaluated, spec)
    lowest = next(o for o in options if o.name == "Lowest Cost")
    assert lowest.total_cost == 900
    included = next(c for c in lowest.components if c.name == "add on")
    assert included.cost == 0.0 and "included by Alpha Co" in included.notes
    assert included.claim_ids  # the inclusion itself traces to a claim


def test_requires_and_fee_add_components(world: dict[str, Any]) -> None:
    mid = world["mission"].id
    b, x = world["b"], world["x"]
    claims = [
        claim(b, "price", 700),
        claim(b, "requires_add_on", "yes"),
        claim(b, "setup_fee", 50),
        claim(x, "price", 300),
    ]
    plan = assemble(
        make_spec(mid), [strategy(mid, [PRIMARY])], [b, x], claims, max_combinations=10
    )[0]
    priced = effective_total(plan, claims, [b, x])
    names = [c.name for c in priced.components]
    assert "setup fee (Beta Co)" in names
    assert "add on" in names
    assert priced.total == 1050


def test_no_option_violates_a_hard_constraint(world: dict[str, Any]) -> None:
    mid = world["mission"].id
    a, b, x = world["a"], world["b"], world["x"]
    claims = [*world["claims"], claim(b, "capacity", 40, status=EvidenceStatus.WEB_SUPPORTED)]
    # Beta now has a conflicting capacity claim (100 vs 40); the check fails if any value fails.
    for c in claims:
        if c.entity_id == b.id and c.predicate == "capacity":
            c.evidence_status = EvidenceStatus.CONFLICTED
    spec = make_spec(
        mid,
        constraints=[
            HardConstraint(key="capacity", operator=ConstraintOperator.GE, value=50),
            HardConstraint(key="max_budget", operator=ConstraintOperator.LE, value=950),
        ],
    )
    plans = assemble(
        spec, [strategy(mid, [PRIMARY, ADD_ON])], [a, b, x], claims, max_combinations=100
    )
    evaluated = evaluate(spec, plans, [a, b, x], claims)
    options = select_options(mid, evaluated, spec)
    assert options and all(o.hard_constraints_passed for o in options)
    assert all(b.id not in {c.entity_id for c in o.components} for o in options)
    assert all(o.total_cost is None or o.total_cost <= 950 for o in options)
    assert all(o.constraint_keys == ["capacity", "max_budget"] for o in options)


def test_check_hard_constraints_total_level_and_unverified(world: dict[str, Any]) -> None:
    a = world["a"]
    constraints = [
        HardConstraint(key="max_budget", operator=ConstraintOperator.LE, value=800),
        HardConstraint(key="colour", operator=ConstraintOperator.EQ, value="blue"),
    ]
    check = check_hard_constraints(constraints, [a], world["claims"], 900)
    assert not check.passed and "plan total 900 fails max_budget" in check.failures[0]
    assert any("colour" in u for u in check.unverified)
    unpriced = check_hard_constraints(constraints, [a], world["claims"], None)
    assert unpriced.passed and any("unpriced" in u for u in unpriced.unverified)


def test_every_figure_traces_and_unpriced_total_is_none(world: dict[str, Any]) -> None:
    mid = world["mission"].id
    a, b = world["a"], world["b"]
    unpriced = candidate(mid, "Gamma Co", PRIMARY)
    claims = [claim(a, "price", 900), claim(b, "price", 700)]
    spec = make_spec(mid)
    plans = assemble(
        spec, [strategy(mid, [PRIMARY])], [a, b, unpriced], claims, max_combinations=10
    )
    evaluated = evaluate(spec, plans, [a, b, unpriced], claims)
    options = select_options(mid, evaluated, spec)
    known = {c.id for c in claims}
    for option in options:
        for component in option.components:
            if component.cost is not None:
                assert component.claim_ids and set(component.claim_ids) <= known
    gamma = next(o for o in options if any(c.entity_id == unpriced.id for c in o.components))
    assert gamma.total_cost is None
    assert any("unpriced" in u for u in gamma.uncertainties)
    priced = next(o for o in options if o.total_cost is not None)
    assert priced.savings_vs(gamma) is None and gamma.savings_vs(priced) is None


def test_savings_only_from_two_priced_sourced_totals(mission: Mission) -> None:
    sourced = PlanOption(
        mission_id=mission.id,
        name="A",
        total_cost=100,
        components=[{"name": "c", "cost": 100, "claim_ids": ["k1"]}],
    )
    cheaper = PlanOption(
        mission_id=mission.id,
        name="B",
        total_cost=80,
        components=[{"name": "c", "cost": 80, "claim_ids": ["k2"]}],
    )
    unsourced = PlanOption(
        mission_id=mission.id,
        name="C",
        total_cost=50,
        components=[{"name": "c", "cost": 50, "claim_ids": []}],
    )
    assert cheaper.savings_vs(sourced) == 20
    assert sourced.savings_vs(cheaper) == -20
    assert unsourced.savings_vs(sourced) is None
    assert sourced.savings_vs(unsourced) is None


def test_simulated_lineage_flags_the_option(world: dict[str, Any]) -> None:
    mid = world["mission"].id
    a, b = world["a"], world["b"]
    claims = [
        claim(a, "price", 900, source=SourceType.SIMULATED, status=EvidenceStatus.PHONE_SUPPORTED),
        claim(b, "price", 700),
    ]
    spec = make_spec(mid)
    evaluated = evaluate(
        spec,
        assemble(spec, [strategy(mid, [PRIMARY])], [a, b], claims, max_combinations=10),
        [a, b],
        claims,
    )
    options = select_options(mid, evaluated, spec)
    alpha = next(o for o in options if any(c.entity_id == a.id for c in o.components))
    beta = next(o for o in options if any(c.entity_id == b.id for c in o.components))
    assert alpha.contains_simulated_or_fixture and SourceType.SIMULATED in alpha.source_types
    assert not beta.contains_simulated_or_fixture
    # A DERIVED-free claim whose lineage is simulated also flags.
    lineage = [claim(b, "price", 700, lineage=True)]
    evaluated = evaluate(
        spec,
        assemble(spec, [strategy(mid, [PRIMARY])], [b], lineage, max_combinations=10),
        [b],
        lineage,
    )
    assert select_options(mid, evaluated, spec)[0].contains_simulated_or_fixture


def test_distinct_axes_and_soft_score(world: dict[str, Any]) -> None:
    mid = world["mission"].id
    a, b = world["a"], world["b"]
    c = candidate(mid, "Gamma Co", PRIMARY)
    claims = [
        claim(a, "price", 900),
        claim(a, "rating", 5),
        claim(b, "price", 700),
        claim(b, "rating", 3),
        claim(c, "price", 800),
        claim(c, "rating", 4),
        claim(c, "price", 800, reference="artifact:other"),
    ]
    spec = make_spec(
        mid,
        prefs=[SoftPreference(key="rating", direction="maximize", weight=1.0)],
        priority={"rating": 2.0, "price": 1.0},
    )
    evaluated = evaluate(
        spec,
        assemble(spec, [strategy(mid, [PRIMARY])], [a, b, c], claims, max_combinations=10),
        [a, b, c],
        claims,
    )
    options = select_options(mid, evaluated, spec)
    assert [o.name for o in options] == list(OPTION_NAMES)
    assert len({tuple(sorted(c.entity_id or "" for c in o.components)) for o in options}) == 3
    lowest = options[0]
    best = options[1]
    assert lowest.total_cost == 700
    assert best.soft_score >= max(o.soft_score for o in options)
    assert 0.0 <= best.soft_score <= 1.0
    assert all(EVALUATED_BEST_WORDING in o.evidence_summary for o in options)
    assert any("cheaper" in t or "more expensive" in t for t in best.tradeoffs)


def test_options_are_distinct_component_sets_across_strategies(world: dict[str, Any]) -> None:
    """Three strategies over the same two candidates must not yield three
    copies of the same plan under different labels."""
    mid = world["mission"].id
    a, b = world["a"], world["b"]
    claims = [claim(a, "price", 900), claim(b, "price", 700)]
    spec = make_spec(mid)
    strategies = [strategy(mid, [PRIMARY], title=f"s{i}") for i in range(3)]
    evaluated = evaluate(
        spec, assemble(spec, strategies, [a, b], claims, max_combinations=10), [a, b], claims
    )
    options = select_options(mid, evaluated, spec)
    assert len(options) == 2
    assert len({tuple(sorted(c.entity_id or "" for c in o.components)) for o in options}) == 2


def test_search_bound_limits_assembly(world: dict[str, Any]) -> None:
    mid = world["mission"].id
    primaries = [candidate(mid, f"P{i}", PRIMARY) for i in range(6)]
    add_ons = [candidate(mid, f"X{i}", ADD_ON) for i in range(6)]
    claims = [claim(c, "price", 100 + i) for i, c in enumerate(primaries + add_ons)]
    plans = assemble(
        make_spec(mid),
        [strategy(mid, [PRIMARY, ADD_ON])],
        primaries + add_ons,
        claims,
        max_combinations=4,
    )
    assert len(plans) == 4
    # The beam keeps the cheapest partials, so the cheapest full plan survives.
    cheapest = min(plans, key=lambda p: sum(100 + int(c.display_name[1:]) for c in p.candidates))
    assert {c.display_name for c in cheapest.candidates} == {"P0", "X0"}


# --- the service: persistence, events and the bounded model call ---------------------------


async def _run(
    optimizer: Optimizer, world: dict[str, Any], database: Database, **spec_kw: Any
) -> list[PlanOption]:
    mission: Mission = world["mission"]
    spec = make_spec(mission.id, **spec_kw)
    async with database.session() as session:
        mission = await MissionRepository(session).update(mission.model_copy(update={"spec": spec}))
    return await optimizer.build_options(
        mission,
        [world["a"], world["b"], world["x"]],
        world["claims"],
        [strategy(mission.id, [PRIMARY, ADD_ON])],
    )


async def test_build_options_persists_and_supersedes(
    optimizer: Optimizer, world: dict[str, Any], database: Database, fake_llm: FakeLLMProvider
) -> None:
    fake_llm.enqueue({"assessments": []}, {"assessments": []})
    first = await _run(optimizer, world, database)
    assert 2 <= len(first) <= 3
    second = await _run(optimizer, world, database)
    async with database.session() as session:
        stored = await PlanOptionRepository(session).list_by_mission(world["mission"].id)
        events = await ActivityEventRepository(session).list_by_mission(world["mission"].id)
    live = [o for o in stored if not o.stale]
    assert {o.id for o in live} == {o.id for o in second}
    assert all(o.stale_reason == "superseded by a newer optimization" for o in stored if o.stale)
    assert any(EVALUATED_BEST_WORDING in e.summary for e in events)
    assert all(o.constraint_keys == [] for o in second)  # no hard constraints in this spec


async def test_assessments_are_validated_and_never_numeric(
    optimizer: Optimizer, world: dict[str, Any], database: Database, fake_llm: FakeLLMProvider
) -> None:
    good = world["claims"][0].id
    fake_llm.enqueue(
        {
            "assessments": [
                {
                    "option_name": "Lowest Cost",
                    "aspect": "evidence reliability",
                    "assessment": "adequate",
                    "evidence_claim_ids": [good],
                },
                {
                    "option_name": "Lowest Cost",
                    "aspect": "flexibility",
                    "assessment": "strong",
                    "evidence_claim_ids": ["nope"],
                },
                {
                    "option_name": "Lowest Cost",
                    "aspect": "risk",
                    "assessment": "weak",
                    "evidence_claim_ids": [],
                },
                {
                    "option_name": "Lowest Cost",
                    "aspect": "saves 20 percent",
                    "assessment": "strong",
                    "evidence_claim_ids": [good],
                },
                {
                    "option_name": "Imaginary",
                    "aspect": "coverage",
                    "assessment": "strong",
                    "evidence_claim_ids": [good],
                },
            ]
        }
    )
    options = await _run(optimizer, world, database)
    lowest = next(o for o in options if o.name == "Lowest Cost")
    assessments = [t for t in lowest.tradeoffs if t.startswith("assessment")]
    assert assessments == [f"assessment — evidence reliability: adequate (evidence: {good})"]
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(world["mission"].id)
    verdict = next(e for e in events if e.summary.startswith("Qualitative assessment:"))
    assert verdict.payload["accepted"] == 1 and len(verdict.payload["rejected"]) == 4


async def test_options_survive_without_the_model(
    optimizer: Optimizer, world: dict[str, Any], database: Database, fake_llm: FakeLLMProvider
) -> None:
    options = await _run(optimizer, world, database)  # nothing enqueued: LLM raises
    assert options and all(
        not any(t.startswith("assessment") for t in o.tradeoffs) for o in options
    )
    assert fake_llm.calls and fake_llm.calls[0].schema_name == "QualitativeAssessmentSet"


# --- C-3: locked components ----------------------------------------------------------------


def _plain_world(mission: Mission) -> dict[str, Any]:
    """Two primaries with no inclusions (A costlier), one add-on both need."""
    mid = mission.id
    a = candidate(mid, "Alpha Co", PRIMARY, capacity=100)
    b = candidate(mid, "Beta Co", PRIMARY, capacity=100)
    x = candidate(mid, "Extra Ltd", ADD_ON)
    claims = [claim(a, "price", 900), claim(b, "price", 700), claim(x, "price", 300)]
    return {"mission": mission, "a": a, "b": b, "x": x, "claims": claims}


async def _prior_option(
    database: Database, world: dict[str, Any], primary: CandidateEntity
) -> None:
    """What the user last saw: ``primary`` filling the primary component."""
    async with database.session() as session:
        await PlanOptionRepository(session).add(
            PlanOption(
                mission_id=world["mission"].id,
                name="Best Overall",
                components=[
                    PlanComponent(name="primary service", entity_id=primary.id, cost=900),
                    PlanComponent(name="add on", entity_id=world["x"].id, cost=300),
                ],
                total_cost=1200,
                hard_constraints_passed=True,
            )
        )


async def _run_locked(
    optimizer: Optimizer,
    world: dict[str, Any],
    database: Database,
    *,
    locked: list[str],
    budget: float,
) -> list[PlanOption]:
    mission: Mission = world["mission"]
    spec = make_spec(
        mission.id,
        constraints=[
            HardConstraint(key="max_budget", operator=ConstraintOperator.LE, value=budget)
        ],
    ).model_copy(update={"locked_components": locked})
    async with database.session() as session:
        mission = await MissionRepository(session).update(mission.model_copy(update={"spec": spec}))
    return await optimizer.build_options(
        mission,
        [world["a"], world["b"], world["x"]],
        world["claims"],
        [strategy(mission.id, [PRIMARY, ADD_ON])],
    )


def test_assemble_admits_only_the_locked_filler(mission: Mission) -> None:
    world = _plain_world(mission)
    a, b, x = world["a"], world["b"], world["x"]
    spec = make_spec(mission.id)
    free = assemble(
        spec,
        [strategy(mission.id, [PRIMARY, ADD_ON])],
        [a, b, x],
        world["claims"],
        max_combinations=100,
    )
    assert {p.assignments["primary_service"].id for p in free} == {a.id, b.id}
    held = assemble(
        spec,
        [strategy(mission.id, [PRIMARY, ADD_ON])],
        [a, b, x],
        world["claims"],
        max_combinations=100,
        locked_assignments={"primary service": a.id},
    )
    assert held and all(p.assignments["primary_service"].id == a.id for p in held)
    assert all(p.locked == frozenset({"primary_service"}) for p in held)
    priced = effective_total(held[0], world["claims"], [a, b, x])
    by_name = {c.name: c for c in priced.components}
    assert by_name["primary service"].locked and by_name["primary service"].entity_id == a.id
    assert not by_name["add on"].locked


def test_resolve_locks_uses_the_most_recent_option_and_reports_unassigned(
    mission: Mission,
) -> None:
    older = PlanOption(
        mission_id=mission.id,
        name="Lowest Cost",
        components=[PlanComponent(name="primary service", entity_id="old-entity")],
    )
    newer = PlanOption(
        mission_id=mission.id,
        name="Best Overall",
        stale=True,  # stale still counts: it is what the user saw
        components=[PlanComponent(name="Primary Service", entity_id="new-entity")],
        created_at=older.created_at + timedelta(seconds=1),
    )
    resolution = resolve_locks(["primary service", "add on", ""], [older, newer])
    assert resolution.assignments == {"primary_service": "new-entity"}
    assert resolution.unresolved == ["add_on"]
    assert resolution.uncertainties == [
        "locked component add_on has no prior assignment; lock not applied"
    ]


async def test_lock_keeps_the_prior_filler_under_a_tighter_budget(
    optimizer: Optimizer, mission: Mission, database: Database, fake_llm: FakeLLMProvider
) -> None:
    world = _plain_world(mission)
    a, b = world["a"], world["b"]
    await _prior_option(database, world, a)
    fake_llm.enqueue({"assessments": []}, {"assessments": []})
    # Without the lock the cheaper primary wins the cost axis.
    free = await _run_locked(optimizer, world, database, locked=[], budget=1250)
    cheapest = next(o for o in free if o.name == "Lowest Cost")
    assert {c.entity_id for c in cheapest.components} >= {b.id}
    assert all(not c.locked for o in free for c in o.components)
    # With the lock every option keeps what the user saw, and says so.
    held = await _run_locked(optimizer, world, database, locked=["primary service"], budget=1250)
    assert held
    for option in held:
        primary = next(c for c in option.components if c.name == "primary service")
        assert primary.entity_id == a.id and primary.locked
        assert primary.notes == "kept: locked by the user"
        assert b.id not in {c.entity_id for c in option.components}
        assert not any("lock not applied" in u for u in option.uncertainties)
        assert option.total_cost == 1200 and option.hard_constraints_passed
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(mission.id)
    assert any(e.payload.get("locked_components") == ["primary_service"] for e in events)


async def test_lock_without_a_prior_assignment_is_reported_not_ignored(
    optimizer: Optimizer, mission: Mission, database: Database, fake_llm: FakeLLMProvider
) -> None:
    world = _plain_world(mission)
    fake_llm.enqueue({"assessments": []})
    options = await _run_locked(optimizer, world, database, locked=["primary service"], budget=1250)
    assert len(options) >= 2
    message = "locked component primary_service has no prior assignment; lock not applied"
    assert all(message in o.uncertainties for o in options)
    assert all(not c.locked for o in options for c in o.components)
    # Unconstrained: the cheaper primary is still available.
    assert any(world["b"].id in {c.entity_id for c in o.components} for o in options)
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(mission.id)
    assert any(e.payload.get("unresolved_locks") == ["primary_service"] for e in events)
