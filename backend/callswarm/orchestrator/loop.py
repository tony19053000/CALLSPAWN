"""Mission Orchestrator loop: one state-advancing unit at a time.

``MissionOrchestrator.advance`` reads the persisted status and performs the
one unit of work that state calls for, moving the mission through the state
machine (``02_ARCHITECTURE.md``) with the components the earlier phases built:

    MISSION_SPEC_READY          Strategy Architect → STRATEGY_SET_READY
    STRATEGY_SET_READY          Agent Factory      → SWARM_READY
    SWARM_READY                                    → RESEARCH_RUNNING
    RESEARCH_RUNNING            run the swarm, research pass → RESEARCH_REVIEW_RUNNING
    RESEARCH_REVIEW_RUNNING     refresh gaps, conflicts → INFORMATION_GAPS_READY
    INFORMATION_GAPS_READY /
    CALL_SELECTION_RUNNING      Call Strategy; approvals requested per selected
                                intent → CALL_AUTHORIZATION_PENDING (or straight
                                to REPLAN_DECISION_RUNNING when nothing is worth calling)
    CALL_AUTHORIZATION_PENDING  waits for the user; never skipped
    CALL_AUTHORIZED             PatternRunner per APPROVED intent (dialing only
                                through CallService.execute_call) → CALL_RESULT_RECEIVED
    CALL_RESULT_RECEIVED        EVIDENCE_UPDATE_RUNNING → REPLAN_DECISION_RUNNING
                                (agents WAITING_FOR_CALL on a settled intent
                                are set READY here; the next research pass
                                re-runs them with the call outcome as input)
    REPLAN_DECISION_RUNNING     ReplanEngine.decide (the model proposes, code applies)
    OPTIMIZATION_RUNNING        Optimizer → REVIEW_RUNNING
    REVIEW_RUNNING              Critic → REVIEW_PASSED → PLAN_OPTIONS_READY, or
                                REVIEW_FAILED → REPLAN_DECISION_RUNNING

``run_until_blocked`` repeats ``advance`` until a user-needed state, a
terminal state, no progress, or ``max_steps``. Every step emits a concise
mission-feed event. Only this component mutates agent lifecycle, and it does
so through the runner, factory and replan engine. Any component failure
blocks the mission with the reason stated plainly rather than leaving it
half-advanced.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import Field

from callswarm.agents.critic import Critic, CriticVerdict
from callswarm.agents.factory import AgentFactory
from callswarm.agents.runner import NEVER_RUNS_STATES, AgentRunner
from callswarm.approvals import ApprovalService
from callswarm.calls.patterns import PatternRunner
from callswarm.calls.provider import NON_TERMINAL_STATUSES, CallProviderError
from callswarm.calls.service import CallService
from callswarm.calls.strategy import CallStrategy, is_proposed_intent
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.evidence import EvidenceEngine
from callswarm.llm import LLMError
from callswarm.models import (
    ActivityEvent,
    ActivityEventType,
    AgentRun,
    AgentSpec,
    AgentState,
    ApprovalStatus,
    CallAuthorizationState,
    CallIntent,
    CandidateEntity,
    DomainModel,
    EvidenceClaim,
    GapStatus,
    InformationGap,
    Mission,
    MissionStatus,
    PlanOption,
    ReplanAction,
    ReplanDecision,
    ReplanTrigger,
    ResearchQuery,
    ScheduledJobType,
    StrategyCandidate,
    utcnow,
)
from callswarm.optimizer import EVALUATED_BEST_WORDING, Optimizer
from callswarm.orchestrator.graph import GraphError
from callswarm.orchestrator.replan import ProposalInvalidError, ReplanEngine
from callswarm.orchestrator.state_machine import (
    TERMINAL_STATES,
    IllegalTransition,
    MissionStateMachine,
)
from callswarm.persistence import (
    ActivityEventRepository,
    AgentRunRepository,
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
    StrategyCandidateRepository,
)
from callswarm.research.gaps import (
    GapReport,
    decision_attributes_from_mission,
    diff_gaps,
    identify_gaps,
)
from callswarm.research.service import ResearchService
from callswarm.scheduler import Scheduler
from callswarm.strategies.architect import (
    SURVIVING_STATUSES,
    StrategyArchitect,
    StrategyGenerationFailed,
)

logger = logging.getLogger(__name__)

S = MissionStatus

# States where the loop stops because the user (or an external event) is needed.
USER_NEEDED_STATES: frozenset[MissionStatus] = frozenset(
    {
        S.CLARIFICATION_REQUIRED,
        S.CALL_AUTHORIZATION_PENDING,
        S.PLAN_OPTIONS_READY,
        S.USER_DECISION_PENDING,
    }
)
# Intake territory: the loop does not act before a validated MissionSpec exists.
INTAKE_STATES: frozenset[MissionStatus] = frozenset(
    {S.MISSION_CREATED, S.GOAL_UNDERSTANDING, S.CLARIFICATION_COMPLETE}
)
RUNNABLE_AGENT_STATES: frozenset[AgentState] = frozenset({AgentState.CREATED, AgentState.READY})
# What triggered the replan, keyed by the state the mission came from.
REPLAN_TRIGGER_BY_ORIGIN: dict[MissionStatus, ReplanTrigger] = {
    S.EVIDENCE_UPDATE_RUNNING: ReplanTrigger.CALL_RESULT,
    S.REVIEW_FAILED: ReplanTrigger.CRITIC_FAIL,
    S.MISSION_REVISION_RUNNING: ReplanTrigger.CONSTRAINT_CHANGE,
    S.CALL_PLAN_READY: ReplanTrigger.NEW_EVIDENCE,
    S.CALL_AUTHORIZATION_PENDING: ReplanTrigger.NEW_EVIDENCE,
}
# Errors a step may raise that block the mission with a plain reason instead of
# propagating. Anything else is a defect and propagates after blocking.
EXPECTED_STEP_ERRORS: tuple[type[Exception], ...] = (
    LLMError,
    StrategyGenerationFailed,
    CallProviderError,
    GraphError,
    ProposalInvalidError,
    IllegalTransition,
    ValueError,
)


class OrchestratorNotReadyError(Exception):
    """The mission has no validated spec yet (intake has not finished)."""

    def __init__(self, mission_id: str, status: MissionStatus) -> None:
        self.mission_id = mission_id
        self.status = status
        super().__init__(f"mission {mission_id} is {status.value}; intake has not produced a spec")


class RunResult(DomainModel):
    mission_id: str
    status: MissionStatus
    steps: int = 0
    stopped_because: str = ""


class PlanView(DomainModel):
    mission_id: str
    status: MissionStatus
    options: list[PlanOption] = Field(default_factory=list)
    critic_verdict: CriticVerdict | None = None
    wording: str = ""


@dataclass
class _Snapshot:
    mission: Mission
    strategies: list[StrategyCandidate] = field(default_factory=list)
    agents: list[AgentSpec] = field(default_factory=list)
    candidates: list[CandidateEntity] = field(default_factory=list)
    claims: list[EvidenceClaim] = field(default_factory=list)
    gaps: list[InformationGap] = field(default_factory=list)

    @property
    def surviving(self) -> list[StrategyCandidate]:
        return [s for s in self.strategies if s.status in SURVIVING_STATUSES]

    @property
    def shortlist(self) -> list[CandidateEntity]:
        return [c for c in self.candidates if c.passed_hard_constraints is not False]

    @property
    def open_gaps(self) -> list[InformationGap]:
        return [g for g in self.gaps if g.status is GapStatus.OPEN]


class MissionOrchestrator:
    def __init__(
        self,
        database: Database,
        emitter: ActivityEventEmitter,
        settings: Settings,
        state_machine: MissionStateMachine,
        architect: StrategyArchitect,
        factory: AgentFactory,
        runner: AgentRunner,
        research: ResearchService,
        call_strategy: CallStrategy,
        approvals: ApprovalService,
        call_service: CallService,
        pattern_runner: PatternRunner,
        replan: ReplanEngine,
        optimizer: Optimizer,
        critic: Critic,
        scheduler: Scheduler,
        evidence: EvidenceEngine,
    ) -> None:
        self._database = database
        self._emitter = emitter
        self._settings = settings
        self._machine = state_machine
        self._architect = architect
        self._factory = factory
        self._runner = runner
        self._research = research
        self._call_strategy = call_strategy
        self._approvals = approvals
        self._calls = call_service
        self._patterns = pattern_runner
        self._replan = replan
        self._optimizer = optimizer
        self._critic = critic
        self._scheduler = scheduler
        self._evidence = evidence

    # --- public --------------------------------------------------------------------------
    async def advance(self, mission_id: str) -> MissionStatus:
        """Perform exactly one state-advancing unit and return the new status."""
        mission = await self._mission(mission_id)
        status = mission.status
        if status in TERMINAL_STATES or status in USER_NEEDED_STATES:
            if status is S.CALL_AUTHORIZATION_PENDING:
                # Expiries are the only thing that may move a waiting mission.
                await self._approvals.expire_stale(mission_id=mission_id)
                return (await self._mission(mission_id)).status
            return status
        if status in INTAKE_STATES or mission.spec is None:
            raise OrchestratorNotReadyError(mission_id, status)
        step = self._STEPS.get(status)
        if step is None:
            return status
        try:
            await step(self, mission)
        except EXPECTED_STEP_ERRORS as exc:
            await self._block(
                mission_id, f"step from {status.value} failed: {type(exc).__name__}: {exc}"
            )
        except Exception as exc:
            logger.exception("orchestrator step failed for mission %s", mission_id)
            await self._block(
                mission_id, f"step from {status.value} failed: {type(exc).__name__}: {exc}"
            )
            raise
        return (await self._mission(mission_id)).status

    async def run_until_blocked(self, mission_id: str, max_steps: int | None = None) -> RunResult:
        """Advance until the user is needed, the mission ends, no step makes
        progress, or ``max_steps`` is hit. ``ORCHESTRATOR_MAX_STEPS`` is the
        ceiling: a larger request is clamped to it, never honoured."""
        ceiling = self._settings.orchestrator_max_steps
        limit = ceiling if max_steps is None else max(1, min(max_steps, ceiling))
        status = (await self._mission(mission_id)).status
        steps = 0
        reason = "max_steps reached"
        while steps < limit:
            if status in TERMINAL_STATES:
                reason = f"terminal state {status.value}"
                break
            if status in USER_NEEDED_STATES:
                reason = f"user needed: {status.value}"
                break
            previous = status
            status = await self.advance(mission_id)
            steps += 1
            if status == previous:
                reason = f"no progress from {status.value}"
                break
        else:
            reason = "max_steps reached"
        if status in TERMINAL_STATES:
            reason = f"terminal state {status.value}"
        elif status in USER_NEEDED_STATES:
            reason = f"user needed: {status.value}"
        await self._emit(
            mission_id,
            f"Orchestrator paused after {steps} step(s): {reason}.",
            steps=steps,
            status=status.value,
        )
        return RunResult(mission_id=mission_id, status=status, steps=steps, stopped_because=reason)

    async def plan_view(self, mission_id: str) -> PlanView:
        """Current non-stale options plus the latest critic verdict."""
        mission = await self._mission(mission_id)
        async with self._database.session() as session:
            options = [
                o
                for o in await PlanOptionRepository(session).list_by_mission(mission_id)
                if not o.stale
            ]
            events = await ActivityEventRepository(session).list_by_mission(mission_id)
        verdict: CriticVerdict | None = None
        for event in reversed(events):
            if event.event_type is ActivityEventType.REVIEW_RESULT and "verdict" in event.payload:
                verdict = CriticVerdict.model_validate(event.payload["verdict"])
                break
        return PlanView(
            mission_id=mission_id,
            status=mission.status,
            options=options,
            critic_verdict=verdict,
            wording=EVALUATED_BEST_WORDING,
        )

    # --- steps ----------------------------------------------------------------------------
    async def _step_strategies(self, mission: Mission) -> None:
        assert mission.spec is not None
        await self._emit(mission.id, "Orchestrator: generating solution strategies.")
        if mission.status is S.STRATEGY_DISCOVERY_RUNNING:
            # Interrupted mid-step: finish without re-entering the running state.
            await self._architect.generate_strategies(mission.spec, advance_mission=False)
            await self._machine.propose_transition(
                mission, S.STRATEGY_SET_READY, "strategy.set_ready (resumed)"
            )
            return
        await self._architect.generate_strategies(mission.spec)

    async def _step_swarm(self, mission: Mission) -> None:
        assert mission.spec is not None
        snapshot = await self._snapshot(mission.id)
        await self._emit(
            mission.id,
            f"Orchestrator: designing the swarm for {len(snapshot.surviving)} strategy(ies).",
        )
        if mission.status is S.SWARM_DESIGN_RUNNING:
            await self._factory.design_swarm(
                mission.spec, snapshot.surviving, advance_mission=False
            )
            await self._machine.propose_transition(mission, S.SWARM_READY, "swarm.ready (resumed)")
            return
        await self._factory.design_swarm(mission.spec, snapshot.surviving)

    async def _step_start_research(self, mission: Mission) -> None:
        await self._machine.propose_transition(mission, S.RESEARCH_RUNNING, "research.start")

    async def _step_research(self, mission: Mission) -> None:
        assert mission.spec is not None
        snapshot = await self._snapshot(mission.id)
        runnable = [a for a in snapshot.agents if a.state in RUNNABLE_AGENT_STATES]
        if runnable:
            ids = {a.id for a in runnable}
            specs = [
                a.model_copy(update={"dependencies": [d for d in a.dependencies if d in ids]})
                for a in runnable
            ]
            await self._emit(
                mission.id,
                f"Orchestrator: running {len(specs)} specialist(s).",
                agent_ids=[a.id for a in specs],
            )
            result = await self._runner.run_swarm(mission, specs)
            failed = result.by_state(AgentState.FAILED)
            if failed:
                await self._emit(
                    mission.id,
                    f"{len(failed)} specialist(s) failed; the research pass continues without "
                    "them.",
                    failed=[r.agent_id for r in failed],
                )
        queries = await self._research_queries(mission, snapshot)
        await self._emit(mission.id, f"Orchestrator: research pass with {len(queries)} query(ies).")
        await self._research.run_pass(
            mission,
            queries,
            constraints=mission.spec.hard_constraints,
            decision_attributes=decision_attributes_from_mission(mission.spec, snapshot.surviving),
        )
        await self._machine.propose_transition(
            mission, S.RESEARCH_REVIEW_RUNNING, "research.pass_complete"
        )

    async def _step_research_review(self, mission: Mission) -> None:
        resolved, new = await self._refresh_gaps(mission)
        notices = await self._evidence.conflicts_affecting_decisions(
            mission, (await self._snapshot(mission.id)).surviving
        )
        await self._evidence.notify_conflicts(mission, notices)
        await self._emit(
            mission.id,
            f"Orchestrator: research reviewed; {resolved} gap(s) resolved, {new} new, "
            f"{len(notices)} conflict(s) affect decisions.",
        )
        await self._machine.propose_transition(
            mission, S.INFORMATION_GAPS_READY, "research.reviewed"
        )

    async def _step_call_selection(self, mission: Mission) -> None:
        snapshot = await self._snapshot(mission.id)
        gaps = snapshot.open_gaps
        focus = await self._call_round_gap_ids(mission.id)
        if focus:
            gaps = [g for g in gaps if g.id in focus]
        report = GapReport(gaps=gaps)
        result = await self._call_strategy.plan(mission, report, snapshot.shortlist)
        if not result.selected:
            return  # the strategy already moved the mission to REPLAN_DECISION_RUNNING
        await self._request_approvals(mission.id, result.selected)

    async def _step_call_plan_ready(self, mission: Mission) -> None:
        """Resume an interrupted selection step: request approvals for
        selected intents that have none, else fall through to replanning.
        An unscored agent-proposed intent is not selected: it waits for the
        next selection round rather than skipping the scoring."""
        async with self._database.session() as session:
            intents = await CallIntentRepository(session).list_by_mission(mission.id)
        pending = [
            i
            for i in intents
            if i.authorization_state is CallAuthorizationState.PENDING
            and not is_proposed_intent(i)
            and await self._approvals.latest_for_intent(i.id) is None
        ]
        if pending:
            await self._request_approvals(mission.id, pending)
            return
        await self._machine.propose_transition(
            mission, S.REPLAN_DECISION_RUNNING, "no call awaiting authorization"
        )

    async def _step_call_execution(self, mission: Mission) -> None:
        async with self._database.session() as session:
            intents = await CallIntentRepository(session).list_by_mission(mission.id)
            runs = CallRunRepository(session)
            approved = [
                i
                for i in intents
                if i.authorization_state is CallAuthorizationState.APPROVED
                and not await runs.list_by_intent(i.id)
            ]
        dialed = 0
        for intent in approved:
            approval = await self._approvals.latest_for_intent(intent.id)
            if approval is None or approval.status is not ApprovalStatus.APPROVED:
                continue
            outcome = await self._patterns.run(intent, advance_mission=False)
            if outcome.dialed:
                dialed += 1
        await self._emit(
            mission.id,
            f"Orchestrator: call round complete; {dialed} of {len(approved)} approved call(s) "
            "placed.",
            dialed=dialed,
            approved=len(approved),
        )
        current = await self._mission(mission.id)
        if current.status is S.CALL_AUTHORIZED:
            # Nothing dialed (scheduled or refused): pass through execution states
            # lawfully so the round still reaches the replan decision.
            current = await self._machine.propose_transition(
                current, S.CALL_EXECUTION_RUNNING, "call round: no call placed"
            )
        if current.status is S.CALL_EXECUTION_RUNNING:
            async with self._database.session() as session:
                pending_runs = [
                    r
                    for r in await CallRunRepository(session).list_by_mission(mission.id)
                    if r.completed_at is None and r.status.value in ("queued", "in_progress")
                ]
            if pending_runs:
                await self._emit(
                    mission.id,
                    f"Orchestrator: {len(pending_runs)} call(s) still in progress; waiting for "
                    "the provider.",
                )
                return
            await self._calls.mark_results_received(mission.id, "call round finished")

    async def _step_call_result(self, mission: Mission) -> None:
        current = await self._machine.propose_transition(
            mission, S.EVIDENCE_UPDATE_RUNNING, "evidence.update"
        )
        await self._step_evidence_update(current)

    async def _step_evidence_update(self, mission: Mission) -> None:
        resolved, new = await self._refresh_gaps(mission)
        woken = await self._wake_call_bound_agents(mission.id)
        snapshot = await self._snapshot(mission.id)
        notices = await self._evidence.conflicts_affecting_decisions(mission, snapshot.surviving)
        await self._evidence.notify_conflicts(mission, notices)
        await self._emit(
            mission.id,
            f"Orchestrator: evidence updated; {resolved} gap(s) resolved, {new} new, "
            f"{len(notices)} conflict(s) affect decisions"
            + (f"; {woken} specialist(s) woken by a call outcome." if woken else "."),
        )
        await self._machine.propose_transition(
            mission, S.REPLAN_DECISION_RUNNING, "evidence.updated"
        )

    async def _step_replan(self, mission: Mission) -> None:
        # A mission can reach replanning without an evidence update (every call
        # rejected or expired, nothing selected): settle any call-bound agent
        # first so the engine sees it READY and can choose to re-run it.
        await self._wake_call_bound_agents(mission.id)
        origin = await self._origin(mission.id)
        trigger = REPLAN_TRIGGER_BY_ORIGIN.get(origin, ReplanTrigger.NEW_EVIDENCE)
        refs = await self._trigger_refs(mission.id, trigger)
        decision = await self._replan.decide(mission, trigger, refs=refs)
        await self._emit(
            mission.id,
            f"Orchestrator: replan decided {decision.action.value.replace('_', ' ').lower()}.",
            decision_id=decision.id,
            action=decision.action.value,
        )

    async def _step_followup(self, mission: Mission) -> None:
        await self._machine.propose_transition(
            mission, S.CALL_SELECTION_RUNNING, "follow-up round: select calls"
        )

    async def _step_optimization(self, mission: Mission) -> None:
        snapshot = await self._snapshot(mission.id)
        options = await self._optimizer.build_options(
            mission, snapshot.shortlist, snapshot.claims, snapshot.surviving
        )
        if not options:
            await self._block(
                mission.id,
                "no plan option could be assembled from the researched candidate set under "
                "the hard constraints",
            )
            return
        await self._machine.propose_transition(mission, S.REVIEW_RUNNING, "optimizer.done")

    async def _step_review(self, mission: Mission) -> None:
        snapshot = await self._snapshot(mission.id)
        async with self._database.session() as session:
            options = [
                o
                for o in await PlanOptionRepository(session).list_by_mission(mission.id)
                if not o.stale
            ]
        verdict = await self._critic.review(
            mission,
            options,
            snapshot.claims,
            mission.call_budget,
            GapReport(gaps=snapshot.open_gaps),
        )
        if verdict.verdict == "PASS":
            passed = await self._machine.propose_transition(mission, S.REVIEW_PASSED, "critic.pass")
            await self._machine.propose_transition(
                passed, S.PLAN_OPTIONS_READY, "options presented"
            )
            return
        failed = await self._machine.propose_transition(mission, S.REVIEW_FAILED, "critic.fail")
        failures = await self._review_failures(mission.id)
        if failures >= self._settings.orchestrator_max_review_failures:
            blocking = "; ".join(f.detail for f in verdict.findings if f.severity != "low")
            await self._block(
                mission.id,
                f"the plan failed review {failures} time(s) and the findings cannot be "
                f"resolved with the evidence obtainable: {blocking}",
            )
            return
        await self._machine.propose_transition(
            failed, S.REPLAN_DECISION_RUNNING, "critic.fail → replan"
        )

    async def _step_review_passed(self, mission: Mission) -> None:
        await self._machine.propose_transition(mission, S.PLAN_OPTIONS_READY, "options presented")

    async def _step_review_failed(self, mission: Mission) -> None:
        await self._machine.propose_transition(
            mission, S.REPLAN_DECISION_RUNNING, "critic.fail → replan"
        )

    async def _step_revision(self, mission: Mission) -> None:
        await self._machine.propose_transition(
            mission, S.REPLAN_DECISION_RUNNING, "revision applied; replanning"
        )

    _STEPS = {
        S.MISSION_SPEC_READY: _step_strategies,
        S.STRATEGY_DISCOVERY_RUNNING: _step_strategies,
        S.STRATEGY_SET_READY: _step_swarm,
        S.SWARM_DESIGN_RUNNING: _step_swarm,
        S.SWARM_READY: _step_start_research,
        S.RESEARCH_RUNNING: _step_research,
        S.RESEARCH_REVIEW_RUNNING: _step_research_review,
        S.INFORMATION_GAPS_READY: _step_call_selection,
        S.CALL_SELECTION_RUNNING: _step_call_selection,
        S.CALL_PLAN_READY: _step_call_plan_ready,
        S.CALL_AUTHORIZED: _step_call_execution,
        S.CALL_EXECUTION_RUNNING: _step_call_execution,
        S.CALL_RESULT_RECEIVED: _step_call_result,
        S.EVIDENCE_UPDATE_RUNNING: _step_evidence_update,
        S.REPLAN_DECISION_RUNNING: _step_replan,
        S.NEGOTIATION_OR_FOLLOWUP_RUNNING: _step_followup,
        S.OPTIMIZATION_RUNNING: _step_optimization,
        S.REVIEW_RUNNING: _step_review,
        S.REVIEW_PASSED: _step_review_passed,
        S.REVIEW_FAILED: _step_review_failed,
        S.MISSION_REVISION_RUNNING: _step_revision,
    }

    # --- helpers --------------------------------------------------------------------------
    async def _request_approvals(self, mission_id: str, intents: Sequence[CallIntent]) -> None:
        for intent in intents:
            approval = await self._approvals.request(intent)
            if approval.expires_at is not None:
                await self._scheduler.schedule(
                    mission_id,
                    ScheduledJobType.APPROVAL_EXPIRY,
                    approval.expires_at,
                    {"approval_id": approval.id},
                )
        await self._emit(
            mission_id,
            f"Orchestrator: {len(intents)} call(s) await your authorization.",
            call_intent_ids=[i.id for i in intents],
        )

    async def _research_queries(self, mission: Mission, snapshot: _Snapshot) -> list[ResearchQuery]:
        texts: dict[str, str] = {}
        decision = await self._latest_decision(mission.id)
        if decision is not None and decision.action is ReplanAction.RESEARCH_PASS:
            for query in decision.details.get("queries", []):
                texts.setdefault(" ".join(str(query).lower().split()), str(query))
        if not texts:
            for strategy in snapshot.surviving:
                for item in strategy.required_information:
                    texts.setdefault(" ".join(item.lower().split()), item)
        if not texts:
            fallback = (mission.spec.summary if mission.spec else "") or mission.user_goal
            texts[fallback.lower()] = fallback
        return [ResearchQuery(text=t[:500]) for t in texts.values() if t.strip()]

    async def _call_round_gap_ids(self, mission_id: str) -> set[str]:
        decision = await self._latest_decision(mission_id)
        if decision is None or decision.action is not ReplanAction.CALL_ROUND:
            return set()
        return {str(g) for g in decision.details.get("gap_ids", [])}

    async def _latest_decision(self, mission_id: str) -> ReplanDecision | None:
        async with self._database.session() as session:
            decisions = await ReplanDecisionRepository(session).list_by_mission(mission_id)
        return decisions[-1] if decisions else None

    async def _wake_call_bound_agents(self, mission_id: str) -> int:
        """Set every ``WAITING_FOR_CALL`` agent whose intent is settled back
        to READY: a terminal call run exists, or the intent will never run
        (blocked, rejected, expired, or not selected by scoring). The prior
        run is marked stale; the next research pass creates the new run and
        hands the outcome to the agent as untrusted data."""
        async with self._database.session() as session:
            specs = AgentSpecRepository(session)
            waiting = [
                a
                for a in await specs.list_by_mission(mission_id)
                if a.state is AgentState.WAITING_FOR_CALL
            ]
            if not waiting:
                return 0
            runs_repo = AgentRunRepository(session)
            all_runs = await runs_repo.list_by_mission(mission_id)
            intents = CallIntentRepository(session)
            call_runs = CallRunRepository(session)
            woken: list[tuple[AgentSpec, AgentRun, str]] = []
            for spec in waiting:
                own = [r for r in all_runs if r.agent_id == spec.id and r.call_intent_id]
                if not own:
                    continue
                latest = max(own, key=lambda r: (r.started_at or r.completed_at or utcnow(), r.id))
                assert latest.call_intent_id is not None
                intent = await intents.get(latest.call_intent_id)
                if intent is None:
                    reason = "call was not authorized: the intent no longer exists"
                elif any(
                    r.status not in NON_TERMINAL_STATUSES
                    for r in await call_runs.list_by_intent(intent.id)
                ):
                    reason = "call result received"
                elif intent.authorization_state in NEVER_RUNS_STATES:
                    reason = f"call was not authorized: {intent.authorization_state.value}"
                elif (
                    intent.authorization_state is CallAuthorizationState.NOT_REQUESTED
                    and intent.rejection_reason
                ):
                    reason = f"call was not selected: {intent.rejection_reason}"
                else:
                    continue  # still pending or in progress
                now = utcnow()
                spec = await specs.update(
                    spec.model_copy(
                        update={
                            "state": AgentState.READY,
                            "state_reason": reason,
                            "updated_at": now,
                        }
                    )
                )
                if not latest.stale:
                    latest = await runs_repo.update(
                        latest.model_copy(update={"stale": True, "stale_reason": reason})
                    )
                woken.append((spec, latest, reason))
        for spec, run, reason in woken:
            await self._emitter.emit(
                ActivityEvent(
                    mission_id=mission_id,
                    event_type=ActivityEventType.AGENT_STATUS_CHANGED,
                    summary=f"{spec.name} is READY: {reason}",
                    agent_id=spec.id,
                    payload={
                        "run_id": run.id,
                        "status": AgentState.READY.value,
                        "reason": reason,
                        "call_intent_id": run.call_intent_id,
                    },
                )
            )
        return len(woken)

    async def _refresh_gaps(self, mission: Mission) -> tuple[int, int]:
        snapshot = await self._snapshot(mission.id)
        attributes = decision_attributes_from_mission(mission.spec, snapshot.surviving)
        fresh = identify_gaps(mission.id, snapshot.shortlist, attributes, snapshot.claims)
        resolved, new = diff_gaps(snapshot.gaps, fresh.gaps)
        async with self._database.session() as session:
            repo = InformationGapRepository(session)
            for gap in resolved:
                await repo.update(gap)
            for gap in new:
                await repo.add(gap)
        return len(resolved), len(new)

    async def _origin(self, mission_id: str) -> MissionStatus:
        async with self._database.session() as session:
            history = await MissionTransitionRepository(session).list_by_mission(mission_id)
        for transition in reversed(history):
            if transition.to_status is S.REPLAN_DECISION_RUNNING:
                return transition.from_status
        return S.REPLAN_DECISION_RUNNING

    async def _trigger_refs(self, mission_id: str, trigger: ReplanTrigger) -> list[str]:
        async with self._database.session() as session:
            if trigger is ReplanTrigger.CALL_RESULT:
                runs = await CallRunRepository(session).list_by_mission(mission_id)
                if not runs:
                    return []
                latest = max(runs, key=lambda r: r.created_at)
                claims = await EvidenceClaimRepository(session).list_by_mission(mission_id)
                return [
                    c.id
                    for c in claims
                    if c.source_reference.split(";", 1)[0] == f"call_run:{latest.id}"
                ]
            if trigger is ReplanTrigger.CRITIC_FAIL:
                options = await PlanOptionRepository(session).list_by_mission(mission_id)
                return [o.id for o in options if not o.stale]
        return []

    async def _review_failures(self, mission_id: str) -> int:
        async with self._database.session() as session:
            history = await MissionTransitionRepository(session).list_by_mission(mission_id)
        return sum(1 for t in history if t.to_status is S.REVIEW_FAILED)

    async def _snapshot(self, mission_id: str) -> _Snapshot:
        async with self._database.session() as session:
            mission = await MissionRepository(session).get(mission_id)
            if mission is None:
                raise KeyError(f"mission {mission_id!r} not found")
            return _Snapshot(
                mission=mission,
                strategies=await StrategyCandidateRepository(session).list_by_mission(mission_id),
                agents=await AgentSpecRepository(session).list_by_mission(mission_id),
                candidates=await CandidateEntityRepository(session).list_by_mission(mission_id),
                claims=await EvidenceClaimRepository(session).list_by_mission(mission_id),
                gaps=await InformationGapRepository(session).list_by_mission(mission_id),
            )

    async def _mission(self, mission_id: str) -> Mission:
        async with self._database.session() as session:
            mission = await MissionRepository(session).get(mission_id)
        if mission is None:
            raise KeyError(f"mission {mission_id!r} not found")
        return mission

    async def _block(self, mission_id: str, blocker: str) -> None:
        mission = await self._mission(mission_id)
        if mission.status in TERMINAL_STATES:
            return
        async with self._database.session() as session:
            await MissionRepository(session).update(
                mission.model_copy(update={"blocker": blocker, "updated_at": utcnow()})
            )
        await self._machine.propose_transition(mission, S.BLOCKED, f"blocked: {blocker[:200]}")
        await self._emit(mission_id, f"Mission blocked: {blocker}", blocker=True)

    async def _emit(self, mission_id: str, summary: str, **payload: object) -> None:
        await self._emitter.emit(
            ActivityEvent(
                mission_id=mission_id,
                event_type=ActivityEventType.SYSTEM,
                summary=summary,
                payload={"orchestrator": True, **payload},
            )
        )


__all__ = [
    "INTAKE_STATES",
    "USER_NEEDED_STATES",
    "MissionOrchestrator",
    "OrchestratorNotReadyError",
    "PlanView",
    "RunResult",
]
