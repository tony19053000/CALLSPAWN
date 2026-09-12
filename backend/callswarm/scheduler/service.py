"""Persisted scheduler (CS-045): reliable follow-ups, never in memory only.

Every job is a ``ScheduledJob`` row. A :class:`SchedulerWorker` ticks (from
the app lifespan every ``SCHEDULER_TICK_SECONDS``, or directly in tests),
claims each due job with one conditional ``UPDATE … WHERE status='PENDING'``
so two workers over the same database cannot double-fire, and dispatches:

    FOLLOW_UP_CALL / RETRY_CALL  re-check the mission is live, the approval is
                                 still APPROVED and unexpired, then run every
                                 CallGate check (live switch, approval, policy,
                                 allow-list, suppression, quiet hours, budget)
                                 and dial only through ``CallService.execute_call``
    DEADLINE_CHECK               report where the mission stands at the deadline
    APPROVAL_EXPIRY              expire one PENDING approval past its expiry

A gate failure records the job ``SKIPPED`` with the gate's name. A time-shifted
call gets exactly the gates an immediate one gets: the worker holds no
authority of its own. Canceling a mission cancels its unfired jobs and blocks
its unexecuted intents; a call already placed cannot be recalled and nothing
here claims otherwise.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta
from typing import Any

from pydantic import Field

from callswarm.approvals import ApprovalNotFound, ApprovalService
from callswarm.calls.gates import CallGate
from callswarm.calls.provider import (
    CALL_INTENT_JOB_KEY,
    CallProviderError,
    cancel_intent_locally,
)
from callswarm.calls.service import CallService
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.models import (
    ActivityEvent,
    ActivityEventType,
    ApprovalStatus,
    CallAuthorizationState,
    DomainModel,
    Mission,
    MissionStatus,
    ScheduledJob,
    ScheduledJobStatus,
    ScheduledJobType,
    utcnow,
)
from callswarm.orchestrator.state_machine import (
    TERMINAL_STATES,
    MissionStateMachine,
    is_allowed,
    is_terminal,
)
from callswarm.persistence import (
    CallIntentRepository,
    CallRunRepository,
    Database,
    MissionRepository,
    ScheduledJobRepository,
)

logger = logging.getLogger(__name__)

S = MissionStatus

CALL_JOB_TYPES: frozenset[str] = frozenset(
    {ScheduledJobType.FOLLOW_UP_CALL.value, ScheduledJobType.RETRY_CALL.value}
)
APPROVAL_JOB_KEY = "approval_id"

GATE_MISSION_STATUS = "mission_status"
GATE_APPROVAL = "approval"
GATE_INTENT = "intent"

# The states from which a scheduled call may lawfully re-enter call execution,
# and the exact table-legal path to CALL_AUTHORIZED. Every path is asserted
# against the transition table at import. A mission in any other live state
# is mid-step: the job is deferred, never skipped and never forced.
REENTRY_PATHS: Mapping[MissionStatus, tuple[MissionStatus, ...]] = {
    S.CALL_AUTHORIZED: (),
    S.CALL_AUTHORIZATION_PENDING: (S.CALL_AUTHORIZED,),
    S.CALL_PLAN_READY: (S.CALL_AUTHORIZATION_PENDING, S.CALL_AUTHORIZED),
    S.CALL_SELECTION_RUNNING: (
        S.CALL_PLAN_READY,
        S.CALL_AUTHORIZATION_PENDING,
        S.CALL_AUTHORIZED,
    ),
    S.INFORMATION_GAPS_READY: (
        S.CALL_SELECTION_RUNNING,
        S.CALL_PLAN_READY,
        S.CALL_AUTHORIZATION_PENDING,
        S.CALL_AUTHORIZED,
    ),
    S.REPLAN_DECISION_RUNNING: (
        S.CALL_SELECTION_RUNNING,
        S.CALL_PLAN_READY,
        S.CALL_AUTHORIZATION_PENDING,
        S.CALL_AUTHORIZED,
    ),
    S.NEGOTIATION_OR_FOLLOWUP_RUNNING: (
        S.CALL_SELECTION_RUNNING,
        S.CALL_PLAN_READY,
        S.CALL_AUTHORIZATION_PENDING,
        S.CALL_AUTHORIZED,
    ),
    S.PLAN_OPTIONS_READY: (
        S.MISSION_REVISION_RUNNING,
        S.CALL_SELECTION_RUNNING,
        S.CALL_PLAN_READY,
        S.CALL_AUTHORIZATION_PENDING,
        S.CALL_AUTHORIZED,
    ),
    S.USER_DECISION_PENDING: (
        S.MISSION_REVISION_RUNNING,
        S.CALL_SELECTION_RUNNING,
        S.CALL_PLAN_READY,
        S.CALL_AUTHORIZATION_PENDING,
        S.CALL_AUTHORIZED,
    ),
}

for _start, _path in REENTRY_PATHS.items():
    _current = _start
    for _step in _path:
        assert is_allowed(_current, _step), f"re-entry path {_start} -> {_step} is not in the table"
        _current = _step
    assert _current is S.CALL_AUTHORIZED


class JobResult(DomainModel):
    job_id: str
    job_type: str
    status: ScheduledJobStatus
    reason: str = ""
    call_run_id: str | None = None


class CancelResult(DomainModel):
    mission_id: str
    canceled_jobs: list[str] = Field(default_factory=list)
    canceled_intents: list[str] = Field(default_factory=list)
    already_executed: int = Field(
        default=0, description="Intents with a run; a placed call cannot be recalled"
    )
    mission_status: MissionStatus


class Scheduler:
    """Schedule, list and cancel persisted jobs."""

    def __init__(
        self, database: Database, emitter: ActivityEventEmitter, state_machine: MissionStateMachine
    ) -> None:
        self._database = database
        self._emitter = emitter
        self._machine = state_machine

    async def schedule(
        self,
        mission_id: str,
        job_type: ScheduledJobType | str,
        due_at: datetime,
        payload: Mapping[str, Any] | None = None,
    ) -> ScheduledJob:
        kind = ScheduledJobType(job_type)
        if due_at.tzinfo is None:
            raise ValueError("due_at must be timezone-aware")
        data = dict(payload or {})
        if kind.value in CALL_JOB_TYPES and not data.get(CALL_INTENT_JOB_KEY):
            raise ValueError(f"{kind.value} needs payload[{CALL_INTENT_JOB_KEY!r}]")
        if kind is ScheduledJobType.APPROVAL_EXPIRY and not data.get(APPROVAL_JOB_KEY):
            raise ValueError(f"{kind.value} needs payload[{APPROVAL_JOB_KEY!r}]")
        job = ScheduledJob(mission_id=mission_id, job_type=kind.value, due_at=due_at, payload=data)
        async with self._database.session() as session:
            if await MissionRepository(session).get(mission_id) is None:
                raise KeyError(f"mission {mission_id!r} not found")
            job = await ScheduledJobRepository(session).add(job)
        await self._emit(
            mission_id,
            f"Scheduled {kind.value.replace('_', ' ').lower()} for {due_at.isoformat()}.",
            job_id=job.id,
            job_type=kind.value,
            due_at=due_at.isoformat(),
        )
        return job

    async def due(self, now: datetime | None = None) -> list[ScheduledJob]:
        async with self._database.session() as session:
            return await ScheduledJobRepository(session).list_due(now or utcnow())

    async def list_jobs(self, mission_id: str) -> list[ScheduledJob]:
        async with self._database.session() as session:
            jobs = await ScheduledJobRepository(session).list_by_mission(mission_id)
        return sorted(jobs, key=lambda j: j.due_at)

    async def cancel_mission(self, mission_id: str) -> CancelResult:
        """Cancel every unfired job and every unexecuted intent, then move the
        mission to ``CANCELED`` through the state machine. Executed calls are
        counted, not recalled."""
        now = utcnow()
        async with self._database.session() as session:
            mission = await MissionRepository(session).get(mission_id)
            if mission is None:
                raise KeyError(f"mission {mission_id!r} not found")
            jobs = ScheduledJobRepository(session)
            canceled_jobs: list[str] = []
            for job in await jobs.list_by_mission(mission_id):
                if job.status is ScheduledJobStatus.PENDING:
                    await jobs.update(
                        job.model_copy(
                            update={
                                "status": ScheduledJobStatus.CANCELED,
                                "status_reason": "mission canceled",
                                "updated_at": now,
                            }
                        )
                    )
                    canceled_jobs.append(job.id)
            intents = await CallIntentRepository(session).list_by_mission(mission_id)
            runs = CallRunRepository(session)
            unexecuted = []
            executed = 0
            for intent in intents:
                if await runs.list_by_intent(intent.id):
                    executed += 1
                elif intent.authorization_state in (
                    CallAuthorizationState.PENDING,
                    CallAuthorizationState.APPROVED,
                    CallAuthorizationState.NOT_REQUESTED,
                ):
                    unexecuted.append(intent)
        canceled_intents = [
            (await cancel_intent_locally(self._database, intent)).id for intent in unexecuted
        ]
        if not is_terminal(mission.status):
            mission = await self._machine.propose_transition(
                mission, MissionStatus.CANCELED, "user canceled the mission"
            )
        await self._emit(
            mission_id,
            f"Mission canceled: {len(canceled_jobs)} unfired job(s) and {len(canceled_intents)} "
            f"unexecuted call intent(s) canceled; {executed} call(s) already placed cannot be "
            "recalled.",
            canceled_jobs=canceled_jobs,
            canceled_intents=canceled_intents,
            already_executed=executed,
        )
        return CancelResult(
            mission_id=mission_id,
            canceled_jobs=canceled_jobs,
            canceled_intents=canceled_intents,
            already_executed=executed,
            mission_status=mission.status,
        )

    async def _emit(self, mission_id: str, summary: str, **payload: object) -> None:
        await self._emitter.emit(
            ActivityEvent(
                mission_id=mission_id,
                event_type=ActivityEventType.SCHEDULER_EVENT,
                summary=summary,
                payload=dict(payload),
            )
        )


class SchedulerWorker:
    """Claims and runs due jobs. Holds no authority: every call job passes the
    same gates an immediate call passes, at fire time."""

    def __init__(
        self,
        scheduler: Scheduler,
        call_service: CallService,
        approvals: ApprovalService,
        gate: CallGate,
        database: Database,
        emitter: ActivityEventEmitter,
        settings: Settings,
        state_machine: MissionStateMachine,
        *,
        after_call: Callable[[str], Awaitable[Any]] | None = None,
    ) -> None:
        self._scheduler = scheduler
        self._calls = call_service
        self._approvals = approvals
        self._gate = gate
        self._database = database
        self._emitter = emitter
        self._settings = settings
        self._machine = state_machine
        # Invoked with the mission id after a scheduled call is placed, so the
        # mission loop can react to the new evidence (wired to the Orchestrator).
        self._after_call = after_call

    # --- ticking ---------------------------------------------------------------------
    async def tick(self, now: datetime | None = None) -> list[JobResult]:
        return await self.run_due(now)

    async def run_due(self, now: datetime | None = None) -> list[JobResult]:
        moment = now or utcnow()
        results: list[JobResult] = []
        for job in await self._scheduler.due(moment):
            async with self._database.session() as session:
                owned = await ScheduledJobRepository(session).claim(job.id, moment)
            if not owned:
                continue  # another worker fired it
            try:
                result = await self._dispatch(job, moment)
            except Exception as exc:  # a job must never take the worker down
                logger.exception("scheduled job %s failed", job.id)
                result = JobResult(
                    job_id=job.id,
                    job_type=job.job_type,
                    status=ScheduledJobStatus.FAILED,
                    reason=f"{type(exc).__name__}: {exc}"[:500],
                )
            await self._finish(job, result)
            results.append(result)
        return results

    async def run_forever(self, stop: asyncio.Event) -> None:
        """Lifespan loop: tick, then sleep ``SCHEDULER_TICK_SECONDS`` or until stopped."""
        while not stop.is_set():
            try:
                await self.tick()
            except Exception:
                logger.exception("scheduler tick failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._settings.scheduler_tick_seconds)
            except TimeoutError:
                continue

    # --- dispatch ----------------------------------------------------------------------
    async def _dispatch(self, job: ScheduledJob, now: datetime) -> JobResult:
        if job.job_type in CALL_JOB_TYPES:
            return await self._fire_call(job, now)
        if job.job_type == ScheduledJobType.DEADLINE_CHECK.value:
            return await self._deadline_check(job)
        if job.job_type == ScheduledJobType.APPROVAL_EXPIRY.value:
            return await self._approval_expiry(job, now)
        return JobResult(
            job_id=job.id,
            job_type=job.job_type,
            status=ScheduledJobStatus.FAILED,
            reason=f"unknown job type {job.job_type!r}",
        )

    async def _fire_call(self, job: ScheduledJob, now: datetime) -> JobResult:
        def skipped(gate: str, detail: str) -> JobResult:
            return JobResult(
                job_id=job.id,
                job_type=job.job_type,
                status=ScheduledJobStatus.SKIPPED,
                reason=f"[{gate}] {detail}",
            )

        intent_id = str(job.payload.get(CALL_INTENT_JOB_KEY) or "")
        async with self._database.session() as session:
            intent = await CallIntentRepository(session).get(intent_id)
            mission = (
                None if intent is None else await MissionRepository(session).get(intent.mission_id)
            )
            already = bool(intent and await CallRunRepository(session).list_by_intent(intent.id))
        if intent is None or mission is None or mission.id != job.mission_id:
            return skipped(GATE_INTENT, "call intent not found for this mission")
        if already:
            return JobResult(
                job_id=job.id,
                job_type=job.job_type,
                status=ScheduledJobStatus.DONE,
                reason="intent already executed; nothing dialed",
            )
        # 1. Mission still live.
        if mission.status in TERMINAL_STATES:
            return skipped(GATE_MISSION_STATUS, f"mission is {mission.status.value}")
        # 2. Approval still APPROVED and unexpired.
        approval = await self._approvals.latest_for_intent(intent.id)
        if approval is None or approval.status is not ApprovalStatus.APPROVED:
            state = approval.status.value if approval else "absent"
            return skipped(GATE_APPROVAL, f"approval is {state}, not APPROVED")
        if approval.expires_at is not None and approval.expires_at <= now:
            return skipped(GATE_APPROVAL, "approval has expired")
        # 3. Every call gate, exactly as for an immediate call.
        try:
            await self._gate.check(
                intent,
                approval,
                self._settings,
                mission,
                now,
                simulated=self._calls.is_simulated,
            )
        except CallProviderError as exc:
            message = str(exc)
            gate = message[1 : message.index("]")] if message.startswith("[") else "gate"
            return skipped(gate, message.split("] ", 1)[-1])
        # 4. Re-enter call execution lawfully, or defer if the mission is mid-step.
        path = REENTRY_PATHS.get(mission.status)
        if path is None:
            await self._defer(job, now, f"mission is {mission.status.value}")
            return JobResult(
                job_id=job.id,
                job_type=job.job_type,
                status=ScheduledJobStatus.PENDING,
                reason=f"deferred: mission is {mission.status.value}",
            )
        for step in path:
            mission = await self._machine.propose_transition(
                mission, step, f"scheduled {job.job_type.lower()} job {job.id}"
            )
        result = await self._calls.execute_call(intent.id)
        await self._emit(
            mission.id,
            f"Scheduled call placed: {intent.purpose}",
            job_id=job.id,
            call_intent_id=intent.id,
            call_run_id=result.run.id,
            simulated=result.run.is_simulated,
        )
        if self._after_call is not None:
            # The call was placed and recorded; the job's outcome is settled.
            # A failure while resuming the mission loop is reported as an
            # event, never as a FAILED job that would misdescribe the dial.
            try:
                await self._after_call(mission.id)
            except Exception as exc:  # isolate the resume from the job outcome
                logger.exception("post-call resume failed for mission %s", mission.id)
                await self._emit(
                    mission.id,
                    "The scheduled call was placed and recorded, but resuming the mission "
                    f"afterwards failed: {type(exc).__name__}. The job is complete; the "
                    "mission needs a manual advance.",
                    job_id=job.id,
                    call_intent_id=intent.id,
                    call_run_id=result.run.id,
                    resume_error=type(exc).__name__,
                )
        return JobResult(
            job_id=job.id,
            job_type=job.job_type,
            status=ScheduledJobStatus.DONE,
            reason=f"call run {result.run.status.value}",
            call_run_id=result.run.id,
        )

    async def _deadline_check(self, job: ScheduledJob) -> JobResult:
        mission = await self._mission(job.mission_id)
        if mission is None or mission.status in TERMINAL_STATES:
            return JobResult(
                job_id=job.id,
                job_type=job.job_type,
                status=ScheduledJobStatus.SKIPPED,
                reason=f"[{GATE_MISSION_STATUS}] mission is "
                f"{mission.status.value if mission else 'missing'}",
            )
        ready = mission.status in (S.PLAN_OPTIONS_READY, S.USER_DECISION_PENDING)
        await self._emit(
            mission.id,
            f"Deadline reached: the mission is {mission.status.value}"
            + ("; options are ready." if ready else "; no plan options are ready yet."),
            job_id=job.id,
            status=mission.status.value,
            options_ready=ready,
            blocker=not ready,
        )
        return JobResult(
            job_id=job.id,
            job_type=job.job_type,
            status=ScheduledJobStatus.DONE,
            reason=f"mission is {mission.status.value}",
        )

    async def _approval_expiry(self, job: ScheduledJob, now: datetime) -> JobResult:
        approval_id = str(job.payload.get(APPROVAL_JOB_KEY) or "")
        try:
            expired = await self._approvals.expire(approval_id, now=now)
        except ApprovalNotFound:
            return JobResult(
                job_id=job.id,
                job_type=job.job_type,
                status=ScheduledJobStatus.SKIPPED,
                reason=f"[{GATE_APPROVAL}] approval not found",
            )
        if expired is None:
            return JobResult(
                job_id=job.id,
                job_type=job.job_type,
                status=ScheduledJobStatus.SKIPPED,
                reason=f"[{GATE_APPROVAL}] approval already decided or not yet due",
            )
        return JobResult(
            job_id=job.id,
            job_type=job.job_type,
            status=ScheduledJobStatus.DONE,
            reason="approval expired",
        )

    # --- persistence -----------------------------------------------------------------
    async def _defer(self, job: ScheduledJob, now: datetime, reason: str) -> None:
        async with self._database.session() as session:
            repo = ScheduledJobRepository(session)
            stored = await repo.get(job.id)
            if stored is None:
                return
            await repo.update(
                stored.model_copy(
                    update={
                        "status": ScheduledJobStatus.PENDING,
                        "status_reason": f"deferred: {reason}",
                        "due_at": now + timedelta(seconds=self._settings.scheduler_tick_seconds),
                        "updated_at": now,
                    }
                )
            )

    async def _finish(self, job: ScheduledJob, result: JobResult) -> None:
        if result.status is ScheduledJobStatus.PENDING:
            return  # deferred: _defer already released it
        async with self._database.session() as session:
            repo = ScheduledJobRepository(session)
            stored = await repo.get(job.id)
            if stored is None:
                return
            await repo.update(
                stored.model_copy(
                    update={
                        "status": result.status,
                        "status_reason": result.reason or None,
                        "updated_at": utcnow(),
                    }
                )
            )
        await self._emit(
            job.mission_id,
            f"Scheduled {job.job_type.replace('_', ' ').lower()} {result.status.value.lower()}"
            + (f": {result.reason}" if result.reason else "."),
            job_id=job.id,
            job_type=job.job_type,
            status=result.status.value,
            reason=result.reason,
            call_run_id=result.call_run_id,
        )

    async def _mission(self, mission_id: str) -> Mission | None:
        async with self._database.session() as session:
            return await MissionRepository(session).get(mission_id)

    async def _emit(self, mission_id: str, summary: str, **payload: object) -> None:
        await self._emitter.emit(
            ActivityEvent(
                mission_id=mission_id,
                event_type=ActivityEventType.SCHEDULER_EVENT,
                summary=summary,
                payload=dict(payload),
            )
        )
