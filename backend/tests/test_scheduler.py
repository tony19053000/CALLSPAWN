"""CS-045: the persisted scheduler — jobs survive restarts, cancellation, every gate at fire
time."""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from callswarm import scheduler as scheduler_pkg
from callswarm.approvals import ApprovalService
from callswarm.calls.fake import FakeCallProvider, FakeScript
from callswarm.calls.gates import CallGate
from callswarm.calls.service import CallService
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.models import (
    ActivityEventType,
    Approval,
    ApprovalStatus,
    AuthorityPolicy,
    CallAuthorizationState,
    CallIntent,
    CallRun,
    CallStatus,
    Mission,
    MissionStatus,
    ScheduledJobStatus,
    ScheduledJobType,
    SuppressionEntry,
    hash_phone,
    utcnow,
)
from callswarm.orchestrator.state_machine import MissionStateMachine
from callswarm.persistence import (
    ActivityEventRepository,
    ApprovalRepository,
    CallIntentRepository,
    CallRunRepository,
    Database,
    MissionRepository,
    MissionTransitionRepository,
    ScheduledJobRepository,
    SuppressionEntryRepository,
)
from callswarm.sanitize import Sanitizer
from callswarm.scheduler import REENTRY_PATHS, Scheduler, SchedulerWorker
from callswarm.scheduler.service import APPROVAL_JOB_KEY
from tests.conftest import TEST_PHONE, make_intent, persist_intent, set_mission_status

PAST = utcnow() - timedelta(minutes=1)
LONG_AGO = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.fixture
async def scheduler(
    database: Database, emitter: ActivityEventEmitter, state_machine: MissionStateMachine
) -> Scheduler:
    return Scheduler(database, emitter, state_machine)


@pytest.fixture
async def worker(
    scheduler: Scheduler,
    call_service: CallService,
    approval_service: ApprovalService,
    call_gate: CallGate,
    database: Database,
    emitter: ActivityEventEmitter,
    settings: Settings,
    state_machine: MissionStateMachine,
) -> SchedulerWorker:
    return SchedulerWorker(
        scheduler,
        call_service,
        approval_service,
        call_gate,
        database,
        emitter,
        settings,
        state_machine,
    )


async def approved_intent(
    database: Database, approval_service: ApprovalService, mission: Mission, **kw: Any
) -> tuple[CallIntent, Approval]:
    intent = await persist_intent(database, make_intent(mission.id, **kw))
    approval = await approval_service.request(intent)
    approval = await approval_service.decide(approval.id, "APPROVED", "tester")
    return intent, approval


async def job_status(database: Database, job_id: str) -> tuple[ScheduledJobStatus, str | None]:
    async with database.session() as session:
        job = await ScheduledJobRepository(session).get(job_id)
    assert job is not None
    return job.status, job.status_reason


async def runs_for(database: Database, mission_id: str) -> list[CallRun]:
    async with database.session() as session:
        return await CallRunRepository(session).list_by_mission(mission_id)


# --- scheduling and firing ---------------------------------------------------------------


async def test_schedule_validates_and_persists(scheduler: Scheduler, call_mission: Mission) -> None:
    with pytest.raises(ValueError):
        await scheduler.schedule(call_mission.id, "FOLLOW_UP_CALL", PAST, {})
    with pytest.raises(ValueError):
        await scheduler.schedule(call_mission.id, "DEADLINE_CHECK", datetime(2030, 1, 1))
    with pytest.raises(ValueError):
        await scheduler.schedule(call_mission.id, "SOMETHING_ELSE", PAST)
    with pytest.raises(KeyError):
        await scheduler.schedule("missing", "DEADLINE_CHECK", PAST)
    job = await scheduler.schedule(call_mission.id, ScheduledJobType.DEADLINE_CHECK, PAST)
    later = await scheduler.schedule(
        call_mission.id, "DEADLINE_CHECK", utcnow() + timedelta(days=1)
    )
    due = await scheduler.due()
    assert [j.id for j in due] == [job.id]
    assert {j.id for j in await scheduler.list_jobs(call_mission.id)} == {job.id, later.id}


async def test_follow_up_fires_through_execute_call_and_survives_restart(
    scheduler: Scheduler,
    call_service: CallService,
    approval_service: ApprovalService,
    call_gate: CallGate,
    database: Database,
    emitter: ActivityEventEmitter,
    settings: Settings,
    state_machine: MissionStateMachine,
    call_mission: Mission,
    fake_provider: FakeCallProvider,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission)
    job = await scheduler.schedule(
        call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id}
    )
    fake_provider.script(FakeScript(structured_result={"answer": "yes"}), intent_id=intent.id)
    # "Restart": a brand-new database handle and worker over the same file.
    reopened = Database(settings.database_url.get_secret_value())
    try:
        emitter2 = ActivityEventEmitter(reopened, Sanitizer())
        machine2 = MissionStateMachine(reopened, emitter2)
        approvals2 = ApprovalService(reopened, emitter2, settings, machine2)
        gate2 = CallGate(reopened, emitter2)
        provider2 = FakeCallProvider(gate2, settings, reopened)
        provider2.script(FakeScript(structured_result={"answer": "yes"}), intent_id=intent.id)
        calls2 = CallService(provider2, gate2, approvals2, reopened, emitter2, settings, machine2)
        worker2 = SchedulerWorker(
            Scheduler(reopened, emitter2, machine2),
            calls2,
            approvals2,
            gate2,
            reopened,
            emitter2,
            settings,
            machine2,
        )
        results = await worker2.tick()
    finally:
        await reopened.dispose()
    assert len(results) == 1 and results[0].status is ScheduledJobStatus.DONE
    assert results[0].call_run_id is not None
    assert await job_status(database, job.id) == (ScheduledJobStatus.DONE, "call run completed")
    runs = await runs_for(database, call_mission.id)
    assert len(runs) == 1 and runs[0].call_intent_id == intent.id and runs[0].is_simulated
    async with database.session() as session:
        mission = await MissionRepository(session).get(call_mission.id)
        events = await ActivityEventRepository(session).list_by_mission(call_mission.id)
    assert mission is not None and mission.status is MissionStatus.CALL_RESULT_RECEIVED
    assert any(e.summary.startswith("Scheduled call placed") for e in events)
    assert not any(TEST_PHONE in e.summary or TEST_PHONE in str(e.payload) for e in events)
    # A second tick finds nothing due and dials nothing.
    assert (
        await SchedulerWorker(
            scheduler,
            call_service,
            approval_service,
            call_gate,
            database,
            emitter,
            settings,
            state_machine,
        ).tick()
        == []
    )
    assert len(await runs_for(database, call_mission.id)) == 1


async def test_already_executed_intent_is_not_redialed(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    call_service: CallService,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission)
    await call_service.execute_call(intent.id)
    job = await scheduler.schedule(
        call_mission.id, "RETRY_CALL", PAST, {"call_intent_id": intent.id}
    )
    [result] = await worker.tick()
    assert result.status is ScheduledJobStatus.DONE and "already executed" in result.reason
    assert len(await runs_for(database, call_mission.id)) == 1
    assert (await job_status(database, job.id))[0] is ScheduledJobStatus.DONE


async def test_resume_failure_after_a_placed_call_keeps_the_job_done(
    scheduler: Scheduler,
    call_service: CallService,
    approval_service: ApprovalService,
    call_gate: CallGate,
    database: Database,
    emitter: ActivityEventEmitter,
    settings: Settings,
    state_machine: MissionStateMachine,
    call_mission: Mission,
    fake_provider: FakeCallProvider,
) -> None:
    """The dial happened and was recorded; a failure while resuming the
    mission loop afterwards is an event, not a FAILED job."""
    intent, _ = await approved_intent(database, approval_service, call_mission)
    job = await scheduler.schedule(
        call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id}
    )
    fake_provider.script(FakeScript(structured_result={"answer": "yes"}), intent_id=intent.id)
    resumed: list[str] = []

    async def broken_resume(mission_id: str) -> None:
        resumed.append(mission_id)
        raise RuntimeError("loop exploded")

    worker = SchedulerWorker(
        scheduler,
        call_service,
        approval_service,
        call_gate,
        database,
        emitter,
        settings,
        state_machine,
        after_call=broken_resume,
    )
    [result] = await worker.tick()
    assert resumed == [call_mission.id]
    assert result.status is ScheduledJobStatus.DONE and result.call_run_id is not None
    assert await job_status(database, job.id) == (ScheduledJobStatus.DONE, "call run completed")
    assert len(await runs_for(database, call_mission.id)) == 1
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(call_mission.id)
    resume_events = [e for e in events if e.payload.get("resume_error") == "RuntimeError"]
    assert len(resume_events) == 1
    assert "placed and recorded" in resume_events[0].summary
    assert resume_events[0].payload["job_id"] == job.id
    assert "loop exploded" not in resume_events[0].summary


def test_scheduler_package_never_touches_the_provider() -> None:
    """The scheduler dials only through ``CallService``; it never reaches
    for the provider, not even to read a flag."""
    package = Path(inspect.getfile(scheduler_pkg)).parent
    offenders = [
        f"{path.name}:{n}: {line.strip()}"
        for path in package.glob("*.py")
        for n, line in enumerate(path.read_text().splitlines(), start=1)
        if "provider." in line
    ]
    assert offenders == []


# --- every gate at fire time --------------------------------------------------------------


async def test_mission_no_longer_live_skips(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission)
    job = await scheduler.schedule(
        call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id}
    )
    await set_mission_status(database, call_mission, MissionStatus.BLOCKED)
    [result] = await worker.tick()
    assert result.status is ScheduledJobStatus.SKIPPED
    assert result.reason.startswith("[mission_status]")
    assert (await job_status(database, job.id))[0] is ScheduledJobStatus.SKIPPED
    assert await runs_for(database, call_mission.id) == []


@pytest.mark.parametrize("status", [ApprovalStatus.REJECTED, ApprovalStatus.PENDING])
async def test_approval_no_longer_approved_skips(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
    status: ApprovalStatus,
) -> None:
    intent, approval = await approved_intent(database, approval_service, call_mission)
    async with database.session() as session:
        await ApprovalRepository(session).update(approval.model_copy(update={"status": status}))
    await scheduler.schedule(call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id})
    [result] = await worker.tick()
    assert result.status is ScheduledJobStatus.SKIPPED and result.reason.startswith("[approval]")
    assert await runs_for(database, call_mission.id) == []


async def test_expired_approval_skips(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent, approval = await approved_intent(database, approval_service, call_mission)
    async with database.session() as session:
        await ApprovalRepository(session).update(
            approval.model_copy(update={"expires_at": utcnow() - timedelta(minutes=5)})
        )
    await scheduler.schedule(call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id})
    [result] = await worker.tick()
    assert result.status is ScheduledJobStatus.SKIPPED and "expired" in result.reason
    assert await runs_for(database, call_mission.id) == []


async def test_policy_suppression_quiet_hours_and_budget_gates(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission, region="SG")

    async def fire(now: datetime | None = None) -> str:
        # Due long ago, so it is due at whatever ``now`` the gate is probed with.
        await scheduler.schedule(
            call_mission.id, "FOLLOW_UP_CALL", LONG_AGO, {"call_intent_id": intent.id}
        )
        [result] = await worker.tick(now)
        assert result.status is ScheduledJobStatus.SKIPPED
        assert all(r.call_intent_id != intent.id for r in await runs_for(database, call_mission.id))
        return result.reason

    # Quiet hours in the recipient's region (23:00 Singapore).
    quiet = datetime(2026, 1, 1, 23, 0, tzinfo=ZoneInfo("Asia/Singapore"))
    assert (await fire(quiet)).startswith("[quiet_hours]")
    # Suppression added after approval.
    async with database.session() as session:
        await SuppressionEntryRepository(session).add(
            SuppressionEntry(phone_hash=hash_phone(TEST_PHONE), reason="opted out")
        )
    daytime = datetime(2026, 1, 1, 12, 0, tzinfo=ZoneInfo("Asia/Singapore"))
    assert (await fire(daytime)).startswith("[suppression]")
    async with database.session() as session:
        for entry in await SuppressionEntryRepository(session).list_all():
            await SuppressionEntryRepository(session).delete(entry.id)
    # Budget exhausted by calls placed meanwhile.
    async with database.session() as session:
        for _ in range(3):
            await CallRunRepository(session).add(
                CallRun(
                    mission_id=call_mission.id,
                    call_intent_id="other",
                    status=CallStatus.COMPLETED,
                    is_simulated=True,
                )
            )
    assert (await fire(daytime)).startswith("[budget]")
    async with database.session() as session:
        for run in await CallRunRepository(session).list_by_mission(call_mission.id):
            await CallRunRepository(session).delete(run.id)
    # Policy narrowed after approval.
    async with database.session() as session:
        await MissionRepository(session).update(
            call_mission.model_copy(
                update={"authority_policy": AuthorityPolicy(calls_allowed=False, max_call_count=3)}
            )
        )
    assert (await fire(daytime)).startswith("[policy]")
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(call_mission.id)
    skipped = [
        e
        for e in events
        if e.event_type is ActivityEventType.SCHEDULER_EVENT and "skipped" in e.summary
    ]
    assert len(skipped) == 4


# --- concurrency: two workers, one fire ---------------------------------------------------


async def test_conditional_claim_prevents_double_fire(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    call_service: CallService,
    approval_service: ApprovalService,
    call_gate: CallGate,
    database: Database,
    emitter: ActivityEventEmitter,
    settings: Settings,
    state_machine: MissionStateMachine,
    call_mission: Mission,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission)
    await scheduler.schedule(call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id})
    second = SchedulerWorker(
        scheduler,
        call_service,
        approval_service,
        call_gate,
        database,
        emitter,
        settings,
        state_machine,
    )
    now = utcnow()
    first_results, second_results = await asyncio.gather(worker.tick(now), second.tick(now))
    fired = [*first_results, *second_results]
    assert len(fired) == 1 and fired[0].status is ScheduledJobStatus.DONE
    assert len(await runs_for(database, call_mission.id)) == 1


async def test_claim_is_conditional_on_pending(
    scheduler: Scheduler, database: Database, call_mission: Mission
) -> None:
    job = await scheduler.schedule(call_mission.id, "DEADLINE_CHECK", PAST)
    async with database.session() as session:
        assert await ScheduledJobRepository(session).claim(job.id, utcnow()) is True
    async with database.session() as session:
        assert await ScheduledJobRepository(session).claim(job.id, utcnow()) is False


# --- re-entry and deferral -------------------------------------------------------------


def test_reentry_paths_are_table_legal_and_never_skip_authorization() -> None:
    for start, path in REENTRY_PATHS.items():
        if start is not MissionStatus.CALL_AUTHORIZED:
            assert path[-1] is MissionStatus.CALL_AUTHORIZED
        if start not in (MissionStatus.CALL_AUTHORIZED, MissionStatus.CALL_AUTHORIZATION_PENDING):
            assert MissionStatus.CALL_AUTHORIZATION_PENDING in path
    assert MissionStatus.RESEARCH_RUNNING not in REENTRY_PATHS
    assert MissionStatus.BLOCKED not in REENTRY_PATHS


async def test_follow_up_after_options_reenters_the_loop_lawfully(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission)
    await set_mission_status(database, call_mission, MissionStatus.PLAN_OPTIONS_READY)
    await scheduler.schedule(call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id})
    [result] = await worker.tick()
    assert result.status is ScheduledJobStatus.DONE
    async with database.session() as session:
        history = await MissionTransitionRepository(session).list_by_mission(call_mission.id)
        mission = await MissionRepository(session).get(call_mission.id)
    assert [t.to_status for t in history] == [
        MissionStatus.MISSION_REVISION_RUNNING,
        MissionStatus.CALL_SELECTION_RUNNING,
        MissionStatus.CALL_PLAN_READY,
        MissionStatus.CALL_AUTHORIZATION_PENDING,
        MissionStatus.CALL_AUTHORIZED,
        MissionStatus.CALL_EXECUTION_RUNNING,
        MissionStatus.CALL_RESULT_RECEIVED,
    ]
    assert mission is not None and mission.status is MissionStatus.CALL_RESULT_RECEIVED


async def test_mid_step_mission_defers_the_job(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent, _ = await approved_intent(database, approval_service, call_mission)
    await set_mission_status(database, call_mission, MissionStatus.RESEARCH_RUNNING)
    job = await scheduler.schedule(
        call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": intent.id}
    )
    [result] = await worker.tick()
    assert result.status is ScheduledJobStatus.PENDING and "deferred" in result.reason
    status, reason = await job_status(database, job.id)
    assert (
        status is ScheduledJobStatus.PENDING and reason == "deferred: mission is RESEARCH_RUNNING"
    )
    assert await scheduler.due() == []  # pushed out by one tick
    assert await runs_for(database, call_mission.id) == []


# --- other job types -------------------------------------------------------------------


async def test_deadline_check_and_approval_expiry(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    intent = await persist_intent(database, make_intent(call_mission.id))
    approval = await approval_service.request(intent)
    await scheduler.schedule(call_mission.id, "DEADLINE_CHECK", PAST)
    await scheduler.schedule(
        call_mission.id, "APPROVAL_EXPIRY", PAST, {APPROVAL_JOB_KEY: approval.id}
    )
    results = await worker.tick()
    by_type = {r.job_type: r for r in results}
    assert by_type["DEADLINE_CHECK"].status is ScheduledJobStatus.DONE
    # Not yet due: the approval stays PENDING and the job is SKIPPED with the reason.
    assert by_type["APPROVAL_EXPIRY"].status is ScheduledJobStatus.SKIPPED
    async with database.session() as session:
        stored = await ApprovalRepository(session).get(approval.id)
    assert stored is not None and stored.status is ApprovalStatus.PENDING
    await scheduler.schedule(
        call_mission.id, "APPROVAL_EXPIRY", PAST, {APPROVAL_JOB_KEY: approval.id}
    )
    [expiry] = await worker.tick(utcnow() + timedelta(days=1))
    assert expiry.status is ScheduledJobStatus.DONE
    async with database.session() as session:
        stored = await ApprovalRepository(session).get(approval.id)
        intent_row = await CallIntentRepository(session).get(intent.id)
    assert stored is not None and stored.status is ApprovalStatus.EXPIRED
    assert intent_row is not None
    assert intent_row.authorization_state is CallAuthorizationState.EXPIRED


async def test_run_forever_ticks_until_stopped(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    database: Database,
    call_mission: Mission,
    settings: Settings,
) -> None:
    job = await scheduler.schedule(call_mission.id, "DEADLINE_CHECK", PAST)
    stop = asyncio.Event()
    task = asyncio.create_task(worker.run_forever(stop))
    for _ in range(50):
        await asyncio.sleep(0.02)
        if (await job_status(database, job.id))[0] is ScheduledJobStatus.DONE:
            break
    stop.set()
    await asyncio.wait_for(task, timeout=5)
    assert (await job_status(database, job.id))[0] is ScheduledJobStatus.DONE


# --- cancellation ------------------------------------------------------------------------


async def test_cancel_mission_cancels_unfired_jobs_and_unexecuted_intents(
    scheduler: Scheduler,
    worker: SchedulerWorker,
    call_service: CallService,
    approval_service: ApprovalService,
    database: Database,
    call_mission: Mission,
) -> None:
    placed, _ = await approved_intent(database, approval_service, call_mission)
    await call_service.execute_call(placed.id)
    pending, _ = await approved_intent(
        database, approval_service, call_mission, phone="+15550000456"
    )
    job = await scheduler.schedule(
        call_mission.id, "FOLLOW_UP_CALL", PAST, {"call_intent_id": pending.id}
    )
    done = await scheduler.schedule(call_mission.id, "DEADLINE_CHECK", PAST)
    await worker.tick()  # the deadline check runs; the follow-up is blocked by state
    result = await scheduler.cancel_mission(call_mission.id)
    assert result.mission_status is MissionStatus.CANCELED
    assert result.canceled_intents == [pending.id]
    assert result.already_executed == 1
    async with database.session() as session:
        mission = await MissionRepository(session).get(call_mission.id)
        jobs = {
            j.id: j for j in await ScheduledJobRepository(session).list_by_mission(call_mission.id)
        }
        intent = await CallIntentRepository(session).get(pending.id)
    assert mission is not None and mission.status is MissionStatus.CANCELED
    assert intent is not None and intent.authorization_state is CallAuthorizationState.BLOCKED
    assert jobs[done.id].status is not ScheduledJobStatus.CANCELED
    assert job.id in result.canceled_jobs or jobs[job.id].status is ScheduledJobStatus.CANCELED
    # Nothing fires afterwards, and the placed call is still exactly one run.
    assert await worker.tick() == []
    assert len(await runs_for(database, call_mission.id)) == 1


async def test_cancel_endpoint(llm_app: FastAPI, llm_client: AsyncClient) -> None:
    database: Database = llm_app.state.database
    async with database.session() as session:
        mission = await MissionRepository(session).add(
            Mission(user_goal="cancel me", status=MissionStatus.RESEARCH_RUNNING)
        )
    response = await llm_client.post(f"/api/missions/{mission.id}/cancel")
    assert response.status_code == 200
    body = response.json()
    assert body["mission_status"] == "CANCELED" and body["canceled_jobs"] == []
    assert (await llm_client.post("/api/missions/nope/cancel")).status_code == 404
    # Canceling a terminal mission is a no-op that reports its status.
    again = await llm_client.post(f"/api/missions/{mission.id}/cancel")
    assert again.status_code == 200 and again.json()["mission_status"] == "CANCELED"
