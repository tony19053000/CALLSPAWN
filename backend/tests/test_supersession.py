"""Audit correction C-2: a later phone statement from the *same recipient*
(negotiation round, follow-up) supersedes the earlier one instead of
conflicting with it; anything else still conflicts, and the history stays."""

from __future__ import annotations

from typing import Any

import pytest

from callswarm.approvals import ApprovalService
from callswarm.calls.fake import FakeCallProvider, FakeScript
from callswarm.calls.patterns import COUNTER_OFFER_FIELD, PatternRunner
from callswarm.calls.schema import with_contact_again
from callswarm.calls.service import CallService, recipient_hash_of, run_id_of
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.evidence import EvidenceEngine
from callswarm.models import (
    ActivityEventType,
    CallIntent,
    CallPattern,
    CallRecipient,
    CandidateEntity,
    EvidenceClaim,
    EvidenceStatus,
    Mission,
    SourceType,
    hash_phone,
)
from callswarm.optimizer import cost_figure
from callswarm.persistence import (
    ActivityEventRepository,
    CallIntentRepository,
    Database,
    EvidenceClaimRepository,
)
from tests.conftest import TEST_PHONE, TEST_PHONE_2, daytime_region, make_intent
from tests.test_calls_patterns import candidate_for, intent_for, mission_with
from tests.test_calls_provider import NOT_ASKED, approved

PRICE = "quoted_price"


@pytest.fixture
async def runner(
    call_service: CallService,
    approval_service: ApprovalService,
    database: Database,
    emitter: ActivityEventEmitter,
    settings: Settings,
) -> PatternRunner:
    return PatternRunner(call_service, approval_service, database, emitter, settings)


@pytest.fixture
async def engine(database: Database, emitter: ActivityEventEmitter) -> EvidenceEngine:
    return EvidenceEngine(database, emitter)


QUOTE_SCHEMA: dict[str, Any] = with_contact_again(
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["answer_status", PRICE],
        "properties": {
            "answer_status": {"type": "string", "enum": ["yes", "no", "unknown"]},
            PRICE: {"type": "number"},
        },
    }
)


async def quote_intent(
    database: Database,
    mission: Mission,
    pattern: CallPattern,
    candidate: CandidateEntity,
    *,
    phones: tuple[str, ...] = (TEST_PHONE,),
) -> CallIntent:
    intent = await intent_for(database, mission, pattern, entity_id=candidate.id, phones=phones)
    async with database.session() as session:
        intent = await CallIntentRepository(session).update(
            intent.model_copy(update={"result_schema": QUOTE_SCHEMA})
        )
    await approved(database, intent)
    return intent


async def price_claims(database: Database, mission_id: str) -> list[EvidenceClaim]:
    async with database.session() as session:
        claims = await EvidenceClaimRepository(session).list_by_mission(mission_id)
    return sorted((c for c in claims if c.predicate == PRICE), key=lambda c: (c.timestamp, c.id))


async def two_calls(
    runner: PatternRunner,
    fake_provider: FakeCallProvider,
    database: Database,
    second_pattern: CallPattern,
    *,
    second_phones: tuple[str, ...] = (TEST_PHONE,),
    second_price: float = 105000,
) -> tuple[Mission, CandidateEntity, list[EvidenceClaim]]:
    mission = await mission_with(
        database, negotiation_allowed=True, confirmation_calls_allowed=True
    )
    candidate = await candidate_for(database, mission)
    first = await quote_intent(database, mission, CallPattern.ONE_SHOT, candidate)
    fake_provider.script(
        FakeScript(structured_result={"answer_status": "yes", PRICE: 115000, **NOT_ASKED}),
        intent_id=first.id,
    )
    outcome = await runner.run(first, advance_mission=False)
    assert outcome.status == "completed" and outcome.dialed
    second = await quote_intent(database, mission, second_pattern, candidate, phones=second_phones)
    result: dict[str, Any] = {"answer_status": "yes", PRICE: second_price, **NOT_ASKED}
    if second_pattern is CallPattern.NEGOTIATION_ROUND:
        result[COUNTER_OFFER_FIELD] = "improved"
    fake_provider.script(FakeScript(structured_result=result), intent_id=second.id)
    outcome = await runner.run(second, advance_mission=False)
    assert outcome.status == "completed" and outcome.dialed, outcome.reason
    return mission, candidate, await price_claims(database, mission.id)


async def test_negotiation_with_the_same_recipient_supersedes_the_earlier_quote(
    runner: PatternRunner, fake_provider: FakeCallProvider, database: Database
) -> None:
    mission, candidate, quotes = await two_calls(
        runner, fake_provider, database, CallPattern.NEGOTIATION_ROUND
    )
    older, newer = quotes
    assert older.value == 115000 and newer.value == 105000
    assert older.evidence_status is EvidenceStatus.STALE
    assert older.superseded_by == newer.id
    assert older.conflicts == [] and newer.conflicts == []
    assert newer.evidence_status is EvidenceStatus.PHONE_SUPPORTED
    assert newer.superseded_by is None
    # The plan prices at the negotiated figure, not the higher earlier one.
    figure = cost_figure(candidate, quotes)
    assert figure.value == 105000 and figure.claim_ids == [newer.id]
    assert figure.status is EvidenceStatus.PHONE_SUPPORTED and figure.uncertainty is None
    async with database.session() as session:
        events = await ActivityEventRepository(session).list_by_mission(mission.id)
    supersessions = [
        e
        for e in events
        if e.event_type is ActivityEventType.EVIDENCE_UPDATE and "older_claim_id" in e.payload
    ]
    # One per restated predicate (quoted_price and answer_status), none for
    # the counter-offer field that only the second call carried.
    assert len(supersessions) == 2
    price_event = next(e for e in supersessions if e.payload["older_claim_id"] == older.id)
    assert price_event.payload["newer_claim_id"] == newer.id
    assert "kept as STALE" in price_event.summary
    # Recipients were compared by hash: no raw number anywhere in the record.
    assert not any(TEST_PHONE in e.summary or TEST_PHONE in str(e.payload) for e in events)


async def test_negotiation_with_a_different_recipient_still_conflicts(
    runner: PatternRunner, fake_provider: FakeCallProvider, database: Database
) -> None:
    _, candidate, quotes = await two_calls(
        runner,
        fake_provider,
        database,
        CallPattern.NEGOTIATION_ROUND,
        second_phones=(TEST_PHONE_2,),
    )
    older, newer = quotes
    assert older.evidence_status is EvidenceStatus.CONFLICTED
    assert newer.evidence_status is EvidenceStatus.CONFLICTED
    assert older.conflicts == [newer.id] and newer.conflicts == [older.id]
    assert older.superseded_by is None
    # Unchanged pricing rule: a conflicted group prices at the higher value.
    assert cost_figure(candidate, quotes).value == 115000


async def test_verification_mismatch_with_the_same_recipient_stays_conflicted(
    runner: PatternRunner, fake_provider: FakeCallProvider, database: Database
) -> None:
    _, _, quotes = await two_calls(runner, fake_provider, database, CallPattern.VERIFICATION)
    older, newer = quotes
    assert older.evidence_status is EvidenceStatus.CONFLICTED
    assert newer.evidence_status is EvidenceStatus.CONFLICTED
    assert older.superseded_by is None


async def test_trace_shows_both_rows_and_the_current_status(
    runner: PatternRunner,
    fake_provider: FakeCallProvider,
    database: Database,
    engine: EvidenceEngine,
) -> None:
    mission, _, quotes = await two_calls(
        runner, fake_provider, database, CallPattern.NEGOTIATION_ROUND
    )
    trace = await engine.trace(mission.id, "Option A", PRICE)
    assert [s.claim_id for s in trace.steps] == [quotes[0].id, quotes[1].id]
    assert [s.value for s in trace.steps] == [115000, 105000]
    assert trace.steps[0].evidence_status is EvidenceStatus.STALE
    assert trace.steps[0].superseded_by == quotes[1].id
    assert trace.steps[0].status_reason and "negotiation round" in trace.steps[0].status_reason
    assert trace.current_status is EvidenceStatus.PHONE_SUPPORTED
    assert trace.contains_simulated_or_fixture


# --- the engine's own rules ---------------------------------------------------------------


def _claim(mission_id: str, value: Any, source: SourceType, reference: str) -> EvidenceClaim:
    return EvidenceClaim(
        mission_id=mission_id,
        subject="Option A",
        predicate=PRICE,
        value=value,
        source_type=source,
        source_reference=reference,
    )


async def test_supersede_refuses_a_web_claim_and_mismatched_groups(
    engine: EvidenceEngine, database: Database, mission: Mission
) -> None:
    web = (await engine.ingest([_claim(mission.id, 1, SourceType.WEB, "artifact:a")], "a")).claims
    phone = (
        await engine.ingest([_claim(mission.id, 2, SourceType.PHONE, "call_run:r1")], "r1")
    ).claims
    later = (
        await engine.ingest([_claim(mission.id, 3, SourceType.PHONE, "call_run:r2")], "r2")
    ).claims
    other = (
        await engine.ingest(
            [
                EvidenceClaim(
                    mission_id=mission.id,
                    subject="Option A",
                    predicate="capacity",
                    value=9,
                    source_type=SourceType.PHONE,
                    source_reference="call_run:r3",
                )
            ],
            "r3",
        )
    ).claims
    with pytest.raises(ValueError, match="phone or simulated"):
        await engine.supersede(mission.id, web[0].id, later[0].id, "test")
    with pytest.raises(ValueError, match="same subject and predicate"):
        await engine.supersede(mission.id, phone[0].id, other[0].id, "test")
    with pytest.raises(ValueError, match="reason"):
        await engine.supersede(mission.id, phone[0].id, later[0].id, "  ")
    with pytest.raises(ValueError, match="itself"):
        await engine.supersede(mission.id, phone[0].id, phone[0].id, "test")
    with pytest.raises(KeyError):
        await engine.supersede(mission.id, "missing", later[0].id, "test")
    # Nothing above changed a row: the three-way conflict is intact.
    async with database.session() as session:
        claims = {
            c.id: c for c in await EvidenceClaimRepository(session).list_by_mission(mission.id)
        }
    assert all(
        claims[c.id].evidence_status is EvidenceStatus.CONFLICTED for c in (*web, *phone, *later)
    )
    # A lawful supersession: the phone claim yields to the later phone claim;
    # the web claim still conflicts with the survivor, as a page and a call are
    # different sources.
    stale = await engine.supersede(mission.id, phone[0].id, later[0].id, "same source, later")
    assert stale.evidence_status is EvidenceStatus.STALE and stale.superseded_by == later[0].id
    again = await engine.supersede(mission.id, phone[0].id, later[0].id, "same source, later")
    assert again.id == stale.id  # idempotent
    async with database.session() as session:
        claims = {
            c.id: c for c in await EvidenceClaimRepository(session).list_by_mission(mission.id)
        }
    assert claims[later[0].id].evidence_status is EvidenceStatus.CONFLICTED
    assert claims[later[0].id].conflicts == [web[0].id]
    assert claims[web[0].id].conflicts == [later[0].id]
    with pytest.raises(ValueError, match="not active"):
        await engine.supersede(mission.id, phone[0].id, web[0].id, "already stale")


def test_recipient_hash_and_run_id_helpers(mission: Mission) -> None:
    intent = make_intent(mission.id).model_copy(
        update={
            "recipients": [
                CallRecipient(phone_e164=TEST_PHONE, region=daytime_region(), entity_id="e1"),
                CallRecipient(phone_e164=TEST_PHONE_2, region=daytime_region()),
            ]
        }
    )
    task_level = _claim(mission.id, 1, SourceType.PHONE, "call_run:r1")
    by_entity = _claim(mission.id, 1, SourceType.PHONE, "call_run:r1;recipient:e1")
    by_index = _claim(mission.id, 1, SourceType.PHONE, "call_run:r1;recipient:recipient-1")
    unknown = _claim(mission.id, 1, SourceType.PHONE, "call_run:r1;recipient:nobody")
    assert recipient_hash_of(intent, task_level) == hash_phone(TEST_PHONE)
    assert recipient_hash_of(intent, by_entity) == hash_phone(TEST_PHONE)
    assert recipient_hash_of(intent, by_index) == hash_phone(TEST_PHONE_2)
    assert recipient_hash_of(intent, unknown) is None
    assert TEST_PHONE not in (recipient_hash_of(intent, task_level) or "")
    assert run_id_of(task_level) == "r1" and run_id_of(by_index) == "r1"
    assert run_id_of(_claim(mission.id, 1, SourceType.WEB, "artifact:a")) is None
    assert run_id_of(_claim(mission.id, 1, SourceType.PHONE, "call_run:")) is None
