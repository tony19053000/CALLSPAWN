"""Provider selection and call execution (CS-031 / CS-034 / CS-032 / CS-036).

``select_call_provider`` honours ``CALL_PROVIDER``: ``fake`` builds the
:class:`FakeCallProvider`; ``calle`` builds :class:`CalleProvider`, which
raises :class:`CallProviderNotAvailable` without ``CALLE_API_KEY``. It never
falls back — a fake call presented as real is worse than a hard startup error.

``CallService.execute_call(intent_id)`` is the one path from an authorized
intent to evidence:

    load intent, latest approval, mission
    → gate pre-check (raises cleanly; mission stays CALL_AUTHORIZED)
    → provider.plan_call → provider.authorize
    → mission CALL_AUTHORIZED → CALL_EXECUTION_RUNNING
    → provider.execute (the gate runs again inside the provider)
        ambiguous create → provider.reconcile (identical replay, never a
        fresh POST); an unrecoverable error → mission BLOCKED
    → persist CallRun, count it against the budget
    → terminal run: mission → CALL_RESULT_RECEIVED, result → EvidenceClaims
    → non-terminal run (webhook mode): mission stays CALL_EXECUTION_RUNNING
      and ``finalize_run`` completes it later from a re-read of the
      authoritative state (webhook receiver or poller)

After a ``NEGOTIATION_ROUND`` or ``FOLLOW_UP`` run, an earlier active phone
claim on the same subject and predicate whose call went to the **same
recipient** (compared by phone hash, never by number) is superseded: it stays
as ``STALE`` with ``superseded_by`` and the new statement stands alone. A
prior claim from a different recipient, from the web or from a fixture keeps
conflicting; verification and clarification runs never supersede.

Claims from a simulated run are ``source_type=SIMULATED``; from a real run
``PHONE``. Either way the status is ``PHONE_SUPPORTED``: a phone claim records
what was *said*, never verified truth. A ``structured_result`` of ``None``
yields no attribute claims (gaps stay ``UNKNOWN``); the summary and
``evidence[]`` are stored as low-confidence claims labelled as such. Per
recipient results of a fan-out call become claims for that recipient's
candidate.

The required ``contact_again`` result field (``calls/schema.py``) is never a
claim about the entity. A ``"no"`` writes one :class:`SuppressionEntry` for
that recipient's phone hash (once; entries are mission-independent) and emits
one number-free event; the suppression gate then refuses every later intent to
that number, in any mission.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from callswarm.approvals import ApprovalService
from callswarm.calls.calle import AmbiguousCreate, CalleProvider
from callswarm.calls.fake import FakeCallProvider
from callswarm.calls.gates import CallGate
from callswarm.calls.provider import (
    NON_TERMINAL_STATUSES,
    CallExecutionProvider,
    CallProviderError,
    CallProviderNotAvailable,
)
from callswarm.calls.schema import (
    CONTACT_AGAIN_FIELD,
    CONTACT_AGAIN_NO,
    validate_result_against_schema,
)
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.evidence import EvidenceEngine
from callswarm.evidence.engine import (
    ACTIVE_STATUSES,
    PHONE_TYPES,
    RECIPIENT_HASH_QUALIFIER,
    group_key,
    is_attribute_claim,
)
from callswarm.models import (
    ActivityEvent,
    ActivityEventType,
    CallBudget,
    CallIntent,
    CallPattern,
    CallRecipient,
    CallRun,
    CallStatus,
    DomainModel,
    EvidenceClaim,
    EvidenceStatus,
    Mission,
    MissionStatus,
    SourceType,
    SuppressionEntry,
    WebhookEventType,
    hash_phone,
    utcnow,
)
from callswarm.orchestrator.state_machine import MissionStateMachine
from callswarm.persistence import (
    CallIntentRepository,
    CallRunRepository,
    CandidateEntityRepository,
    Database,
    EvidenceClaimRepository,
    MissionRepository,
    SuppressionEntryRepository,
)
from callswarm.sanitize import mask_phones

logger = logging.getLogger(__name__)

UNKNOWN_VALUE = "unknown"
SUPPRESSION_REASON_DECLINED = "recipient declined further contact on a call"
SUPPRESSION_SCOPE_GLOBAL = "GLOBAL"
SUMMARY_PREDICATE = "call_summary"
EVIDENCE_PREDICATE = "call_evidence"
LOW_CONFIDENCE_LABEL = "low-confidence"


def select_call_provider(
    settings: Settings, database: Database, emitter: ActivityEventEmitter
) -> CallExecutionProvider:
    """Build the configured provider or raise. Never silently substitutes fake."""
    gate = CallGate(database, emitter)
    if settings.call_provider == "fake":
        return FakeCallProvider(gate, settings, database)
    if settings.call_provider == "calle":
        # Raises CallProviderNotAvailable without CALLE_API_KEY. Live dialing
        # still needs CALLE_LIVE_CALLS_ENABLED=true and an APPROVED approval.
        return CalleProvider(gate, settings, database)
    raise CallProviderNotAvailable(f"unknown CALL_PROVIDER {settings.call_provider!r}")


# Patterns in which a later statement from the same recipient replaces the
# earlier one. Verification and clarification compare; they never replace.
SUPERSEDING_PATTERNS: frozenset[CallPattern] = frozenset(
    {CallPattern.NEGOTIATION_ROUND, CallPattern.FOLLOW_UP}
)
CALL_RUN_REFERENCE_PREFIX = "call_run:"
RECIPIENT_QUALIFIER = "recipient:"


class CallExecutionResult(DomainModel):
    run: CallRun
    claims: list[EvidenceClaim] = Field(default_factory=list)
    result_validation_failed: bool = False
    superseded_claim_ids: list[str] = Field(
        default_factory=list,
        description="Earlier claims from the same recipient marked STALE by this run",
    )
    pending: bool = Field(
        default=False,
        description="The run is queued or in progress; the terminal result arrives later",
    )


def _flatten(value: Any) -> Any:
    """Claim values are JSON scalars or JSON text for structures."""
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _structured_claims(
    run: CallRun,
    structured: dict[str, Any],
    subject: str,
    entity_id: str | None,
    source_type: SourceType,
    reference: str,
) -> list[EvidenceClaim]:
    claims: list[EvidenceClaim] = []
    for key, value in structured.items():
        if value is None or (isinstance(value, str) and value.strip().lower() == UNKNOWN_VALUE):
            continue
        if key == CONTACT_AGAIN_FIELD:
            # An opt-out is a fact about contacting the recipient, not about
            # the entity; it becomes a suppression entry, never a claim.
            continue
        claims.append(
            EvidenceClaim(
                mission_id=run.mission_id,
                subject=subject,
                predicate=key,
                value=_flatten(value),
                source_type=source_type,
                source_reference=reference,
                evidence_status=EvidenceStatus.PHONE_SUPPORTED,
                entity_id=entity_id,
            )
        )
    return claims


def _recipient_entity(intent: CallIntent, recipient_ref: str) -> str | None:
    for index, recipient in enumerate(intent.recipients):
        if recipient_ref in (recipient.entity_id, f"recipient-{index}"):
            return recipient.entity_id
    return None


def run_id_of(claim: EvidenceClaim) -> str | None:
    """The call run a claim came from, or ``None`` for any other source."""
    base = claim.source_reference.split(";", 1)[0].strip()
    if not base.startswith(CALL_RUN_REFERENCE_PREFIX):
        return None
    return base[len(CALL_RUN_REFERENCE_PREFIX) :] or None


def _recipient_by_ref(intent: CallIntent, ref: str) -> CallRecipient | None:
    return next(
        (
            r
            for index, r in enumerate(intent.recipients)
            if ref in (r.entity_id, f"recipient-{index}")
        ),
        None,
    )


def _declined_contact(structured: dict[str, Any] | None) -> bool:
    if not structured:
        return False
    value = structured.get(CONTACT_AGAIN_FIELD)
    return isinstance(value, str) and value.strip().lower() == CONTACT_AGAIN_NO


def opted_out_recipients(run: CallRun, intent: CallIntent) -> list[CallRecipient]:
    """Recipients whose result says ``contact_again: "no"``. Pure.

    A per-recipient result names its recipient; the task-level result is
    attributed to the first recipient only when the intent has a single
    recipient (for a fan-out the task-level result is not recipient-specific).
    Each recipient appears at most once.
    """
    seen: set[str] = set()
    declined: list[CallRecipient] = []

    def add(recipient: CallRecipient | None) -> None:
        if recipient is not None and recipient.phone_e164 not in seen:
            seen.add(recipient.phone_e164)
            declined.append(recipient)

    if len(intent.recipients) == 1 and _declined_contact(run.structured_result):
        add(intent.recipients[0])
    for result in run.recipient_results:
        if _declined_contact(result.structured_result):
            add(_recipient_by_ref(intent, result.recipient_ref))
    return declined


def _with_recipient_hash(reference: str, recipient: CallRecipient | None) -> str:
    """Append the recipient's phone hash so the evidence engine can treat the
    recipient — not the call run — as the source. Never the number."""
    if recipient is None:
        return reference
    return f"{reference};{RECIPIENT_HASH_QUALIFIER}{hash_phone(recipient.phone_e164)}"


def recipient_hash_of(intent: CallIntent, claim: EvidenceClaim) -> str | None:
    """The phone hash of the recipient a call claim is about: the one named
    by a ``;recipient:<ref>`` qualifier, else the first recipient (task-level
    results describe recipient 0's candidate). Hashes only — a raw number
    never leaves the intent."""
    recipient = intent.recipients[0] if intent.recipients else None
    for qualifier in claim.source_reference.split(";")[1:]:
        part = qualifier.strip()
        if part.startswith(RECIPIENT_QUALIFIER):
            ref = part[len(RECIPIENT_QUALIFIER) :]
            recipient = _recipient_by_ref(intent, ref)
            break
    return None if recipient is None else hash_phone(recipient.phone_e164)


def claims_from_run(
    run: CallRun,
    intent: CallIntent,
    subject: str,
    *,
    result_valid: bool,
    recipient_subjects: Mapping[str, str] | None = None,
) -> list[EvidenceClaim]:
    """Convert a terminal run into claims. Pure; used by the service and tests.

    Task-level ``structured_result`` fields become claims about ``subject``
    (the first recipient's candidate). Per-recipient ``structured_result``
    fields (fan-out) become claims about that recipient's candidate, whose
    subject comes from ``recipient_subjects`` keyed by ``recipient_ref``.
    Every attribute claim carries a ``recipient_hash`` qualifier so the
    evidence engine counts the recipient, not the run, as the source.
    """
    source_type = SourceType.SIMULATED if run.is_simulated else SourceType.PHONE
    reference = f"call_run:{run.id}"
    first = intent.recipients[0] if intent.recipients else None
    entity_id = first.entity_id if first is not None else None
    claims: list[EvidenceClaim] = []
    if run.structured_result is not None and result_valid:
        claims.extend(
            _structured_claims(
                run,
                run.structured_result,
                subject,
                entity_id,
                source_type,
                _with_recipient_hash(reference, first),
            )
        )
    subjects = recipient_subjects or {}
    for recipient in run.recipient_results:
        if recipient.structured_result is None:
            continue
        if intent.recipient_result_schema and validate_result_against_schema(
            recipient.structured_result, intent.recipient_result_schema
        ):
            continue
        if not intent.recipient_result_schema and recipient.structured_result == (
            run.structured_result
        ):
            # The fake provider echoes the task-level result on recipient 0.
            continue
        claims.extend(
            _structured_claims(
                run,
                recipient.structured_result,
                subjects.get(recipient.recipient_ref, subject),
                _recipient_entity(intent, recipient.recipient_ref),
                source_type,
                _with_recipient_hash(
                    f"{reference};{RECIPIENT_QUALIFIER}{recipient.recipient_ref}",
                    _recipient_by_ref(intent, recipient.recipient_ref),
                ),
            )
        )
    if run.summary.strip():
        claims.append(
            EvidenceClaim(
                mission_id=run.mission_id,
                subject=subject,
                predicate=SUMMARY_PREDICATE,
                value=mask_phones(run.summary),
                source_type=source_type,
                source_reference=f"{reference};{LOW_CONFIDENCE_LABEL}",
                evidence_status=EvidenceStatus.UNKNOWN,
                entity_id=entity_id,
            )
        )
    for item in run.evidence:
        if not item.strip():
            continue
        claims.append(
            EvidenceClaim(
                mission_id=run.mission_id,
                subject=subject,
                predicate=EVIDENCE_PREDICATE,
                value=mask_phones(item),
                source_type=source_type,
                source_reference=f"{reference};{LOW_CONFIDENCE_LABEL}",
                evidence_status=EvidenceStatus.UNKNOWN,
                entity_id=entity_id,
            )
        )
    return claims


class CallService:
    def __init__(
        self,
        provider: CallExecutionProvider,
        gate: CallGate,
        approvals: ApprovalService,
        database: Database,
        emitter: ActivityEventEmitter,
        settings: Settings,
        state_machine: MissionStateMachine,
        evidence: EvidenceEngine | None = None,
    ) -> None:
        self.provider = provider
        self._gate = gate
        self._approvals = approvals
        self._database = database
        self._emitter = emitter
        self._settings = settings
        self._machine = state_machine
        # The only way call results become claims: the engine reconciles them
        # against prior evidence and never assigns a verified-truth status.
        self._evidence = evidence or EvidenceEngine(database, emitter)

    @property
    def is_simulated(self) -> bool:
        """Whether every call this service places is simulated (fake provider)."""
        return self.provider.is_simulated

    async def _emit(self, mission_id: str, summary: str, **payload: object) -> None:
        await self._emitter.emit(
            ActivityEvent(
                mission_id=mission_id,
                event_type=ActivityEventType.CALL_EVENT,
                summary=summary,
                payload=dict(payload),
            )
        )

    async def _load(self, intent_id: str) -> tuple[CallIntent, Mission]:
        async with self._database.session() as session:
            intent = await CallIntentRepository(session).get(intent_id)
            if intent is None:
                raise KeyError(f"call intent {intent_id!r} not found")
            mission = await MissionRepository(session).get(intent.mission_id)
        if mission is None:
            raise KeyError(f"mission {intent.mission_id!r} not found")
        return intent, mission

    async def _subjects_for(self, intent: CallIntent) -> tuple[str, dict[str, str]]:
        """The task-level subject plus a ``recipient_ref → subject`` map."""
        by_ref: dict[str, str] = {}
        async with self._database.session() as session:
            candidates = CandidateEntityRepository(session)
            for index, recipient in enumerate(intent.recipients):
                ref = recipient.entity_id or f"recipient-{index}"
                candidate = (
                    None
                    if recipient.entity_id is None
                    else await candidates.get(recipient.entity_id)
                )
                by_ref[ref] = (
                    candidate.display_name
                    if candidate is not None
                    else f"call_intent:{intent.id}#{index}"
                )
        first_ref = (intent.recipients[0].entity_id or "recipient-0") if intent.recipients else ""
        subject = by_ref.get(first_ref, f"call_intent:{intent.id}")
        if subject.startswith("call_intent:"):
            subject = f"call_intent:{intent.id}"
        return subject, by_ref

    async def _existing(self, intent: CallIntent) -> CallExecutionResult | None:
        """An intent executes once. A repeat call is an idempotent no-op that
        returns the stored run and its claims: no dial, no budget increment,
        no duplicate claims."""
        async with self._database.session() as session:
            runs = await CallRunRepository(session).list_by_intent(intent.id)
            if not runs:
                return None
            run = runs[0]
            claims = await self._claims_for_run(session, run)
        if run.status in NON_TERMINAL_STATUSES:
            return CallExecutionResult(run=run, pending=True)
        validation_failed = bool(
            run.structured_result is not None
            and intent.result_schema
            and validate_result_against_schema(run.structured_result, intent.result_schema)
        )
        return CallExecutionResult(
            run=run, claims=claims, result_validation_failed=validation_failed
        )

    @staticmethod
    async def _claims_for_run(session: Any, run: CallRun) -> list[EvidenceClaim]:
        return [
            c
            for c in await EvidenceClaimRepository(session).list_by_mission(run.mission_id)
            if c.source_reference.split(";", 1)[0] == f"call_run:{run.id}"
        ]

    async def execute_call(
        self, intent_id: str, *, advance_mission: bool = True
    ) -> CallExecutionResult:
        """Execute one authorized intent.

        The mission enters ``CALL_EXECUTION_RUNNING`` (or is already there
        when a multi-call pattern is mid-round) and, with ``advance_mission``,
        moves to ``CALL_RESULT_RECEIVED`` once a terminal run is recorded. A
        pattern that places several calls in one round passes
        ``advance_mission=False`` and calls :meth:`mark_results_received`
        once at the end.
        """
        intent, mission = await self._load(intent_id)
        existing = await self._existing(intent)
        if existing is not None:
            logger.info("intent %s already executed as run %s", intent.id, existing.run.id)
            return existing
        approval = await self._approvals.latest_for_intent(intent.id)
        # Pre-check so a refusal leaves the mission where it was.
        await self._gate.check(
            intent, approval, self._settings, mission, simulated=self.provider.is_simulated
        )
        assert approval is not None  # the gate raised otherwise
        plan = await self.provider.plan_call(intent)
        authorized = await self.provider.authorize(plan, approval)

        if mission.status is not MissionStatus.CALL_EXECUTION_RUNNING:
            mission = await self._machine.propose_transition(
                mission, MissionStatus.CALL_EXECUTION_RUNNING, f"executing call intent {intent.id}"
            )
        await self._emit(
            mission.id,
            f"{'Simulated call' if self.provider.is_simulated else 'Call'} started: "
            f"{intent.purpose}",
            call_intent_id=intent.id,
            provider=self.provider.name,
            simulated=self.provider.is_simulated,
            status=CallStatus.QUEUED.value,
        )
        try:
            run = await self.provider.execute(authorized)
        except AmbiguousCreate as exc:
            # Transient: CALL-E may or may not hold the task. Reconcile by an
            # identical replay under the same key; never a fresh create.
            await self._emit(
                mission.id,
                "The call request did not get a definitive answer; reconciling by identical "
                "replay under the same idempotency key (never a fresh dial).",
                call_intent_id=intent.id,
                reason=exc.reason,
            )
            try:
                run = await self.provider.reconcile(intent)
            except CallProviderError as inner:
                await self._block(mission, inner, "call reconciliation failed")
                raise
            await self._emit(
                mission.id,
                "Reconciled: CALL-E returned the original call task for the same key.",
                call_intent_id=intent.id,
                calle_call_id=run.calle_call_id,
                status=run.status.value,
            )
        except CallProviderError as exc:
            # The in-provider gate refused (or the provider failed) after the
            # mission entered execution; the only lawful exits are forward or
            # abort, and no result exists, so the mission blocks with the reason.
            await self._block(mission, exc, "call execution refused")
            raise

        stored = await self._persist_run(run, intent, mission)
        if stored.status in NON_TERMINAL_STATUSES:
            await self._emit(
                mission.id,
                f"Call {stored.status.value}: {intent.purpose}. Waiting for the terminal result.",
                call_intent_id=intent.id,
                call_run_id=stored.id,
                status=stored.status.value,
                simulated=stored.is_simulated,
            )
            return CallExecutionResult(run=stored, pending=True)
        claims, validation_failed, superseded = await self._finalize(stored, intent, mission)
        if advance_mission:
            await self.mark_results_received(
                mission.id, f"call run {stored.id} {stored.status.value}"
            )
        return CallExecutionResult(
            run=stored,
            claims=claims,
            result_validation_failed=validation_failed,
            superseded_claim_ids=superseded,
        )

    async def mark_results_received(self, mission_id: str, trigger: str) -> Mission:
        """``CALL_EXECUTION_RUNNING → CALL_RESULT_RECEIVED`` if the mission is
        there; otherwise leave it untouched."""
        async with self._database.session() as session:
            mission = await MissionRepository(session).get(mission_id)
        if mission is None:
            raise KeyError(f"mission {mission_id!r} not found")
        if mission.status is MissionStatus.CALL_EXECUTION_RUNNING:
            return await self._machine.propose_transition(
                mission, MissionStatus.CALL_RESULT_RECEIVED, trigger
            )
        return mission

    async def finalize_run(
        self, calle_call_id: str, *, event_type: WebhookEventType | None = None
    ) -> CallExecutionResult:
        """Complete a pending run from a fresh, authoritative ``get_status``.

        Used by the webhook receiver (CS-036) and any poller. The caller's
        payload is a notification only: nothing from it is written. If the
        re-read is still non-terminal nothing changes. ``event_type``
        ``call.result_validation_failed`` records the run without a
        structured result even if the re-read carries one, so the summary and
        evidence become low-confidence claims and gaps stay UNKNOWN.
        """
        async with self._database.session() as session:
            stored = await CallRunRepository(session).get_by_calle_call_id(calle_call_id)
            if stored is None:
                raise KeyError(f"no call run for CALL-E call {calle_call_id!r}")
            existing = await self._claims_for_run(session, stored)
            intent = await CallIntentRepository(session).get(stored.call_intent_id)
            mission = await MissionRepository(session).get(stored.mission_id)
        if intent is None or mission is None:
            raise KeyError(f"call run {stored.id!r} has no intent or mission")
        if stored.status not in NON_TERMINAL_STATUSES and existing:
            return CallExecutionResult(run=stored, claims=existing)

        fresh = await self.provider.get_status(calle_call_id)
        if fresh.status in NON_TERMINAL_STATUSES:
            return CallExecutionResult(run=stored, pending=True)
        force_unstructured = event_type is WebhookEventType.CALL_RESULT_VALIDATION_FAILED
        merged = stored.model_copy(
            update={
                "status": fresh.status,
                "started_at": stored.started_at or fresh.started_at,
                "completed_at": fresh.completed_at or utcnow(),
                "structured_result": None if force_unstructured else fresh.structured_result,
                "summary": fresh.summary,
                "task_completed": fresh.task_completed,
                "recipient_results": [
                    r.model_copy(update={"call_run_id": stored.id}) for r in fresh.recipient_results
                ],
                "transcript_reference": fresh.transcript_reference,
                "evidence": list(fresh.evidence),
                "confidence": fresh.confidence,
                "failure_code": fresh.failure_code,
                "failure_message": fresh.failure_message,
            }
        )
        # Atomic promotion: one conditional UPDATE guarded on the run still
        # being non-terminal. Two concurrent deliveries (project-level and
        # per-request webhooks carry different event ids) both reach this
        # point; exactly one wins the row and writes claims and events, the
        # other returns what the winner stored.
        async with self._database.session() as session:
            promoted = await CallRunRepository(session).promote_to_terminal(
                merged, [s.value for s in NON_TERMINAL_STATUSES]
            )
        if promoted is None:
            return await self._already_finalized(calle_call_id)
        claims, validation_failed, superseded = await self._finalize(promoted, intent, mission)
        await self.mark_results_received(
            mission.id, f"call run {promoted.id} {promoted.status.value}"
        )
        return CallExecutionResult(
            run=promoted,
            claims=claims,
            result_validation_failed=validation_failed,
            superseded_claim_ids=superseded,
        )

    async def _already_finalized(self, calle_call_id: str) -> CallExecutionResult:
        """Another finalizer won the promotion; return its stored outcome."""
        async with self._database.session() as session:
            stored = await CallRunRepository(session).get_by_calle_call_id(calle_call_id)
            assert stored is not None
            claims = await self._claims_for_run(session, stored)
        return CallExecutionResult(
            run=stored, claims=claims, pending=stored.status in NON_TERMINAL_STATUSES
        )

    async def _block(self, mission: Mission, exc: CallProviderError, trigger: str) -> None:
        blocked = mission.model_copy(update={"blocker": str(exc), "updated_at": utcnow()})
        async with self._database.session() as session:
            await MissionRepository(session).update(blocked)
        await self._machine.propose_transition(
            blocked, MissionStatus.BLOCKED, f"{trigger}: {type(exc).__name__}"
        )

    async def _persist_run(self, run: CallRun, intent: CallIntent, mission: Mission) -> CallRun:
        """Store the run and count it against the budget. A dial happened
        whether or not the result is in yet."""
        async with self._database.session() as session:
            stored = await CallRunRepository(session).add(run)
            missions = MissionRepository(session)
            fresh = await missions.get(mission.id)
            if fresh is not None:
                budget = CallBudget(
                    max_calls=fresh.call_budget.max_calls,
                    calls_used=fresh.call_budget.calls_used + 1,
                )
                await missions.update(
                    fresh.model_copy(update={"call_budget": budget, "updated_at": utcnow()})
                )
        return stored

    async def _finalize(
        self, stored: CallRun, intent: CallIntent, mission: Mission
    ) -> tuple[list[EvidenceClaim], bool, list[str]]:
        """Turn a persisted terminal run into claims and events. Returns the
        stored claims, whether schema validation failed, and the ids of any
        earlier same-recipient claims this run superseded."""
        validation_errors: list[str] = []
        if stored.structured_result is not None and intent.result_schema:
            validation_errors = validate_result_against_schema(
                stored.structured_result, intent.result_schema
            )
        result_valid = not validation_errors
        subject, recipient_subjects = await self._subjects_for(intent)
        claims = claims_from_run(
            stored,
            intent,
            subject,
            result_valid=result_valid,
            recipient_subjects=recipient_subjects,
        )
        ingested = await self._evidence.ingest(claims, source=f"call_run:{stored.id}")
        claims = ingested.claims
        superseded = await self._supersede_same_recipient(stored, intent, claims)
        await self._record_opt_outs(stored, intent)
        conflicted_ids = list(ingested.conflicted_ids)
        corroborated_ids = list(ingested.corroborated_ids)
        if superseded:
            # Supersession re-reconciled the touched groups: a claim that
            # conflicted only with the now-STALE statement is PHONE_SUPPORTED
            # again, so the event reports the refreshed statuses, not the
            # pre-supersession ones.
            refreshed = {c.id: c for c in await self._claims_for_mission(mission.id)}
            claims = [refreshed.get(c.id, c) for c in claims]
            conflicted_ids = [
                i
                for i in conflicted_ids
                if i in refreshed and refreshed[i].evidence_status is EvidenceStatus.CONFLICTED
            ]
            corroborated_ids = [
                i
                for i in corroborated_ids
                if i in refreshed
                and refreshed[i].evidence_status is EvidenceStatus.MULTI_SOURCE_SUPPORTED
            ]
        for status in (CallStatus.IN_PROGRESS, stored.status):
            await self._emit(
                mission.id,
                f"{'Simulated call' if stored.is_simulated else 'Call'} {status.value}: "
                f"{intent.purpose}",
                call_intent_id=intent.id,
                call_run_id=stored.id,
                status=status.value,
                simulated=stored.is_simulated,
            )
        source = SourceType.SIMULATED if stored.is_simulated else SourceType.PHONE
        if stored.structured_result is None:
            await self._emit(
                mission.id,
                "No schema-valid structured result; the related gaps stay UNKNOWN. Summary and "
                "evidence were stored as low-confidence claims.",
                call_intent_id=intent.id,
                call_run_id=stored.id,
                result_validation_failed=bool(validation_errors),
            )
        elif validation_errors:
            await self._emit(
                mission.id,
                "The returned structured result did not match the call's schema; it was not "
                "turned into attribute claims. Summary stored as low-confidence.",
                call_intent_id=intent.id,
                call_run_id=stored.id,
                validation_error_count=len(validation_errors),
            )
        await self._emit(
            mission.id,
            f"Recorded {len(claims)} claim(s) from the call, source {source.value}, status "
            f"{EvidenceStatus.PHONE_SUPPORTED.value} for structured answers unless prior "
            f"evidence corroborates or contradicts them.",
            call_intent_id=intent.id,
            call_run_id=stored.id,
            source_type=source.value,
            claim_count=len(claims),
            conflicted_claim_ids=conflicted_ids,
            corroborated_claim_ids=corroborated_ids,
            superseded_claim_ids=superseded,
        )
        return claims, bool(validation_errors), superseded

    async def _claims_for_mission(self, mission_id: str) -> list[EvidenceClaim]:
        async with self._database.session() as session:
            return await EvidenceClaimRepository(session).list_by_mission(mission_id)

    async def _record_opt_outs(self, run: CallRun, intent: CallIntent) -> list[SuppressionEntry]:
        """Write one suppression entry per recipient who declined further
        contact, unless that phone hash is already suppressed. The entry and
        the event carry ids only: no number, no hash."""
        written: list[SuppressionEntry] = []
        for recipient in opted_out_recipients(run, intent):
            phone_hash = hash_phone(recipient.phone_e164)
            async with self._database.session() as session:
                repo = SuppressionEntryRepository(session)
                if await repo.is_suppressed(phone_hash):
                    continue
                entry = await repo.add(
                    SuppressionEntry(
                        phone_hash=phone_hash,
                        reason=SUPPRESSION_REASON_DECLINED,
                        source=f"call_run:{run.id}",
                        scope=SUPPRESSION_SCOPE_GLOBAL,
                    )
                )
            written.append(entry)
            await self._emit(
                run.mission_id,
                "A recipient asked not to be contacted again; added to the do-not-contact list.",
                suppression_entry_id=entry.id,
                call_run_id=run.id,
                call_intent_id=intent.id,
            )
        return written

    async def _supersede_same_recipient(
        self, run: CallRun, intent: CallIntent, claims: Sequence[EvidenceClaim]
    ) -> list[str]:
        """After a negotiation round or follow-up, an earlier active phone
        claim on the same subject and predicate from a *different* run to the
        *same* recipient is superseded by this run's statement. Recipients
        are compared by phone hash. Anything else — another recipient, a web
        or fixture source, a run whose intent cannot be found — is left to
        reconcile (and conflict) exactly as before."""
        if intent.call_pattern not in SUPERSEDING_PATTERNS:
            return []
        fresh = [c for c in claims if is_attribute_claim(c) and c.source_type in PHONE_TYPES]
        if not fresh:
            return []
        prior = [
            c
            for c in await self._claims_for_mission(run.mission_id)
            if c.evidence_status in ACTIVE_STATUSES
            and c.source_type in PHONE_TYPES
            and is_attribute_claim(c)
            and run_id_of(c) not in (None, run.id)
        ]
        if not prior:
            return []
        intents_by_run: dict[str, CallIntent | None] = {}
        async with self._database.session() as session:
            runs = CallRunRepository(session)
            intents = CallIntentRepository(session)
            for older in prior:
                older_run_id = run_id_of(older)
                assert older_run_id is not None
                if older_run_id in intents_by_run:
                    continue
                older_run = await runs.get(older_run_id)
                intents_by_run[older_run_id] = (
                    None if older_run is None else await intents.get(older_run.call_intent_id)
                )
        superseded: list[str] = []
        for newer in fresh:
            newer_hash = recipient_hash_of(intent, newer)
            if newer_hash is None:
                continue
            for older in prior:
                if older.id in superseded or group_key(older) != group_key(newer):
                    continue
                if older.timestamp > newer.timestamp:
                    continue
                older_intent = intents_by_run.get(run_id_of(older) or "")
                if older_intent is None or older_intent.mission_id != run.mission_id:
                    continue
                if recipient_hash_of(older_intent, older) != newer_hash:
                    continue
                await self._evidence.supersede(
                    run.mission_id,
                    older.id,
                    newer.id,
                    f"{intent.call_pattern.value.lower().replace('_', ' ')} with the same "
                    f"recipient restated {newer.predicate}",
                )
                superseded.append(older.id)
        return superseded
