"""Operator do-not-contact endpoints (audit correction C-5a).

The suppression list is mission-independent and enforced by the call gate
(``calls/gates.py``) and the scheduler for every recipient, simulated or not.
Entries are written by :class:`callswarm.calls.service.CallService` when a
recipient declines further contact on a call, and here by an operator.

Nothing served here carries a phone number or a phone hash: the create
response is ``{id, created_at}``; the list carries ``id, reason, source,
scope, created_at``. The number is hashed on arrival with
:func:`callswarm.models.hash_phone` and discarded. Every response also passes
the shared sanitizer middleware like any other route.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from callswarm.api.deps import get_database_dep
from callswarm.models import SuppressionEntry, hash_phone
from callswarm.persistence import Database, SuppressionEntryRepository

router = APIRouter(prefix="/api/suppression", tags=["suppression"])

E164_PATTERN = r"^\+[1-9]\d{6,14}$"
OPERATOR_SOURCE = "operator"
GLOBAL_SCOPE = "GLOBAL"
MAX_REASON_LENGTH = 500


class SuppressionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phone_e164: str = Field(pattern=E164_PATTERN)
    reason: str = Field(min_length=1, max_length=MAX_REASON_LENGTH)


class SuppressionCreated(BaseModel):
    """Deliberately minimal: never the number, never the hash."""

    model_config = ConfigDict(extra="forbid")

    id: str
    created_at: str


class SuppressionView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    reason: str
    source: str
    scope: str
    created_at: str

    @classmethod
    def from_model(cls, entry: SuppressionEntry) -> SuppressionView:
        return cls(
            id=entry.id,
            reason=entry.reason,
            source=entry.source,
            scope=entry.scope,
            created_at=entry.created_at.isoformat(),
        )


@router.post("", response_model=SuppressionCreated, status_code=201)
async def add_suppression(
    body: SuppressionRequest, database: Annotated[Database, Depends(get_database_dep)]
) -> SuppressionCreated:
    async with database.session() as session:
        entry = await SuppressionEntryRepository(session).add(
            SuppressionEntry(
                phone_hash=hash_phone(body.phone_e164),
                reason=body.reason.strip(),
                source=OPERATOR_SOURCE,
                scope=GLOBAL_SCOPE,
            )
        )
    return SuppressionCreated(id=entry.id, created_at=entry.created_at.isoformat())


@router.get("", response_model=list[SuppressionView])
async def list_suppression(
    database: Annotated[Database, Depends(get_database_dep)],
) -> list[SuppressionView]:
    async with database.session() as session:
        entries = await SuppressionEntryRepository(session).list_all()
    return [SuppressionView.from_model(e) for e in sorted(entries, key=lambda e: e.created_at)]


@router.delete("/{entry_id}", status_code=204)
async def remove_suppression(
    entry_id: str, database: Annotated[Database, Depends(get_database_dep)]
) -> None:
    """Operator-only correction path: removes one entry, whatever its source."""
    async with database.session() as session:
        removed = await SuppressionEntryRepository(session).delete(entry_id)
    if not removed:
        raise HTTPException(status_code=404, detail="suppression entry not found")
