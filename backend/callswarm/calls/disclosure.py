"""Code-owned AI disclosure and the one task-text builder every provider uses.

The disclosure is not a prompt suggestion the model may or may not honour:
:func:`build_task_text` prepends :data:`DISCLOSURE_TEXT` as the first paragraph
of every call task, unconditionally, and ``CallPlan.discloses_ai`` is computed
from the task text so a plan that did not come through this function is
refused by the final call gate (``GATE_DISCLOSURE`` in ``calls/gates.py``).

The fake and the CALL-E provider both build their plan through this module so
the rehearsed task text and the live one cannot diverge.

The text is domain-neutral. It does not assert that the call is recorded —
CallSwarm does not control the provider's recording practice and must not
claim one. It does tell the recipient they may end the call or ask not to be
contacted again; the ``contact_again`` result field (``calls/schema.py``)
carries that answer back and ``calls/service.py`` turns "no" into a
suppression entry.
"""

from __future__ import annotations

from typing import Any

from callswarm.models import CallIntent
from callswarm.sanitize import contains_phone, replace_phones

DISCLOSURE_TEXT = (
    "Begin by stating clearly that you are an AI assistant calling on behalf of a person, "
    "and that the person you are speaking with may end the call at any time or ask not to be "
    "contacted again."
)
RECIPIENT_PLACEHOLDER = "the listed recipient"
UNRESOLVED_INSTRUCTION = (
    "If a point cannot be established on the call, say so plainly rather than guessing."
)


def discloses_ai(task: str) -> bool:
    """True only when the task text opens with the code-owned disclosure."""
    return task.startswith(DISCLOSURE_TEXT)


def fields_to_collect(schema: dict[str, Any] | None) -> list[str]:
    """One bullet per top-level schema property, with its enum when it has one."""
    if not schema:
        return []
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return []
    lines: list[str] = []
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        description = str(spec.get("description", "")).strip()
        enum = spec.get("enum")
        choice = (
            f" (one of: {', '.join(str(v) for v in enum)})"
            if isinstance(enum, list) and enum
            else ""
        )
        lines.append(f"- {name}{choice}: {description}" if description else f"- {name}{choice}")
    return lines


def build_task_text(intent: CallIntent) -> str:
    """Compose the natural-language ``task`` from the intent, by code.

    The disclosure is always the first paragraph. The recipient's number never
    appears: the provider receives it in ``recipients[]``. Any number the model
    wrote into the goal, purpose or a field description is replaced with a
    neutral placeholder.
    """
    parts: list[str] = [DISCLOSURE_TEXT, intent.call_goal.strip()]
    if intent.purpose.strip():
        parts.append(f"Purpose of this call: {intent.purpose.strip()}")
    task_fields = fields_to_collect(intent.result_schema or None)
    if task_fields:
        parts.append("Information to collect:\n" + "\n".join(task_fields))
    recipient_fields = fields_to_collect(intent.recipient_result_schema)
    if recipient_fields:
        parts.append("For each recipient, also establish:\n" + "\n".join(recipient_fields))
    parts.append(UNRESOLVED_INSTRUCTION)
    text = replace_phones("\n\n".join(parts), RECIPIENT_PLACEHOLDER)
    assert not contains_phone(text)
    assert discloses_ai(text)
    return text
