"""FastAPI application factory.

Startup: build settings, open the database and create the schema, construct
the sanitizer and the event emitter, and lazily verify the Gemini model when
credentials exist. Nothing network-bound happens at import time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from callswarm import __version__
from callswarm.api import approvals, events, evidence, health, missions, suppression, webhooks
from callswarm.api.deps import build_call_service, build_orchestrator
from callswarm.api.sanitizer_middleware import SanitizingJSONMiddleware
from callswarm.approvals import ApprovalService
from callswarm.calls.gates import CallGate
from callswarm.calls.service import select_call_provider
from callswarm.config.settings import Settings, get_settings
from callswarm.events import ActivityEventEmitter
from callswarm.llm import LLMProvider
from callswarm.llm.gemini import GeminiProvider, ModelVerification
from callswarm.orchestrator.state_machine import MissionStateMachine
from callswarm.persistence import Database
from callswarm.research.service import ResearchService, select_research_provider
from callswarm.sanitize import Sanitizer
from callswarm.scheduler import Scheduler, SchedulerWorker

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None, *, llm_provider: LLMProvider | None = None
) -> FastAPI:
    """Build the app. ``llm_provider`` overrides Gemini (tests inject a fake)."""
    resolved = settings or get_settings()
    sanitizer = Sanitizer(resolved.reasoning_leak_markers)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        database = Database(resolved.database_url.get_secret_value())
        await database.create_schema()
        app.state.settings = resolved
        app.state.database = database
        app.state.sanitizer = sanitizer
        app.state.emitter = ActivityEventEmitter(database, sanitizer)
        app.state.state_machine = MissionStateMachine(database, app.state.emitter)
        provider = GeminiProvider(resolved)
        app.state.llm_provider = llm_provider if llm_provider is not None else provider
        app.state.llm_verification = ModelVerification(
            status=provider.verification.status, model=provider.model
        )
        if llm_provider is not None:
            logger.warning("LLM provider overridden with %s", type(llm_provider).__name__)
        elif provider.configured:
            app.state.llm_verification = await provider.verify_model()
            if app.state.llm_verification.status != "verified":
                logger.error(
                    "STARTUP ERROR: Gemini model %r unavailable (%s)",
                    provider.model,
                    app.state.llm_verification.detail,
                )
        else:
            logger.warning("LLM not configured; reasoning provider unavailable")
        # Raises CallProviderNotAvailable for an unimplemented provider: the
        # process must not start with a fake standing in for a real dialer.
        app.state.call_gate = CallGate(database, app.state.emitter)
        app.state.call_provider = select_call_provider(resolved, database, app.state.emitter)
        selection = select_research_provider(resolved)
        app.state.research_provider = selection.provider
        app.state.research = ResearchService(
            selection.provider,
            app.state.llm_provider,
            database,
            app.state.emitter,
            fallback_reason=selection.fallback_reason,
        )
        logger.info(
            "CallSwarm %s: call_provider=%s (simulated=%s) live_calls=%s research=%s "
            "(effective %s) db=%s",
            __version__,
            app.state.call_provider.name,
            app.state.call_provider.is_simulated,
            resolved.calle_live_calls_enabled,
            resolved.research_provider,
            selection.provider.name,
            database.kind,
        )
        # Persisted scheduler (CS-045): the worker ticks in the background and
        # hands a fired call back to the mission loop.
        scheduler = Scheduler(database, app.state.emitter, app.state.state_machine)

        async def resume_mission(mission_id: str) -> None:
            await build_orchestrator(app.state).run_until_blocked(mission_id)

        worker = SchedulerWorker(
            scheduler,
            build_call_service(app.state),
            ApprovalService(database, app.state.emitter, resolved, app.state.state_machine),
            app.state.call_gate,
            database,
            app.state.emitter,
            resolved,
            app.state.state_machine,
            after_call=resume_mission,
        )
        stop = asyncio.Event()
        app.state.scheduler_worker = worker
        worker_task = asyncio.create_task(worker.run_forever(stop), name="scheduler-worker")
        try:
            yield
        finally:
            stop.set()
            worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker_task
            closer = getattr(app.state.call_provider, "aclose", None)
            if closer is not None:
                await closer()
            await database.dispose()

    app = FastAPI(title="CallSwarm", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(SanitizingJSONMiddleware, sanitizer=sanitizer)
    app.include_router(health.router)
    app.include_router(missions.router)
    app.include_router(events.router)
    app.include_router(approvals.router)
    app.include_router(evidence.router)
    app.include_router(suppression.router)
    app.include_router(webhooks.router)
    return app


app = create_app()
