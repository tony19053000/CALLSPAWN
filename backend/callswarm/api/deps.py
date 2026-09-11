"""FastAPI dependencies resolving app-scoped services."""

from __future__ import annotations

from typing import Any

from fastapi import Request

from callswarm.agents.critic import Critic
from callswarm.agents.factory import AgentFactory
from callswarm.agents.runner import AgentRunner
from callswarm.agents.tools import default_tools
from callswarm.approvals import ApprovalService
from callswarm.calls.patterns import PatternRunner
from callswarm.calls.service import CallService
from callswarm.calls.strategy import CallStrategy
from callswarm.config.settings import Settings
from callswarm.events import ActivityEventEmitter
from callswarm.evidence import EvidenceEngine
from callswarm.llm import LLMProvider
from callswarm.optimizer import Optimizer
from callswarm.orchestrator.intake import MissionIntake
from callswarm.orchestrator.loop import MissionOrchestrator
from callswarm.orchestrator.replan import ReplanEngine
from callswarm.orchestrator.revision import RevisionService
from callswarm.orchestrator.state_machine import MissionStateMachine
from callswarm.persistence import Database
from callswarm.scheduler import Scheduler
from callswarm.strategies.architect import StrategyArchitect


def get_settings_dep(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_database_dep(request: Request) -> Database:
    database: Database = request.app.state.database
    return database


def get_emitter_dep(request: Request) -> ActivityEventEmitter:
    emitter: ActivityEventEmitter = request.app.state.emitter
    return emitter


def get_llm_provider_dep(request: Request) -> LLMProvider:
    provider: LLMProvider = request.app.state.llm_provider
    return provider


def get_state_machine_dep(request: Request) -> MissionStateMachine:
    machine: MissionStateMachine = request.app.state.state_machine
    return machine


def get_intake_dep(request: Request) -> MissionIntake:
    state = request.app.state
    return MissionIntake(
        state.database, state.emitter, state.llm_provider, state.settings, state.state_machine
    )


def get_call_service_dep(request: Request) -> CallService:
    return build_call_service(request.app.state)


def get_evidence_engine_dep(request: Request) -> EvidenceEngine:
    state = request.app.state
    return EvidenceEngine(state.database, state.emitter)


def get_revision_service_dep(request: Request) -> RevisionService:
    state = request.app.state
    return RevisionService(state.database, state.emitter, state.state_machine)


def get_scheduler_dep(request: Request) -> Scheduler:
    state = request.app.state
    return Scheduler(state.database, state.emitter, state.state_machine)


def build_call_service(state: Any) -> CallService:
    approvals = ApprovalService(state.database, state.emitter, state.settings, state.state_machine)
    return CallService(
        state.call_provider,
        state.call_gate,
        approvals,
        state.database,
        state.emitter,
        state.settings,
        state.state_machine,
    )


def build_orchestrator(state: Any) -> MissionOrchestrator:
    """Assemble the mission loop from the app-scoped services. Used by the
    request dependency and by the scheduler worker after a scheduled call."""
    database: Database = state.database
    emitter: ActivityEventEmitter = state.emitter
    settings: Settings = state.settings
    llm: LLMProvider = state.llm_provider
    machine: MissionStateMachine = state.state_machine
    approvals = ApprovalService(database, emitter, settings, machine)
    call_service = CallService(
        state.call_provider, state.call_gate, approvals, database, emitter, settings, machine
    )
    architect = StrategyArchitect(database, emitter, llm, settings, machine)
    factory = AgentFactory(database, emitter, llm, settings, machine)
    runner = AgentRunner(
        database, emitter, llm, settings, default_tools(state.research), state.sanitizer
    )
    return MissionOrchestrator(
        database,
        emitter,
        settings,
        machine,
        architect,
        factory,
        runner,
        state.research,
        CallStrategy(database, emitter, llm, settings, machine),
        approvals,
        call_service,
        PatternRunner(call_service, approvals, database, emitter, settings),
        ReplanEngine(database, emitter, llm, settings, machine, factory, architect, runner),
        Optimizer(database, emitter, llm, settings),
        Critic(database, emitter, llm, settings),
        Scheduler(database, emitter, machine),
        EvidenceEngine(database, emitter),
    )


def get_orchestrator_dep(request: Request) -> MissionOrchestrator:
    return build_orchestrator(request.app.state)
