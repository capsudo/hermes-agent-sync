"""Task-local bridge from native inbound events to plugin calls.

The pre-dispatch hook is NOT admission. Every use rechecks native authorization,
slash policy, profile routing and task-local route fields. No source is fabricated.
"""

import asyncio
import importlib
import threading
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

_INBOUND = ContextVar("profile_sync_inbound", default=None)
_COMMAND = ContextVar("profile_sync_command", default=None)
_WORKER = ContextVar("profile_sync_authorized_worker", default=None)
_FIELDS = ("user_id", "chat_id", "chat_type", "thread_id", "scope_id", "profile")


class MessagingError(RuntimeError):
    """A native messaging caller could not be verified."""


def _route(source):
    platform = getattr(getattr(source, "platform", None), "value", None)
    values = tuple(getattr(source, name, None) or "" for name in _FIELDS)
    if (
        type(platform) is not str
        or not platform
        or any(type(v) is not str or v != v.strip() or any(ord(c) < 32 for c in v) for v in values)
    ):
        raise MessagingError("Invalid native route")
    if not values[0] or not values[1] or values[2] != "dm" or values[3]:
        raise MessagingError("Profile sync requires an identified private DM")
    if source.is_bot is not False or getattr(source, "profile_route_rejected", False):
        raise MessagingError("Profile sync requires an authorized human source")
    return platform, values


@dataclass
class _Inbound:
    event: object
    source: object
    gateway: object
    task: object
    route: tuple
    command: str | None
    raw_args: str
    text: str
    message_id: object
    used: bool = False
    revoked: bool = False
    command_active: bool = False
    owner_session_id: str | None = None
    lock: object = field(default_factory=threading.Lock)


def capture_inbound(*, event, gateway, **kwargs):
    """Observer only: retain the genuine source; do not admit or handle a message."""
    _INBOUND.set(None)
    _COMMAND.set(None)
    try:
        source_type = importlib.import_module("gateway.session").SessionSource
        task = asyncio.current_task()
        if (
            task is None
            or not isinstance(event.source, source_type)
            or event.internal is not False
            or getattr(event, "_hermes_startup_restore_replay", False)
            or getattr(event, "is_synthetic_heartbeat", False)
            or getattr(event, "_heartbeat_session_id", None)
        ):
            return
        source = event.source
        route = _route(source)
        command = event.get_command()
        raw_args = event.get_command_args().strip()
        if type(event.text) is not str or type(raw_args) is not str:
            return
        binding = _Inbound(
            event,
            source,
            gateway,
            weakref.ref(task),
            route,
            command,
            raw_args,
            event.text,
            event.message_id,
        )
        _INBOUND.set(binding)
    except Exception:
        # Failed/unsupported ingress never leaves a previous capability in place.
        return


def _validate():
    binding = _INBOUND.get()
    if binding is None or binding.revoked:
        raise MessagingError("No native inbound source; retry from an authorized private DM")
    task = binding.task()
    if task is None or task.done() or task.cancelling():
        raise MessagingError("Native inbound turn has ended")
    try:
        current = asyncio.current_task()
    except RuntimeError:
        current = None  # Native worker inherits ContextVars via copy_context().
    if current is not None and current is not task:
        raise MessagingError("Inherited task cannot authorize another turn")
    if current is None:
        permit = _WORKER.get()
        if (
            permit is None
            or permit[0] is not binding
            or permit[1] != threading.get_ident()
            or not binding.command_active
        ):
            _registered_agent_worker(binding)
    if binding.revoked or task.done() or task.cancelling() or _INBOUND.get() is not binding:
        raise MessagingError("Native inbound authority ended during worker admission")
    event, source, gateway = binding.event, binding.source, binding.gateway
    if (
        event.source is not source
        or event.internal is not False
        or getattr(event, "_hermes_startup_restore_replay", False)
        or getattr(event, "is_synthetic_heartbeat", False)
        or getattr(event, "_heartbeat_session_id", None)
        or event.text != binding.text
        or event.message_id != binding.message_id
        or _route(source) != binding.route
    ):
        raise MessagingError("Native inbound event changed")
    context = importlib.import_module("gateway.session_context")
    platform, values = binding.route
    key = gateway._session_key_for_source(source)
    expected = {"HERMES_SESSION_PLATFORM": platform, "HERMES_SESSION_KEY": key}
    expected.update(
        {
            "HERMES_SESSION_" + name.upper(): value
            for name, value in zip(_FIELDS, values, strict=True)
        }
    )
    if type(key) is not str or not key:
        raise MessagingError("Native session key is missing")
    # get_session_env alone permits os.environ fallback; require actual task-local
    # bindings from the native gateway's _set_session_env as well.
    for name, value in expected.items():
        var = context._VAR_MAP[name]
        if var.get() != value or context.get_session_env(name, "") != value:
            raise MessagingError("Native task-local route changed or was never bound")
    if gateway._is_user_authorized_for_source(source, allow_adapter_delegation=False) is not True:
        raise MessagingError("Sender is no longer authorized")
    if gateway._check_slash_access(source, "profile-sync") is not None:
        raise MessagingError("Profile sync is not allowed by native slash policy")
    home = Path(importlib.import_module("hermes_constants").get_hermes_home())
    if Path(gateway._resolve_profile_home_for_source(source)) != home:
        raise MessagingError("Native routed profile does not own this call")
    if getattr(gateway.config, "multiplex_profiles", False):
        identity = importlib.import_module("gateway.session_identity").identity_of(source)
        if identity is None or Path(identity.runtime_home) != home:
            raise MessagingError("Native multiplex routing provenance is missing")
    with binding.lock:
        if binding.revoked or task.done() or task.cancelling() or _INBOUND.get() is not binding:
            raise MessagingError("Native inbound authority ended during validation")
        binding.owner_session_id = context.get_session_env("HERMES_SESSION_ID", "")
    return binding


def _registered_agent_worker(binding):
    """Require the native live agent's own thread, not just copied ContextVars."""
    try:
        context = importlib.import_module("gateway.session_context")
        key = context.get_session_env("HERMES_SESSION_KEY", "")
        state = binding.gateway._peek_session_state(key)
        # The native tracker publishes ctx/agent after a 50ms polling sleep.
        # Wait only for its exact pending sentinel, never for a mismatched turn.
        pending = importlib.import_module("gateway.run")._AGENT_PENDING_SENTINEL
        deadline = time.monotonic() + 0.5
        while (
            state is not None
            and state.turn.agent is pending
            and not binding.revoked
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
            state = binding.gateway._peek_session_state(key)
        ctx, agent = state.turn.ctx, state.turn.agent
        message_id = binding.event.message_id
        if (
            not message_id
            or ctx.inbound_message_id != str(message_id)
            or ctx.source is not binding.source
            or ctx._interrupt_depth != 0
            or ctx.scheduled_heartbeat
            or ctx.persist_user_display_kind
            or ctx.agent_holder[0] is not agent
            or agent.session_id != context.get_session_env("HERMES_SESSION_ID", "")
        ):
            raise ValueError
        tid = threading.get_ident()
        if agent._execution_thread_id == tid:
            return
        with agent._tool_worker_threads_lock:
            if tid in agent._tool_worker_threads:
                return
    except Exception:
        pass
    raise MessagingError("Thread is not a registered worker of this human turn")


async def run_command(raw_args, callback):
    """Enter on the original native task, offload IO with a thread-bound permit."""
    with command_scope(raw_args):
        binding = _validate()

        def execute():
            token = _WORKER.set((binding, threading.get_ident()))
            try:
                return callback()
            finally:
                _WORKER.reset(token)

        return await asyncio.to_thread(execute)


def end_turn(**kwargs):
    """Revoke shared capability in every copied context before queued followups."""
    binding = _INBOUND.get()
    if binding is None:
        return
    try:
        delegated = importlib.import_module("agent.delegation_context")
        if delegated.is_delegated_child_process_context() is not False:
            return
        context = importlib.import_module("gateway.session_context")
        session_id = context.get_session_env("HERMES_SESSION_ID", "")
        if (
            kwargs.get("session_id") != session_id
            or binding.owner_session_id is None
            or binding.owner_session_id != session_id
        ):
            return
        platform = kwargs.get("platform", "")
        if platform and platform != binding.route[0]:
            return
        if context.get_session_env(
            "HERMES_SESSION_KEY", ""
        ) != binding.gateway._session_key_for_source(binding.source):
            return
    except Exception:
        return  # An unrelated/helper lifecycle cannot revoke the owning turn.
    with binding.lock:
        binding.revoked = True
    _INBOUND.set(None)
    _COMMAND.set(None)


def current_source():
    """Return only the original source after live host checks, never route reconstruction."""
    return _validate().source


@contextmanager
def command_scope(raw_args):
    """Bind one direct human command to its exact native event arguments."""
    binding = _validate()
    if asyncio.current_task() is not binding.task():
        raise MessagingError("Direct command must begin on the original inbound task")
    if (
        binding.command not in {"profile-sync", "profile_sync"}
        or type(raw_args) is not str
        or raw_args != binding.raw_args
    ):
        raise MessagingError("Command does not match the incoming human message")
    with binding.lock:
        if binding.used:
            raise MessagingError("Incoming command was already consumed")
        binding.used = True
        binding.command_active = True
    token = _COMMAND.set(binding)
    try:
        yield
    finally:
        with binding.lock:
            binding.command_active = False
        _COMMAND.reset(token)


def require_command():
    binding = _validate()
    if _COMMAND.get() is not binding or not binding.command_active:
        raise MessagingError("Direct incoming slash command is required")


def require_human_command():
    """No installed adapter currently supplies verified human command evidence.

    A normalized is_bot=False defaults on some adapters. Do not infer human
    authorship until an authenticated, unmodified protocol event is correlated
    with the source, message ID, and live gateway dispatch.
    """
    require_command()
    raise MessagingError("Human command provenance is not verified for this host")


def command_message_id():
    """Get an immutable native ID only inside the active direct command."""
    require_command()
    binding = _INBOUND.get()
    message_id = binding.message_id
    if (
        type(message_id) is not str
        or not message_id
        or message_id != message_id.strip()
        or any(ord(c) < 32 for c in message_id)
    ):
        raise MessagingError("Native message ID is required for one-time answer")
    return message_id
