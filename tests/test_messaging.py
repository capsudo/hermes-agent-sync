"""Transport-shaped messaging tests, synthetic native modules and local Git only."""

import asyncio
import importlib
import json
import sys
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from test_integration import service  # noqa: F401


@pytest.fixture
def messaging(monkeypatch, tmp_path):
    home = tmp_path / "native-profile"
    home.mkdir()
    unset = object()
    names = [
        "PLATFORM",
        "SOURCE",
        "KEY",
        "ID",
        "USER_ID",
        "CHAT_ID",
        "CHAT_TYPE",
        "THREAD_ID",
        "SCOPE_ID",
        "PROFILE",
        "MESSAGE_ID",
    ]
    variables = {"HERMES_SESSION_" + n: ContextVar(n, default=unset) for n in names}
    context = SimpleNamespace(
        _VAR_MAP=variables,
        _UNSET=unset,
        get_session_env=lambda n, d="": (
            d if n not in variables or variables[n].get() is unset else variables[n].get()
        ),
        session_is_messaging_surface=lambda: True,
    )

    @dataclass
    class Source:
        platform: object
        user_id: str = "user"
        chat_id: str = "chat"
        chat_type: str = "dm"
        thread_id: str | None = None
        scope_id: str | None = None
        profile: str | None = None
        message_id: str = "message-1"
        is_bot: bool = False
        profile_route_rejected: bool = False

    @dataclass
    class Event:
        source: object
        text: str = "/profile-sync status"
        internal: bool = False
        message_id: str = "message-1"

        def get_command(self):
            return self.text.split()[0][1:].split("@")[0].lower()

        def get_command_args(self):
            return self.text.partition(" ")[2]

    source = Source(SimpleNamespace(value="telegram"))
    event = Event(source)
    state = SimpleNamespace(authorized=True, slash_allowed=True, home=home, source=source)
    gateway = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=False),
        _is_user_authorized_for_source=lambda s, *, allow_adapter_delegation: state.authorized,
        _check_slash_access=lambda s, c: None if state.slash_allowed else "denied",
        _resolve_profile_home_for_source=lambda s: state.home,
        _session_key_for_source=lambda s: "agent:telegram:dm:" + s.chat_id,
    )
    modules = {
        "gateway.session_context": context,
        "gateway.session": SimpleNamespace(SessionSource=Source),
        "gateway.run": SimpleNamespace(_AGENT_PENDING_SENTINEL=object()),
        "hermes_constants": SimpleNamespace(get_hermes_home=lambda: state.home),
        "agent.delegation_context": SimpleNamespace(
            is_delegated_child_process_context=lambda: False
        ),
        "agent.session_source": SimpleNamespace(session_source_for=lambda p: p),
    }
    for n, m in modules.items():
        monkeypatch.setitem(sys.modules, n, m)

    async def worker(callback, *args):
        def execute():
            agent = SimpleNamespace(
                session_id="",
                _execution_thread_id=threading.get_ident(),
                _tool_worker_threads=set(),
                _tool_worker_threads_lock=threading.Lock(),
            )
            ctx = SimpleNamespace(
                source=source,
                inbound_message_id=event.message_id,
                _interrupt_depth=0,
                scheduled_heartbeat=False,
                persist_user_display_kind=None,
                agent_holder=[agent],
            )
            gateway._peek_session_state = lambda key: SimpleNamespace(
                turn=SimpleNamespace(ctx=ctx, agent=agent)
            )
            return callback(*args)

        return await asyncio.to_thread(execute)

    def bind():
        vals = {
            "PLATFORM": "telegram",
            "SOURCE": "",
            "KEY": gateway._session_key_for_source(source),
            "ID": "",
            "MESSAGE_ID": source.message_id,
        }
        vals.update(
            {
                n.upper(): getattr(source, n) or ""
                for n in ["user_id", "chat_id", "chat_type", "thread_id", "scope_id", "profile"]
            }
        )
        for n, v in vals.items():
            variables["HERMES_SESSION_" + n].set(v)

    return SimpleNamespace(
        home=home,
        state=state,
        event=event,
        source=source,
        gateway=gateway,
        context=context,
        modules=modules,
        variables=variables,
        bind=bind,
        worker=worker,
        monkeypatch=monkeypatch,
    )


def test_genuine_gateway_hook_enables_raw_command_without_source_kw(messaging):
    async def run():
        bridge = importlib.import_module("hermes_agent_sync.messaging")
        bridge.capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        native = importlib.import_module("hermes_agent_sync.native_host")
        identity = await messaging.worker(native.current_identity)
        assert identity.platform == "telegram"
        assert identity.profile_home == messaging.home

    asyncio.run(run())


def test_registered_raw_command_and_tool_use_host_bridge(messaging, monkeypatch):
    from hermes_agent_sync.plugin import register

    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            return cls()

        def command(self, raw_args, **kw):
            from hermes_agent_sync.messaging import require_command

            require_command()
            calls.append(("command", raw_args))
            return json.dumps({"status": "idle"})

        def tool(self, args):
            from hermes_agent_sync.native_host import current_identity

            assert current_identity().platform == "telegram"
            calls.append(("tool", args))
            return json.dumps({"status": "idle"})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    hooks = {}
    commands = []
    tools = []
    register(
        SimpleNamespace(
            register_hook=lambda n, fn: hooks.update({n: fn}),
            register_command=lambda n, fn, **kw: commands.append(fn),
            register_tool=lambda **kw: tools.append(kw),
        )
    )

    async def run():
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        assert json.loads(await commands[0]("status"))["status"] == "idle"
        assert (
            json.loads(await messaging.worker(tools[0]["handler"], {"action": "status"}))["status"]
            == "idle"
        )

    asyncio.run(run())
    assert calls == [("command", "status"), ("tool", {"action": "status"})]


@pytest.mark.parametrize(
    "mutation",
    ["auth", "slash", "user", "chat", "group", "bot", "internal", "unbound", "profile", "text"],
)
def test_inbound_capture_does_not_grant_authority(messaging, mutation):
    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        if mutation == "auth":
            messaging.state.authorized = False
        elif mutation == "slash":
            messaging.state.slash_allowed = False
        elif mutation == "user":
            messaging.source.user_id = "intruder"
        elif mutation == "chat":
            messaging.source.chat_id = "other"
        elif mutation == "group":
            messaging.source.chat_type = "group"
        elif mutation == "bot":
            messaging.source.is_bot = True
        elif mutation == "internal":
            messaging.event.internal = True
        elif mutation == "unbound":
            messaging.variables["HERMES_SESSION_CHAT_ID"].set("")
        elif mutation == "profile":
            messaging.gateway._resolve_profile_home_for_source = lambda s: messaging.home / "other"
        else:
            messaging.event.text = "changed"
        with pytest.raises(MessagingError):
            await messaging.worker(current_source)

    asyncio.run(run())


def test_command_exact_args_single_use_and_no_tool_permission(messaging):
    async def run():
        from hermes_agent_sync.messaging import (
            MessagingError,
            capture_inbound,
            command_scope,
            require_command,
        )

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with pytest.raises(MessagingError):
            require_command()
        with pytest.raises(MessagingError):
            with command_scope("approve model-choice --writers-paused"):
                pass
        with command_scope("status"):
            require_command()
        with pytest.raises(MessagingError):
            require_command()
        with pytest.raises(MessagingError):
            with command_scope("status"):
                pass

    asyncio.run(run())


def test_child_task_and_ended_turn_cannot_reuse_inbound(messaging):
    from contextvars import copy_context

    from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

    async def run():
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()

        async def child():
            with pytest.raises(MessagingError):
                current_source()

        await asyncio.create_task(child())
        return copy_context()

    inherited = asyncio.run(run())
    with pytest.raises(MessagingError):
        inherited.run(current_source)


def test_gateway_normal_dm_workflow_through_registered_handlers(messaging, service, monkeypatch):  # noqa: F811
    from hermes_agent_sync import messaging as bridge

    # Explicit synthetic provenance seam, not proof of a real adapter.
    monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, left = service
    messaging.state.home = home
    real = build()
    hooks = {}
    commands = []
    tools = []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    store_factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: store_factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        first = await incoming("", {"action": "check"})
        assert first["status"] == "setup-required", first
        pid = first["pending_id"]
        messaging.event.message_id = "setup-message"
        llm.ask = True
        question = await incoming("setup " + pid)
        assert question["status"] == "pending", question
        llm.ask = False
        messaging.event.message_id = "answer-message"
        ready = await incoming("answer " + pid + " " + question["revision"] + " Keep remote")
        assert ready["status"] == "ready", ready
        assert not (home / "SOUL.md").exists()
        denied = await incoming("", {"action": "approve", "pending_id": pid})
        assert denied["status"] == "error"
        messaging.event.message_id = "approve-message"
        done = await incoming("approve " + pid + " " + ready["revision"] + " --writers-paused")
        assert done["status"] == "completed", done
        assert (home / "SOUL.md").read_bytes() == b"remote"

    asyncio.run(run())


def test_gateway_principal_is_stable_across_session_rotation(messaging):
    async def run():
        from hermes_agent_sync.messaging import capture_inbound
        from hermes_agent_sync.native_host import current_identity

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        first = current_identity()
        messaging.variables["HERMES_SESSION_ID"].set("new-session")
        assert current_identity().principal == first.principal
        messaging.source.user_name = "Display label only"
        assert current_identity().principal == first.principal
        messaging.source.user_id = "another-user"
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        assert current_identity().principal != first.principal

    asyncio.run(run())


def test_gateway_memory_guard_requires_live_direct_command(messaging):
    from hermes_agent_sync.memory_guard import MemoryGuardError
    from hermes_agent_sync.snapshot import FileSnapshot

    config = {
        "memory": {
            "memory_enabled": True,
            "user_profile_enabled": True,
            "memory_char_limit": 2200,
            "user_char_limit": 1375,
            "write_approval": False,
        },
        "skills": {"write_approval": True},
    }
    modules = {
        "hermes_cli.config": SimpleNamespace(load_config_readonly=lambda: config),
        "tools.memory_tool": SimpleNamespace(
            get_builtin_memory_store_flags=lambda cfg: (True, True)
        ),
        "tools.memory_tool_store": SimpleNamespace(ENTRY_DELIMITER="\n§\n"),
        "tools.threat_patterns": SimpleNamespace(
            scan_for_threats=lambda text, scope: [], MAX_SCAN_CHARS=65536
        ),
        "tools.write_approval": SimpleNamespace(
            CONFIG_KEY="write_approval",
            MEMORY="memory",
            SKILLS="skills",
            write_approval_enabled=lambda s: False,
        ),
    }
    modules["hermes_constants"] = messaging.modules["hermes_constants"]
    for name, module in modules.items():
        p = messaging.home / (name.replace(".", "_") + ".py")
        p.write_text("# Synthetic native capability")
        module.__file__ = str(p)
        messaging.monkeypatch.setitem(sys.modules, name, module)
    ctx = SimpleNamespace(get_config=lambda n, d=None: n == "memory-guard-enabled")

    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, command_scope
        from hermes_agent_sync.native_host import HostContextError, current_identity, memory_guard

        messaging.event.text = "/profile-sync approve id --writers-paused"
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        principal = current_identity().principal
        after = FileSnapshot("memories/USER.md", b"Exact preferences", 0o100644)
        with pytest.raises((HostContextError, MessagingError)):
            memory_guard(ctx, messaging.home, consent="exact", principal=principal)
        with command_scope("approve id --writers-paused"):
            guard = memory_guard(ctx, messaging.home, consent="exact", principal=principal)
            evidence = guard.bind_approval(after.path, None, after, attestation="exact")
            guard.validate(after.path, None, after, approval=evidence)
            messaging.state.authorized = False
            with pytest.raises((HostContextError, MessagingError, MemoryGuardError)):
                guard.validate(after.path, None, after, approval=evidence)

    asyncio.run(run())


def test_service_command_cannot_bypass_direct_native_command_scope(messaging, service):  # noqa: F811
    from hermes_agent_sync.integration import SyncService

    build, home, llm, left = service
    messaging.state.home = home
    actual = build()
    factory = actual._store
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": actual.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
    )
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def run():
        from hermes_agent_sync.messaging import capture_inbound

        messaging.event.text = "Human text, not a slash command"
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        result = json.loads(SyncService.from_context(ctx).command("check"))
        assert result["status"] == "error", result
        assert not actual.state.read()

    asyncio.run(run())


def test_manifest_declares_genuine_inbound_hook():
    import yaml

    manifest = yaml.safe_load(
        (__import__("pathlib").Path(__file__).parents[1] / "plugin.yaml").read_text()
    )
    assert manifest["provides_hooks"] == ["pre_gateway_dispatch", "on_session_end", "pre_llm_call"]


def test_native_authorization_must_not_reuse_adapter_delegation(messaging):
    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

        calls = []

        def auth(source, *, allow_adapter_delegation=True):
            calls.append(allow_adapter_delegation)
            return allow_adapter_delegation

        messaging.gateway._is_user_authorized_for_source = auth
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with pytest.raises(MessagingError):
            current_source()
        assert calls == [False]

    asyncio.run(run())


def test_turn_end_revokes_copied_context_before_internal_followup(messaging):
    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source
        from hermes_agent_sync.plugin import register

        hooks = {}
        register(
            SimpleNamespace(
                register_hook=lambda n, f: hooks.update({n: f}),
                register_command=lambda *a, **k: None,
                register_tool=lambda **k: None,
            )
        )
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        assert current_source() is messaging.source
        # The native finalizer invokes this in the worker before recursive queued
        # followups. Revocation must affect all copies, not merely worker ContextVar.
        await asyncio.to_thread(hooks["on_session_end"], session_id="")
        with pytest.raises(MessagingError):
            current_source()

    asyncio.run(run())


@pytest.mark.parametrize("marker", ["_hermes_startup_restore_replay", "is_synthetic_heartbeat"])
def test_replayed_or_synthetic_inbound_cannot_authorize(messaging, marker):
    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

        setattr(messaging.event, marker, True)
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with pytest.raises(MessagingError):
            current_source()

    asyncio.run(run())


def test_native_heartbeat_marker_cannot_authorize(messaging):
    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

        messaging.event._heartbeat_session_id = "native-heartbeat"
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with pytest.raises(MessagingError):
            current_source()

    asyncio.run(run())


def test_child_task_cannot_recover_authority_through_executor(messaging):
    async def run():
        from hermes_agent_sync.messaging import (
            MessagingError,
            capture_inbound,
            command_scope,
            current_source,
            require_command,
        )

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()

        async def child():
            with pytest.raises(MessagingError):
                await asyncio.to_thread(current_source)

        await asyncio.create_task(child())
        with command_scope("status"):

            async def command_child():
                with pytest.raises(MessagingError):
                    await asyncio.to_thread(require_command)

            await asyncio.create_task(command_child())

    asyncio.run(run())


def test_command_worker_permit_expires_even_in_copied_context(messaging):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    async def run():
        from hermes_agent_sync.messaging import (
            MessagingError,
            capture_inbound,
            require_command,
            run_command,
        )

        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        holder = []

        def callback():
            holder.append((copy_context(), threading.get_ident()))
            require_command()

        await run_command("status", callback)

        def reuse():
            assert threading.get_ident() == holder[0][1]
            with pytest.raises(MessagingError):
                holder[0][0].run(require_command)

        await asyncio.to_thread(reuse)

    asyncio.run(run())


@pytest.mark.parametrize(
    "mutation", ["thread", "internal", "message", "source", "heartbeat", "session"]
)
def test_registered_worker_requires_exact_original_turn(messaging, mutation):
    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()

        def callback():
            state = messaging.gateway._peek_session_state("")
            if mutation == "thread":
                state.turn.agent._execution_thread_id = -1
            elif mutation == "internal":
                state.turn.ctx._interrupt_depth = 1
            elif mutation == "message":
                state.turn.ctx.inbound_message_id = "another-message"
            elif mutation == "source":
                state.turn.ctx.source = object()
            elif mutation == "heartbeat":
                state.turn.ctx.scheduled_heartbeat = True
            else:
                state.turn.agent.session_id = "another-session"
            with pytest.raises(MessagingError):
                current_source()

        await messaging.worker(callback)

    asyncio.run(run())


def test_delegated_or_other_session_completion_does_not_revoke_parent(messaging):
    async def run():
        from hermes_agent_sync.messaging import capture_inbound, current_source, end_turn

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        delegated = messaging.modules["agent.delegation_context"]
        delegated.is_delegated_child_process_context = lambda: True
        await asyncio.to_thread(end_turn, session_id="child-session", platform="telegram")
        delegated.is_delegated_child_process_context = lambda: False
        assert current_source() is messaging.source
        await asyncio.to_thread(end_turn, session_id="other-session", platform="telegram")
        assert current_source() is messaging.source

    asyncio.run(run())


def test_first_worker_waits_for_native_tracker_publication(messaging):
    async def run():
        from hermes_agent_sync.messaging import capture_inbound, current_source

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        old = messaging.worker

        def callback():
            published = messaging.gateway._peek_session_state("")
            pending = SimpleNamespace(
                turn=SimpleNamespace(
                    ctx=object(), agent=messaging.modules["gateway.run"]._AGENT_PENDING_SENTINEL
                )
            )
            reads = []

            def peek(key):
                reads.append(key)
                return pending if len(reads) == 1 else published

            messaging.gateway._peek_session_state = peek
            assert current_source() is messaging.source
            assert len(reads) >= 2

        await old(callback)

    asyncio.run(run())


def test_revocation_during_tracker_promotion_blocks_original_worker(messaging):
    async def run():
        from hermes_agent_sync import messaging as bridge

        bridge.capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        assert bridge.current_source() is messaging.source

        def callback():
            published = messaging.gateway._peek_session_state("")
            pending = SimpleNamespace(
                turn=SimpleNamespace(
                    ctx=object(), agent=messaging.modules["gateway.run"]._AGENT_PENDING_SENTINEL
                )
            )
            calls = []

            def peek(key):
                calls.append(key)
                return pending if len(calls) == 1 else published

            def pause(delay):
                bridge.end_turn(session_id="", platform="telegram")
                assert bridge._INBOUND.get() is None

            messaging.gateway._peek_session_state = peek
            messaging.monkeypatch.setattr(bridge.time, "sleep", pause)
            with pytest.raises(bridge.MessagingError):
                bridge.current_source()

        await messaging.worker(callback)

    asyncio.run(run())


def test_model_answer_is_rejected_even_when_source_dm_is_verified(messaging, service):  # noqa: F811
    """A human-identified conversation does not make model tool arguments human-authored."""
    from hermes_agent_sync import messaging as bridge

    # Exercise the state machine under a synthetic trusted-host seam only.
    messaging.monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    store_factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: store_factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        first = await incoming("", {"action": "check"})
        pid = first["pending_id"]
        llm.ask = True
        assert (await incoming("setup " + pid))["status"] == "pending"
        before = len(llm.calls)
        result = await incoming(
            "", {"action": "answer", "pending_id": pid, "answer": "Keep remote"}
        )
        assert result["status"] == "error"
        assert len(llm.calls) == before
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


@pytest.mark.parametrize(
    "marker",
    ["_hermes_startup_restore_replay", "is_synthetic_heartbeat", "_heartbeat_session_id"],
)
def test_live_ingress_rejects_automation_or_replay_marked_after_capture(messaging, marker):
    """Admission must recheck the event at use, not trust its initial snapshot."""

    async def run():
        from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        assert current_source() is messaging.source
        setattr(messaging.event, marker, True)
        with pytest.raises(MessagingError):
            current_source()

    asyncio.run(run())


def test_answer_discards_review_when_native_sender_loses_authority_during_wait(messaging, service):  # noqa: F811
    """A slow review cannot outlive the verified human turn that authorized it."""
    from hermes_agent_sync import messaging as bridge

    # Exercise the state machine under a synthetic trusted-host seam only.
    messaging.monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        pid = (await incoming("", {"action": "check"}))["pending_id"]
        llm.ask = True
        question = await incoming("setup " + pid)
        assert question["status"] == "pending"
        messaging.event.message_id = "answer-message"
        llm.ask = False
        complete = llm.complete

        def revoke_during_review(**kwargs):
            result = complete(**kwargs)
            messaging.state.authorized = False
            return result

        llm.complete = revoke_during_review
        result = await incoming("answer " + pid + " " + question["revision"] + " Keep remote")
        assert result["status"] == "error", result
        saved = real.state.read()["pending"]
        assert saved["status"] != "ready"
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


def test_direct_answer_message_cannot_be_replayed_while_question_remains_pending(
    messaging,
    service,  # noqa: F811
):
    """Recapturing an already-consumed platform message is not a new human answer."""
    from hermes_agent_sync import messaging as bridge

    # Exercise the state machine under a synthetic trusted-host seam only.
    messaging.monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        pid = (await incoming("", {"action": "check"}))["pending_id"]
        llm.ask = True
        question = await incoming("setup " + pid)
        assert question["status"] == "pending"
        messaging.event.message_id = "answer-message"
        raw = "answer " + pid + " " + question["revision"] + " Keep remote"
        first = await incoming(raw)
        assert first["status"] == "pending"
        calls = len(llm.calls)
        state = real.state.read()["pending"]
        assert state["answers"] == ["Keep remote"]
        second = await incoming(raw)
        assert second["status"] == "error", second
        assert len(llm.calls) == calls
        assert real.state.read()["pending"]["answers"] == ["Keep remote"]
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


def test_distinct_direct_answer_message_is_not_mistaken_for_replay(messaging):
    from hermes_agent_sync.messaging import capture_inbound, command_message_id, command_scope

    async def run():
        messaging.event.text = "/profile-sync answer work First"
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with command_scope("answer work First"):
            assert command_message_id() == "message-1"
        messaging.event.message_id = "message-2"
        messaging.source.message_id = "message-2"
        messaging.event.text = "/profile-sync answer work Second"
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with command_scope("answer work Second"):
            assert command_message_id() == "message-2"

    asyncio.run(run())


@pytest.mark.parametrize("bad_id", [None, "", "  ", "bad\nidentity", 1])
def test_direct_answer_requires_native_message_id(messaging, bad_id):
    from hermes_agent_sync.messaging import (
        MessagingError,
        capture_inbound,
        command_message_id,
        command_scope,
    )

    async def run():
        messaging.event.message_id = bad_id
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with command_scope("status"):
            with pytest.raises(MessagingError):
                command_message_id()

    asyncio.run(run())


def test_inbound_message_id_cannot_change_after_capture(messaging):
    from hermes_agent_sync.messaging import MessagingError, capture_inbound, current_source

    async def run():
        capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        assert current_source() is messaging.source
        messaging.event.message_id = "replacement"
        with pytest.raises(MessagingError):
            current_source()

    asyncio.run(run())


def test_direct_answer_allows_new_message_for_next_question(messaging, service):  # noqa: F811
    from hermes_agent_sync import messaging as bridge

    # Exercise the state machine under a synthetic trusted-host seam only.
    messaging.monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        pid = (await incoming("", {"action": "check"}))["pending_id"]
        llm.ask = True
        question = await incoming("setup " + pid)
        assert question["status"] == "pending"
        messaging.event.message_id = "answer-first"
        next_question = await incoming(
            "answer " + pid + " " + question["revision"] + " First answer"
        )
        assert next_question["status"] == "pending"
        messaging.event.message_id = "message-2"
        messaging.source.message_id = "message-2"
        llm.ask = False
        result = await incoming(
            "answer " + pid + " " + next_question["revision"] + " Second answer"
        )
        assert result["status"] == "ready", result
        assert real.state.read()["pending"]["answers"] == ["First answer", "Second answer"]
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


def test_direct_answer_after_wait_does_not_publish_when_its_command_scope_is_revoked(
    messaging,
    service,  # noqa: F811
):
    from hermes_agent_sync import messaging as bridge

    # Exercise the state machine under a synthetic trusted-host seam only.
    messaging.monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        from hermes_agent_sync import messaging as bridge

        pid = (await incoming("", {"action": "check"}))["pending_id"]
        llm.ask = True
        question = await incoming("setup " + pid)
        assert question["status"] == "pending"
        messaging.event.message_id = "answer-message"
        llm.ask = False
        complete = llm.complete

        def revoke_command_scope(**kwargs):
            result = complete(**kwargs)
            bridge._INBOUND.get().command_active = False
            return result

        llm.complete = revoke_command_scope
        result = await incoming("answer " + pid + " " + question["revision"] + " Keep remote")
        assert result["status"] == "error", result
        assert real.state.read()["pending"]["status"] != "ready"
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


def test_direct_answer_rechecks_command_authority_after_comparison_before_review(
    messaging,
    service,  # noqa: F811
):
    from hermes_agent_sync import messaging as bridge

    # Exercise the state machine under a synthetic trusted-host seam only.
    messaging.monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def incoming(raw, tool_args=None):
        messaging.event.text = (
            "/profile-sync " + raw if tool_args is None else "Please check profile changes"
        )
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        return json.loads(
            await commands[0](raw)
            if tool_args is None
            else await messaging.worker(tools[0]["handler"], tool_args)
        )

    async def run():
        pid = (await incoming("", {"action": "check"}))["pending_id"]
        llm.ask = True
        question = await incoming("setup " + pid)
        assert question["status"] == "pending"
        messaging.event.message_id = "answer-message"
        calls = len(llm.calls)
        original = SyncService._fresh

        def revoke_after_comparison(self, store, pending):
            result = original(self, store, pending)
            messaging.state.authorized = False
            return result

        messaging.monkeypatch.setattr(SyncService, "_fresh", revoke_after_comparison)
        result = await incoming("answer " + pid + " " + question["revision"] + " Keep remote")
        assert result["status"] == "error", result
        assert len(llm.calls) == calls
        assert real.state.read()["pending"]["answers"] == []
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


@pytest.fixture
def review_blocker_ingress(messaging, service, monkeypatch):  # noqa: F811
    from hermes_agent_sync import messaging as bridge
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    monkeypatch.setattr(bridge, "require_human_command", bridge.require_command)
    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    monkeypatch.setattr(SyncService, "_store", lambda self: factory())
    count = 0

    async def incoming(raw, *, tool=False, message_id=None):
        nonlocal count
        count += 1
        messaging.event.message_id = message_id or f"review-blocker-{count}"
        messaging.source.message_id = messaging.event.message_id
        messaging.event.text = "check profile" if tool else "/profile-sync " + raw
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        result = (
            await messaging.worker(tools[0]["handler"], {"action": "check"})
            if tool
            else await commands[0](raw)
        )
        return json.loads(result)

    return SimpleNamespace(real=real, home=home, llm=llm, incoming=incoming, messaging=messaging)


def test_review_blocker_revoked_during_apply(review_blocker_ingress, monkeypatch):
    from hermes_agent_sync.execution import SyncExecutor

    r = review_blocker_ingress
    original = SyncExecutor._execute

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert ready["status"] == "ready"

        def revoke(self, *args, **kwargs):
            r.messaging.state.authorized = False
            return original(self, *args, **kwargs)

        monkeypatch.setattr(SyncExecutor, "_execute", revoke)
        result = await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused")
        assert result["status"] == "error", result
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_no_retry_after_revoked_answer(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        r.llm.ask = True
        question = await r.incoming("setup " + pid)
        assert question["status"] == "pending"
        calls = []

        def fail(**kwargs):
            calls.append(r.messaging.state.authorized)
            r.messaging.state.authorized = False
            raise TimeoutError("synthetic")

        r.llm.complete = fail
        result = await r.incoming("answer " + pid + " " + question["revision"] + " first")
        assert result["status"] == "error"
        assert calls == [True]
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_distinct_stale_answer_not_bound_to_new_question(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        r.llm.ask = True
        question = await r.incoming("setup " + pid)
        assert question["status"] == "pending"
        first = await r.incoming("answer " + pid + " " + question["revision"] + " first")
        assert first["status"] == "pending"
        calls = len(r.llm.calls)
        result = await r.incoming(
            "answer " + pid + " " + question["revision"] + " delayed-first-question"
        )
        assert result["status"] == "error", result
        assert len(r.llm.calls) == calls
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_rejected_approval_replay_after_restart(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        initial = await r.incoming("", tool=True)
        pid = initial["pending_id"]
        msg = "replayed-approval-id"
        raw = "approve " + pid + " " + initial["revision"] + " --writers-paused"
        first = await r.incoming(raw, message_id=msg)
        assert first["status"] == "error"
        assert (await r.incoming("setup " + pid))["status"] == "ready"
        replay = await r.incoming(raw, message_id=msg)
        assert replay["status"] == "error", replay
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_busy_rejection_remains_consumed_after_restart(review_blocker_ingress):
    from hermes_agent_sync.safe_io import JournalStore

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert ready["status"] == "ready"
        raw = "approve " + pid + " " + ready["revision"] + " --writers-paused"
        with JournalStore(r.real.state.path).locked():
            assert (await r.incoming(raw, message_id="busy-approval"))["status"] == "error"
        assert (await r.incoming(raw, message_id="busy-approval"))["status"] == "error"
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_cancelling_task_revokes_worker_immediately(messaging):
    from hermes_agent_sync import messaging as bridge

    async def run():
        bridge.capture_inbound(event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        with bridge.command_scope("status"):
            task = asyncio.current_task()
            task.cancel()
            try:
                with pytest.raises(bridge.MessagingError):
                    bridge.require_command()
            finally:
                task.uncancel()
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    pass

    asyncio.run(run())


@pytest.mark.parametrize("action", ["delete", "recover"])
def test_review_blocker_rejected_privileged_id_never_reusable(action, review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        initial = await r.incoming("", tool=True)
        pid = initial["pending_id"]
        suffix = " SOUL.md" if action == "delete" else " continue --writers-paused"
        raw = action + " " + pid + " " + initial["revision"] + suffix
        assert (await r.incoming(raw, message_id="rejected-privileged"))["status"] == "error"
        ready = await r.incoming("setup " + pid)
        assert ready["status"] == "ready"
        assert (await r.incoming(raw, message_id="rejected-privileged"))["status"] == "error"
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_approval_requires_shown_revision(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert ready["status"] == "ready"
        assert (await r.incoming("approve " + pid + " --writers-paused"))["status"] == "error"
        assert not (r.home / "SOUL.md").exists()
        result = await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused")
        assert result["status"] == "completed", result
        assert (r.home / "SOUL.md").read_bytes() == b"remote"

    asyncio.run(run())


def test_review_blocker_concurrent_duplicate_receipts_one_winner(service):  # noqa: F811
    import threading

    build, home, _, _ = service
    gate = threading.Barrier(2)
    outcomes = []

    def attempt():
        svc = build()
        gate.wait()
        try:
            svc._consume_command(svc._identity(), "same-native-message")
            outcomes.append("accepted")
        except Exception:
            outcomes.append("rejected")

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["accepted", "rejected"]
    from hermes_agent_sync.integration import IntegrationError

    with pytest.raises(IntegrationError):
        build()._consume_command(build()._identity(), "same-native-message")
    assert not (home / "SOUL.md").exists()


def test_review_blocker_default_false_bot_flag_is_not_human_proof(messaging, service):  # noqa: F811
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    build, home, llm, _ = service
    messaging.state.home = home
    real = build()
    hooks, commands, tools = {}, [], []
    ctx = SimpleNamespace(
        get_config=lambda n, d=None: {
            "data-repo-url": real.repo_url,
            "data-repo-branch": "master",
        }.get(n, d),
        llm=llm,
        register_hook=lambda n, f: hooks.update({n: f}),
        register_tool=lambda **kw: tools.append(kw),
        register_command=lambda n, f, **kw: commands.append(f),
    )
    register(ctx)
    factory = real._store
    messaging.monkeypatch.setattr(SyncService, "_store", lambda self: factory())

    async def run():
        messaging.event.text = "please check"
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        check = await messaging.worker(tools[0]["handler"], {"action": "check"})
        pid = json.loads(check)["pending_id"]
        messaging.event.text = "/profile-sync setup " + pid
        messaging.event.message_id = "setup-no-native-origin"
        hooks["pre_gateway_dispatch"](event=messaging.event, gateway=messaging.gateway)
        messaging.bind()
        result = json.loads(await commands[0]("setup " + pid))
        assert result["status"] == "error", result
        assert not llm.calls
        assert not (home / "SOUL.md").exists()

    asyncio.run(run())


def test_review_blocker_distinct_concurrent_commands_both_are_durably_spent(service):  # noqa: F811
    import threading

    from hermes_agent_sync.integration import IntegrationError

    build, _, _, _ = service
    gate = threading.Barrier(2)
    outcomes = []

    def attempt(message):
        svc = build()
        gate.wait()
        try:
            svc._consume_command(svc._identity(), message)
            outcomes.append("spent")
        except Exception:
            outcomes.append("error")

    threads = [
        threading.Thread(target=attempt, args=(message,))
        for message in ("concurrent-first", "concurrent-second")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["spent", "spent"]
    for message in ("concurrent-first", "concurrent-second"):
        with pytest.raises(IntegrationError):
            build()._consume_command(build()._identity(), message)


def test_manual_tool_check_with_approved_rules_accepts_live_agent_turn(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert ready["status"] == "ready"
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed", completed
        (r.home / "SOUL.md").write_bytes(b"local change")
        calls = len(r.llm.calls)
        result = await r.incoming("", tool=True)
        assert result["status"] == "ready", result
        assert len(r.llm.calls) == calls + 1
        assert result["results"][0]["text"] == "local change"
        assert r.real.state.read()["pending"]["status"] == "ready"
        assert (r.home / "SOUL.md").read_bytes() == b"local change"

    asyncio.run(run())


@pytest.mark.parametrize(
    "boundary", ["before-model", "during-model", "before-retry", "after-model-comparison"]
)
def test_manual_tool_review_discards_revoked_agent_turn(
    review_blocker_ingress, monkeypatch, boundary
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert ready["status"] == "ready"
        result = await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused")
        assert result["status"] == "completed", result
        secret = b"local private change"
        (r.home / "SOUL.md").write_bytes(secret)
        baseline = r.real._store().baseline()
        calls = []
        at_revocation = []
        original_complete = r.llm.complete
        original_fresh = SyncService._fresh
        fresh_calls = []

        def revoke():
            at_revocation.append(r.real.state.read())
            agent = r.messaging.gateway._peek_session_state(None).turn.agent
            agent._execution_thread_id = -1

        def fresh(self, *args):
            result = original_fresh(self, *args)
            fresh_calls.append(1)
            if (boundary == "before-model" and len(fresh_calls) == 1) or (
                boundary == "after-model-comparison" and len(fresh_calls) == 2
            ):
                revoke()
            return result

        def complete(**kwargs):
            calls.append(1)
            if boundary == "before-retry":
                revoke()
                return SimpleNamespace(text="invalid synthetic response")
            result = original_complete(**kwargs)
            if boundary == "during-model":
                revoke()
            return result

        monkeypatch.setattr(SyncService, "_fresh", fresh)
        r.llm.complete = complete
        output = await r.incoming("", tool=True)
        assert output["status"] == "error", output
        assert secret.decode() not in json.dumps(output)
        assert calls == ([] if boundary == "before-model" else [1])
        assert len(at_revocation) == 1
        assert r.real.state.read() == at_revocation[0]
        pending = r.real.state.read()["pending"]
        assert pending["status"] == "reviewing"
        assert pending["review"] is None
        assert r.real.journal.read() is None
        assert r.real._store().baseline() == baseline
        assert (r.home / "SOUL.md").read_bytes() == secret

    asyncio.run(run())


def test_manual_tool_review_retries_while_agent_turn_remains_authorized(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed"
        (r.home / "SOUL.md").write_bytes(b"retry local change")
        original = r.llm.complete
        calls = []

        def retry(**kwargs):
            calls.append(1)
            return (
                SimpleNamespace(text="invalid synthetic response")
                if len(calls) == 1
                else original(**kwargs)
            )

        r.llm.complete = retry
        result = await r.incoming("", tool=True)
        assert result["status"] == "ready", result
        assert calls == [1, 1]
        assert result["results"][0]["text"] == "retry local change"

    asyncio.run(run())


def test_setup_discards_review_after_command_scope_is_revoked(review_blocker_ingress):
    from hermes_agent_sync import messaging as bridge

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        complete = r.llm.complete
        at_revocation = []

        def revoke(**kwargs):
            result = complete(**kwargs)
            at_revocation.append(r.real.state.read())
            bridge._INBOUND.get().command_active = False
            return result

        r.llm.complete = revoke
        output = await r.incoming("setup " + pid)
        assert output["status"] == "error", output
        assert "remote" not in json.dumps(output)
        assert len(at_revocation) == 1
        assert r.real.state.read() == at_revocation[0]
        assert r.real.state.read()["pending"]["review"] is None
        assert not (r.home / "SOUL.md").exists()

    asyncio.run(run())


def test_manual_tool_revoked_during_comparison_creates_no_pending_state(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync import integration

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed"
        (r.home / "SOUL.md").write_bytes(b"private comparison")
        before = r.real.state.read()
        assert before["pending"] is None
        baseline = r.real._store().baseline()
        calls = len(r.llm.calls)
        original = integration.prepare_comparison

        def revoke(*args, **kwargs):
            prepared = original(*args, **kwargs)
            r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1
            return prepared

        monkeypatch.setattr(integration, "prepare_comparison", revoke)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error", result
        assert "private comparison" not in json.dumps(result)
        assert len(r.llm.calls) == calls
        assert r.real.state.read() == before
        assert r.real.journal.read() is None
        assert r.real._store().baseline() == baseline
        assert (r.home / "SOUL.md").read_bytes() == b"private comparison"

    asyncio.run(run())


def test_manual_tool_noop_succeeds_on_live_agent_turn(review_blocker_ingress):
    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed"
        calls = len(r.llm.calls)
        result = await r.incoming("", tool=True)
        assert result["status"] == "no-op", result
        assert len(r.llm.calls) == calls
        assert (r.home / "SOUL.md").read_bytes() == b"remote"
        assert r.real.journal.read() is None

    asyncio.run(run())


def test_slash_check_rejects_revoked_command_scope_even_when_agent_thread_is_live(
    review_blocker_ingress,
):
    from hermes_agent_sync import messaging as bridge

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed"
        (r.home / "SOUL.md").write_bytes(b"private slash review")
        original = r.llm.complete
        at_revocation = []

        def revoke(**kwargs):
            result = original(**kwargs)
            binding = bridge._INBOUND.get()
            binding.command_active = False
            agent = r.messaging.gateway._peek_session_state(None).turn.agent
            agent._execution_thread_id = threading.get_ident()
            at_revocation.append(r.real.state.read())
            return result

        r.llm.complete = revoke
        result = await r.incoming("check")
        assert result["status"] == "error", result
        assert "private slash review" not in json.dumps(result)
        assert len(at_revocation) == 1
        assert r.real.state.read() == at_revocation[0]
        assert r.real.state.read()["pending"]["review"] is None
        assert (r.home / "SOUL.md").read_bytes() == b"private slash review"

    asyncio.run(run())


def test_manual_tool_revoked_during_pin_does_not_save_pending(review_blocker_ingress, monkeypatch):
    from hermes_agent_sync.git_store import GitStore

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed"
        (r.home / "SOUL.md").write_bytes(b"private pinned input")
        before = r.real.state.read()
        calls = len(r.llm.calls)
        original = GitStore.pin
        pinned = []

        def revoke(self, *args, **kwargs):
            pinned.append(args[0])
            result = original(self, *args, **kwargs)
            r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1
            return result

        monkeypatch.setattr(GitStore, "pin", revoke)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error", result
        assert "private pinned input" not in json.dumps(result)
        assert len(r.llm.calls) == calls
        assert len(pinned) == 1
        store = r.real._store()
        assert store._transaction_refs(store._transaction_prefix(pinned[0])) == {}
        assert r.real.state.read() == before
        assert r.real.journal.read() is None
        assert (r.home / "SOUL.md").read_bytes() == b"private pinned input"

    asyncio.run(run())


def test_manual_tool_existing_pending_revoked_during_fresh_does_not_save_stale(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        first = await r.incoming("", tool=True)
        assert first["status"] == "setup-required"
        (r.home / "SOUL.md").write_bytes(b"new private input")
        before = r.real.state.read()
        original = SyncService._fresh
        calls = []

        def revoked(self, *args):
            result = original(self, *args)
            calls.append(result[1])
            r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1
            return result

        monkeypatch.setattr(SyncService, "_fresh", revoked)
        result = await r.incoming("", tool=True)
        assert calls == [False]
        assert result["status"] == "error", result
        assert r.real.state.read() == before
        assert r.real.journal.read() is None

    asyncio.run(run())


def test_manual_tool_revoked_during_review_presentation_does_not_save_ready(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        completed = await r.incoming(
            "approve " + pid + " " + ready["revision"] + " --writers-paused"
        )
        assert completed["status"] == "completed"
        (r.home / "SOUL.md").write_bytes(b"private reviewed input")
        original = SyncService._output
        at_revocation = []

        def revoked(self, pending):
            result = original(self, pending)
            if pending["status"] == "ready" and not at_revocation:
                at_revocation.append(r.real.state.read())
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1
            return result

        monkeypatch.setattr(SyncService, "_output", revoked)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error", result
        assert len(at_revocation) == 1
        assert at_revocation[0]["pending"]["status"] == "reviewing"
        assert r.real.state.read() == at_revocation[0]
        assert r.real.journal.read() is None

    asyncio.run(run())


@pytest.mark.parametrize("concurrent", [False, True])
def test_manual_tool_revoked_during_stale_save_preserves_current_state(
    review_blocker_ingress, monkeypatch, concurrent
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        assert (await r.incoming("", tool=True))["status"] == "setup-required"
        (r.home / "SOUL.md").write_bytes(b"new input")
        before = r.real.state.read()
        original = SyncService._save
        saved = []
        concurrent_state = []

        def revoked(self, state):
            original(self, state)
            if state["pending"] and state["pending"]["status"] == "stale" and not saved:
                saved.append(1)
                if concurrent:
                    other = self._load()
                    other["pending"]["preview"] = "newer independent change"
                    original(self, other)
                    concurrent_state.append(self.state.read())
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1

        monkeypatch.setattr(SyncService, "_save", revoked)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error"
        assert saved == [1]
        assert r.real.state.read() == (concurrent_state[0] if concurrent else before)

    asyncio.run(run())


@pytest.mark.parametrize("concurrent", [False, True])
def test_manual_tool_revoked_during_ready_save_preserves_current_state(
    review_blocker_ingress, monkeypatch, concurrent
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert (await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused"))[
            "status"
        ] == "completed"
        (r.home / "SOUL.md").write_bytes(b"reviewed input")
        original = SyncService._save
        before = []
        concurrent_state = []

        def revoked(self, state):
            target = state["pending"] and state["pending"]["status"] == "ready"
            if target and not before:
                before.append(self.state.read())
            original(self, state)
            if target and len(before) == 1:
                before.append(None)
                if concurrent:
                    other = self._load()
                    other["pending"]["preview"] = "newer independent change"
                    original(self, other)
                    concurrent_state.append(self.state.read())
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1

        monkeypatch.setattr(SyncService, "_save", revoked)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error"
        assert len(before) == 2
        assert before[0]["pending"]["status"] == "reviewing"
        assert r.real.state.read() == (concurrent_state[0] if concurrent else before[0])

    asyncio.run(run())


def test_manual_tool_revoked_during_stale_save_readback_restores_state(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        assert (await r.incoming("", tool=True))["status"] == "setup-required"
        (r.home / "SOUL.md").write_bytes(b"new input")
        before = r.real.state.read()
        original_save = SyncService._save
        original_load = SyncService._load
        phase = []

        def save(self, state):
            original_save(self, state)
            if state["pending"] and state["pending"]["status"] == "stale":
                phase.append("saved")

        def load(self):
            result = original_load(self)
            if phase == ["saved"]:
                phase.append("readback")
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1
            return result

        monkeypatch.setattr(SyncService, "_save", save)
        monkeypatch.setattr(SyncService, "_load", load)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error"
        assert phase == ["saved", "readback"]
        assert r.real.state.read() == before

    asyncio.run(run())


@pytest.mark.parametrize("concurrent", [False, True])
def test_manual_noop_revoked_during_execution_identity_save(
    review_blocker_ingress, monkeypatch, concurrent
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert (await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused"))[
            "status"
        ] == "completed"
        original = SyncService._save
        baseline = r.real._store().baseline()
        before = []
        concurrent_state = []

        def revoked(self, state):
            pending = state["pending"]
            target = pending and pending.get("execution_identity") is not None
            if target and not before:
                before.append(self.state.read())
            original(self, state)
            if target and len(before) == 1:
                before.append(None)
                if concurrent:
                    other = self._load()
                    other["pending"]["preview"] = "newer independent change"
                    original(self, other)
                    concurrent_state.append(self.state.read())
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1

        monkeypatch.setattr(SyncService, "_save", revoked)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error"
        assert len(before) == 2
        assert r.real.state.read() == (concurrent_state[0] if concurrent else before[0])
        assert r.real._store().baseline() == baseline
        assert r.real.journal.read() is None

    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["fresh", "review-render"])
def test_manual_tool_preserves_concurrent_pending_state_before_saving(
    review_blocker_ingress, monkeypatch, boundary
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        if boundary == "fresh":
            assert (await r.incoming("", tool=True))["status"] == "setup-required"
            (r.home / "SOUL.md").write_bytes(b"new input")
        else:
            pid = (await r.incoming("", tool=True))["pending_id"]
            ready = await r.incoming("setup " + pid)
            assert (
                await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused")
            )["status"] == "completed"
            (r.home / "SOUL.md").write_bytes(b"new input")
        name = "_fresh" if boundary == "fresh" else "_output"
        original = getattr(SyncService, name)
        changed = []

        def mutate(self, *args):
            result = original(self, *args)
            if not changed and (boundary == "fresh" or args[0]["status"] == "ready"):
                other = self._load()
                other["pending"]["preview"] = "newer independent change"
                self._save(other)
                changed.append(self.state.read())
            return result

        monkeypatch.setattr(SyncService, name, mutate)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error"
        assert len(changed) == 1
        assert r.real.state.read() == changed[0]
        assert r.real.journal.read() is None

    asyncio.run(run())


def test_manual_tool_unchanged_pending_revoked_during_presentation_returns_error(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        assert (await r.incoming("", tool=True))["status"] == "setup-required"
        before = r.real.state.read()
        original = SyncService._output
        calls = []

        def revoked(self, pending):
            result = original(self, pending)
            calls.append(1)
            r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1
            return result

        monkeypatch.setattr(SyncService, "_output", revoked)
        result = await r.incoming("", tool=True)
        assert calls == [1]
        assert result["status"] == "error"
        assert r.real.state.read() == before

    asyncio.run(run())


def test_manual_tool_revoked_during_new_pending_save_keeps_recoverable_pins(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        original = SyncService._save
        saved = []

        def revoked(self, state):
            original(self, state)
            if state["pending"] and not saved:
                saved.append(self.state.read())
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1

        monkeypatch.setattr(SyncService, "_save", revoked)
        result = await r.incoming("", tool=True)
        assert result["status"] == "error"
        assert len(saved) == 1
        assert r.real.state.read()["pending"] is None
        store = r.real._store()
        pid = saved[0]["pending"]["id"]
        assert store._transaction_refs(store._transaction_prefix(pid)) == {}

    asyncio.run(run())


def test_manual_tool_revoked_during_new_save_keeps_pins_for_newer_state(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        original = SyncService._save
        newer = []

        def revoked(self, state):
            original(self, state)
            if state["pending"] and not newer:
                other = self._load()
                other["pending"]["preview"] = "newer independent change"
                original(self, other)
                newer.append(self.state.read())
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1

        monkeypatch.setattr(SyncService, "_save", revoked)
        assert (await r.incoming("", tool=True))["status"] == "error"
        assert len(newer) == 1
        assert r.real.state.read() == newer[0]
        store = r.real._store()
        pid = newer[0]["pending"]["id"]
        assert store._transaction_refs(store._transaction_prefix(pid))

    asyncio.run(run())


def test_manual_tool_revoked_during_reviewing_save_does_not_call_model(
    review_blocker_ingress, monkeypatch
):
    from hermes_agent_sync.integration import SyncService

    r = review_blocker_ingress

    async def run():
        pid = (await r.incoming("", tool=True))["pending_id"]
        ready = await r.incoming("setup " + pid)
        assert (await r.incoming("approve " + pid + " " + ready["revision"] + " --writers-paused"))[
            "status"
        ] == "completed"
        (r.home / "SOUL.md").write_bytes(b"new input")
        original = SyncService._save
        before = []
        calls = len(r.llm.calls)

        def revoked(self, state):
            pending = state["pending"]
            target = pending and pending["status"] == "reviewing" and "binding" in pending
            if target and not before:
                before.append(self.state.read())
            original(self, state)
            if target and len(before) == 1:
                before.append(None)
                r.messaging.gateway._peek_session_state(None).turn.agent._execution_thread_id = -1

        monkeypatch.setattr(SyncService, "_save", revoked)
        assert (await r.incoming("", tool=True))["status"] == "error"
        assert len(before) == 2
        assert r.real.state.read() == before[0]
        assert len(r.llm.calls) == calls

    asyncio.run(run())
