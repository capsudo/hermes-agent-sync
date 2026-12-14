"""Synthetic native capability modules; never load a live profile configuration."""

import importlib
import os
import sys
from contextvars import ContextVar
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest


def api():
    assert importlib.util.find_spec("hermes_agent_sync.native_host") is not None, (
        "Native host adapter has not been implemented"
    )
    return importlib.import_module("hermes_agent_sync.native_host")


@pytest.fixture
def host(monkeypatch, tmp_path):
    home = tmp_path / "profile"
    home.mkdir()
    env = {
        "HERMES_SESSION_PLATFORM": "cli",
        "HERMES_SESSION_SOURCE": "cli",
        "HERMES_SESSION_ID": "human-session",
    }
    constants = SimpleNamespace(get_hermes_home=lambda: home)
    delegated = SimpleNamespace(is_delegated_child_process_context=lambda: False)
    context = SimpleNamespace(get_session_env=lambda key, default="": env.get(key, default))

    # Match agent.session_source.session_source_for, including its CLI fallback
    # and one-shot handling; a source-or-platform double misses native UI shapes.
    def session_source_for(platform):
        source = str(context.get_session_env("HERMES_SESSION_SOURCE", "") or "").strip()
        single_query = context.get_session_env("HERMES_SINGLE_QUERY_SESSION", "") == "1"
        explicit = context.get_session_env("HERMES_SESSION_SOURCE_EXPLICIT", "") == "1"
        if single_query and not explicit and source in {"tui", "desktop"}:
            source = ""
        if single_query and not source and (platform or "cli") == "cli":
            return "oneshot"
        return source or platform or "cli"

    source_module = SimpleNamespace(session_source_for=session_source_for)
    modules = {
        "hermes_constants": constants,
        "gateway.session_context": context,
        "agent.delegation_context": delegated,
        "agent.session_source": source_module,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    return SimpleNamespace(home=home, env=env, modules=modules)


@pytest.fixture
def classic_cli(host):
    """Native CLI publishes only SID; source/platform are absent, not 'cli'.

    Model gateway.session_context's ContextVar-first reader and SID publisher;
    session_source_for above follows the installed native source contract.
    No live module, process environment, profile config or agent is loaded.
    """
    host.env.clear()
    unset = object()
    sid = ContextVar("test_classic_cli_sid", default=unset)

    def get_session_env(name, default=""):
        value = sid.get() if name == "HERMES_SESSION_ID" else unset
        return host.env.get(name, default) if value is unset else value

    def publish_session_id(value):
        sid.set(value)
        host.env["HERMES_SESSION_ID"] = value

    context = host.modules["gateway.session_context"]
    context.get_session_env = get_session_env
    context.session_is_messaging_surface = lambda: False
    publish_session_id("native-cli-session")
    commands = []
    config = {"data-repo-url": "https://example.invalid/profile.git", "data-repo-branch": "main"}
    from hermes_agent_sync.plugin import register

    register(
        SimpleNamespace(
            get_config=lambda key, default=None: config.get(key, default),
            register_hook=lambda *args, **kwargs: None,
            register_tool=lambda **kwargs: None,
            register_command=lambda name, handler, **kwargs: commands.append(handler),
        )
    )

    def dispatch(raw_args):
        import json

        # cli.HermesCLI._run_plugin_slash_command invokes handler(user_args)
        # without any session/source keywords, then resolves/prints the result.
        return json.loads(commands[0](raw_args))

    assert get_session_env("HERMES_SESSION_ID") == "native-cli-session"
    assert get_session_env("HERMES_SESSION_PLATFORM") == ""
    assert get_session_env("HERMES_SESSION_SOURCE") == ""
    assert host.modules["agent.session_source"].session_source_for("") == "cli"
    return SimpleNamespace(
        host=host, dispatch=dispatch, publish=publish_session_id, get=get_session_env
    )


@pytest.mark.parametrize("attended", [True, False])
def test_classic_cli_raw_command_requires_live_terminal_attendance(
    classic_cli, monkeypatch, attended
):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: attended))
    result = classic_cli.dispatch("status")
    if attended:
        assert result == {"status": "idle"}
        identity = api().current_identity()
        assert identity.platform == "cli"
        assert identity.session_id == "native-cli-session"
        assert identity.profile_home == classic_cli.host.home
        assert api()._bound_identity(identity.principal) == identity
    else:
        assert result["status"] == "error"
        with pytest.raises(api().HostContextError):
            api().current_identity()


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="Requires POSIX terminal descriptors")
@pytest.mark.parametrize("attended", [True, False])
def test_classic_cli_transport_with_real_terminal_or_pipe(classic_cli, monkeypatch, attended):
    reader, writer = os.openpty() if attended else os.pipe()
    input_fd = writer if attended else reader
    other_fd = reader if attended else writer
    try:
        with os.fdopen(input_fd, "r", encoding="utf-8") as stream:
            monkeypatch.setattr(sys, "stdin", stream)
            assert sys.stdin.isatty() is attended
            assert classic_cli.dispatch("status")["status"] == ("idle" if attended else "error")
    finally:
        os.close(other_fd)


@pytest.mark.parametrize("session_key", ["", "inherited-key"])
def test_classic_cli_live_terminal_requires_actual_host_sid(classic_cli, monkeypatch, session_key):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    classic_cli.publish("")
    # Explicitly cleared ContextVar must mask a stale process-environment SID.
    classic_cli.host.env.update(
        HERMES_SESSION_ID="stale-parent-session", HERMES_SESSION_KEY=session_key
    )
    assert classic_cli.get("HERMES_SESSION_ID") == ""
    assert classic_cli.dispatch("status")["status"] == "error"
    with pytest.raises(api().HostContextError):
        api().current_identity()


@pytest.mark.parametrize(
    "change",
    [
        {"HERMES_CRON_SESSION": "1"},
        {"HERMES_KANBAN_TASK": "task"},
        {"HERMES_SINGLE_QUERY_SESSION": "1"},
        {"HERMES_SESSION_SOURCE": "cron"},
        {"HERMES_SESSION_SOURCE": "oneshot"},
        {"HERMES_SESSION_SOURCE": "subagent"},
        {"HERMES_SESSION_SOURCE": "tool"},
        {"HERMES_SESSION_SOURCE": "background_review"},
        {"HERMES_SESSION_SOURCE": "cli"},
        {"HERMES_SESSION_SOURCE": " "},
        {"HERMES_SESSION_PLATFORM": "api_server"},
    ],
)
def test_classic_cli_live_terminal_does_not_override_unattended_context(
    classic_cli, monkeypatch, change
):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    classic_cli.host.env.update(change)
    assert classic_cli.dispatch("status")["status"] == "error"
    with pytest.raises(api().HostContextError):
        api().current_identity()


def test_classic_cli_live_terminal_still_rejects_delegation(classic_cli, monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    classic_cli.host.modules["agent.delegation_context"].is_delegated_child_process_context = (
        lambda: True
    )
    assert classic_cli.dispatch("status")["status"] == "error"
    with pytest.raises(api().HostContextError):
        api().current_identity()


@pytest.mark.parametrize("stdin_kind", ["missing", "closed", "unavailable", "not-bool"])
def test_classic_cli_unavailable_terminal_fails_closed(classic_cli, monkeypatch, stdin_kind):
    def unavailable():
        raise OSError("Terminal unavailable")

    if stdin_kind == "missing":
        stream = None
    elif stdin_kind == "closed":
        with (classic_cli.host.home / "closed-input").open("w", encoding="utf-8") as stream:
            pass
    elif stdin_kind == "unavailable":
        stream = SimpleNamespace(isatty=unavailable)
    else:
        stream = SimpleNamespace(isatty=lambda: "true")
    monkeypatch.setattr(sys, "stdin", stream)
    assert classic_cli.dispatch("status")["status"] == "error"
    with pytest.raises(api().HostContextError):
        api().current_identity()


def test_classic_cli_rechecks_live_terminal_for_bound_principal(classic_cli, monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    identity = api().current_identity()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(api().HostContextError):
        api()._bound_identity(identity.principal)


def test_local_identity_uses_host_profile_and_context_and_is_immutable(host):
    identity = api().current_identity()
    assert identity.profile_home == host.home
    assert api().owning_home() == host.home
    assert identity.profile_fingerprint == (
        str(host.home),
        host.home.stat().st_dev,
        host.home.stat().st_ino,
    )
    assert identity.session_id == "human-session"
    assert identity.principal == identity.key
    assert identity.key == api().current_identity().key
    with pytest.raises(FrozenInstanceError):
        identity.profile_home = Path("/forged")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"session_id": "forged"},
        {"session_key": "forged"},
        {"platform": "desktop"},
        {"session_id": 17},
        {"session_key": None},
        {"platform": True},
    ],
)
def test_explicit_host_command_values_must_match_context(host, kwargs):
    with pytest.raises(api().HostContextError):
        api().current_identity(**kwargs)


@pytest.mark.parametrize(
    "change",
    [
        {"HERMES_SESSION_ID": ""},
        {"HERMES_SESSION_SOURCE": "cron"},
        {"HERMES_SESSION_SOURCE": "oneshot"},
        {"HERMES_SESSION_SOURCE": "subagent"},
        {"HERMES_SESSION_SOURCE": "background_review"},
        {"HERMES_SESSION_PLATFORM": "api_server"},
        {"HERMES_CRON_SESSION": "1"},
        {"HERMES_KANBAN_TASK": "task"},
        {"HERMES_SINGLE_QUERY_SESSION": "1"},
        {"HERMES_SESSION_ID": "  "},
    ],
)
def test_unattended_or_unidentified_context_fails_closed(host, change):
    host.env.update(change)
    with pytest.raises(api().HostContextError):
        api().current_identity()


def test_native_delegation_predicate_blocks_inherited_human_context(host):
    host.modules["agent.delegation_context"].is_delegated_child_process_context = lambda: True
    with pytest.raises(api().HostContextError):
        api().current_identity()


@pytest.mark.parametrize("surface", ["cli", "tui", "desktop", "local"])
def test_attended_local_commands_without_source_use_trusted_session_key(host, surface):
    host.env.update(
        HERMES_SESSION_PLATFORM=surface,
        HERMES_SESSION_SOURCE=surface,
        HERMES_SESSION_ID="",
        HERMES_SESSION_KEY="local:routing",
    )
    ident = api().current_identity(platform=surface, session_key="local:routing", source=None)
    assert ident.session_key == "local:routing"
    assert ident.key == api().current_identity().key


@pytest.mark.parametrize("surface", ["tui", "desktop"])
@pytest.mark.parametrize("session_var", ["HERMES_SESSION_ID", "HERMES_SESSION_KEY"])
def test_native_ui_source_only_context_owns_identity_without_platform(host, surface, session_var):
    # tui_gateway.server._set_session_context supplies source, sid/key, not platform.
    host.env.update(
        HERMES_SESSION_PLATFORM="",
        HERMES_SESSION_SOURCE=surface,
        HERMES_SESSION_ID="",
        HERMES_SESSION_KEY="",
    )
    host.env[session_var] = "native-ui-session"
    identity = api().current_identity()
    assert identity.platform == surface
    assert identity.profile_home == host.home
    assert identity.principal == api().current_identity().principal
    assert api()._bound_identity(identity.principal) == identity


@pytest.mark.parametrize("surface", ["tui", "desktop"])
@pytest.mark.parametrize(
    "change",
    [
        {"HERMES_CRON_SESSION": "1"},
        {"HERMES_KANBAN_TASK": "task"},
        {"HERMES_SINGLE_QUERY_SESSION": "1"},
        {"HERMES_SESSION_SOURCE": "cron"},
        {"HERMES_SESSION_SOURCE": "oneshot"},
        {"HERMES_SESSION_SOURCE": "subagent"},
        {"HERMES_SESSION_SOURCE": "background_review"},
        {"HERMES_SESSION_SOURCE": ""},
        {"HERMES_SESSION_ID": "", "HERMES_SESSION_KEY": ""},
        {"HERMES_SESSION_PLATFORM": "api_server"},
        {"HERMES_SESSION_ID": " bad-id"},
    ],
)
def test_source_only_native_ui_does_not_bypass_unattended_or_identity_guards(host, surface, change):
    host.env.update(HERMES_SESSION_PLATFORM="", HERMES_SESSION_SOURCE=surface)
    host.env.update(change)
    with pytest.raises(api().HostContextError):
        api().current_identity()


@pytest.mark.parametrize("surface", ["tui", "desktop"])
def test_source_only_native_ui_still_rejects_delegated_children(host, surface):
    host.env.update(HERMES_SESSION_PLATFORM="", HERMES_SESSION_SOURCE=surface)
    host.modules["agent.delegation_context"].is_delegated_child_process_context = lambda: True
    with pytest.raises(api().HostContextError):
        api().current_identity()


@pytest.mark.parametrize("surface", ["tui", "desktop"])
def test_native_ui_source_only_raw_command_reaches_real_service(host, surface):
    import json

    from hermes_agent_sync.plugin import register

    host.env.update(
        HERMES_SESSION_PLATFORM="",
        HERMES_SESSION_SOURCE=surface,
        HERMES_SESSION_KEY="native-ui-routing",
    )
    # The messaging helper reads the same native platform/source context.
    host.modules["gateway.session_context"].session_is_messaging_surface = lambda: False
    commands = []
    config = {"data-repo-url": "https://example.invalid/profile.git", "data-repo-branch": "main"}
    ctx = SimpleNamespace(
        get_config=lambda key, default=None: config.get(key, default),
        register_hook=lambda *args, **kwargs: None,
        register_tool=lambda **kwargs: None,
        register_command=lambda name, handler, **kwargs: commands.append(handler),
    )
    register(ctx)
    # Native TUI/Desktop calls command(raw_args), with no identity keywords.
    assert json.loads(commands[0]("status")) == {"status": "idle"}


@pytest.mark.parametrize("kind", ["relative", "leaf-link", "ancestor-link", "parent"])
def test_owning_profile_refuses_unsafe_paths(host, tmp_path, kind):
    if kind == "relative":
        path = Path("profile")
    elif kind == "parent":
        path = host.home / ".." / "profile"
    else:
        link = tmp_path / "link"
        link.symlink_to(
            host.home if kind == "leaf-link" else host.home.parent, target_is_directory=True
        )
        path = link if kind == "leaf-link" else link / "profile"
    host.modules["hermes_constants"].get_hermes_home = lambda: path
    with pytest.raises(api().HostContextError):
        api().owning_home()


def test_profile_directory_replacement_changes_principal(host):
    before = api().current_identity()
    host.home.rename(host.home.with_name("old-profile"))
    host.home.mkdir()
    after = api().current_identity()
    assert before.key != after.key
    assert before.profile_fingerprint != after.profile_fingerprint


def gateway(host):
    host.env.update(
        HERMES_SESSION_PLATFORM="telegram",
        HERMES_SESSION_SOURCE="telegram",
        HERMES_SESSION_KEY="agent:telegram:dm:chat",
        HERMES_SESSION_USER_ID="user",
        HERMES_SESSION_CHAT_ID="chat",
        HERMES_SESSION_CHAT_TYPE="dm",
    )
    return SimpleNamespace(
        platform=SimpleNamespace(value="telegram"),
        user_id="user",
        chat_id="chat",
        chat_type="dm",
        thread_id=None,
        scope_id=None,
        profile=None,
        is_bot=False,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("user_id", ""),
        ("chat_id", ""),
        ("user_id", "intruder"),
        ("chat_id", "other"),
        ("chat_type", "group"),
        ("thread_id", "thread"),
        ("scope_id", "workspace"),
        ("profile", "other-profile"),
        ("is_bot", True),
        ("platform", "discord"),
    ],
)
def test_gateway_source_mismatch_or_ambiguous_route_is_rejected(host, field, value):
    source = gateway(host)
    setattr(source, field, value)
    with pytest.raises(api().HostContextError):
        api().current_identity(source=source)


def test_gateway_raw_only_context_is_explicitly_unsupported(host):
    gateway(host)
    with pytest.raises(
        api().HostContextError, match="Cannot verify attended native calling context"
    ):
        api().current_identity()


def test_local_source_cannot_masquerade_as_messaging(host):
    source = SimpleNamespace(platform="telegram", user_id="user", chat_id="chat", chat_type="dm")
    with pytest.raises(api().HostContextError):
        api().current_identity(source=source)


@pytest.fixture
def memory_host(host, monkeypatch, tmp_path):
    config = {
        "memory": {
            "memory_enabled": True,
            "user_profile_enabled": True,
            "memory_char_limit": 2200,
            "user_char_limit": 1375,
            "write_approval": True,
        },
        "skills": {"write_approval": True},
    }
    modules = {
        "hermes_cli.config": SimpleNamespace(load_config_readonly=lambda: config),
        "tools.memory_tool": SimpleNamespace(
            get_builtin_memory_store_flags=lambda cfg: (
                cfg["memory"]["memory_enabled"],
                cfg["memory"]["user_profile_enabled"],
            )
        ),
        "tools.memory_tool_store": SimpleNamespace(ENTRY_DELIMITER="\n§\n"),
        "tools.threat_patterns": SimpleNamespace(
            scan_for_threats=lambda text, *, scope: [], MAX_SCAN_CHARS=65536
        ),
        "tools.write_approval": SimpleNamespace(
            CONFIG_KEY="write_approval",
            MEMORY="memory",
            SKILLS="skills",
            write_approval_enabled=lambda subsystem: config[subsystem]["write_approval"],
        ),
    }
    for name, module in {**host.modules, **modules}.items():
        file = tmp_path / (name.replace(".", "_") + ".py")
        file.write_text("# Synthetic native capability " + name)
        module.__file__ = str(file)
        monkeypatch.setitem(sys.modules, name, module)
    ctx = SimpleNamespace(get_config=lambda key, default=None: key == "memory-guard-enabled")
    return host, config, modules, ctx


def snapshot(text):
    from hermes_agent_sync.snapshot import FileSnapshot

    return FileSnapshot("memories/USER.md", text.encode(), 0o100644)


def test_memory_guard_validates_change_when_native_approval_is_off(memory_host):
    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    identity = api().current_identity()
    guard = api().memory_guard(
        ctx, host.home, consent="direct-slash-execution-1", principal=identity.principal
    )
    before, after = snapshot("Before"), snapshot("After")
    evidence = guard.bind_approval(
        "memories/USER.md", before, after, attestation="direct-slash-execution-1"
    )
    guard.validate("memories/USER.md", before, after, approval=evidence)
    assert not (host.home / "pending").exists()


def test_memory_manual_without_consent_remains_blocked(memory_host):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    guard = api().memory_guard(
        ctx, host.home, consent=None, principal=api().current_identity().principal
    )
    with pytest.raises((MemoryGuardError, api().HostContextError)):
        guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"))


@pytest.mark.parametrize("mutation", ["identity", "profile", "policy", "target", "plugin"])
def test_guard_rechecks_host_scope_when_native_approval_is_off(memory_host, mutation):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    ident = api().current_identity()
    guard = api().memory_guard(ctx, host.home, consent="execution", principal=ident.principal)
    before, after = snapshot("A"), snapshot("B")
    approval = guard.bind_approval("memories/USER.md", before, after, attestation="execution")
    if mutation == "identity":
        host.env["HERMES_SESSION_ID"] = "someone-else"
    elif mutation == "profile":
        host.home.rename(host.home.with_name("old"))
        host.home.mkdir()
    elif mutation == "policy":
        config["memory"]["user_char_limit"] = 200
    elif mutation == "target":
        config["memory"]["user_profile_enabled"] = False
    else:
        ctx.get_config = lambda key, default=None: False
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        guard.validate("memories/USER.md", before, after, approval=approval)


def test_guard_does_not_mint_approval_for_unrelated_attestation(memory_host):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    guard = api().memory_guard(
        ctx, host.home, consent="execution", principal=api().current_identity().principal
    )
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        approval = guard.bind_approval(
            "memories/USER.md", snapshot("A"), snapshot("B"), attestation="pending-id"
        )
        guard.validate("memories/USER.md", snapshot("A"), snapshot("B"), approval=approval)


def test_unattended_gateway_even_with_source_fails_closed(host):
    source = gateway(host)
    source.platform = "api_server"
    host.env["HERMES_SESSION_PLATFORM"] = host.env["HERMES_SESSION_SOURCE"] = "api_server"
    with pytest.raises(api().HostContextError):
        api().current_identity(source=source)


@pytest.mark.parametrize(
    "policy,consent,allowed",
    [
        (True, None, False),
        (True, "exact-execution", False),
        (False, None, True),
        ("unknown", "exact-execution", False),
        (True, True, False),
    ],
)
def test_skill_policy_requires_native_approval_off(memory_host, policy, consent, allowed):
    host, config, modules, ctx = memory_host
    config["skills"]["write_approval"] = policy
    principal = api().current_identity().principal
    if allowed:
        assert api().validate_skill_policy(host.home, consent=consent, principal=principal) is None
    else:
        with pytest.raises(api().HostContextError):
            api().validate_skill_policy(host.home, consent=consent, principal=principal)


def test_skill_policy_wrong_principal_or_profile_and_unknown_capability_fail_closed(memory_host):
    host, config, modules, ctx = memory_host
    principal = api().current_identity().principal
    for home, caller in ((host.home.parent, principal), (host.home, "intruder")):
        with pytest.raises(api().HostContextError):
            api().validate_skill_policy(home, consent="execution", principal=caller)
    del modules["tools.write_approval"].SKILLS
    with pytest.raises(api().HostContextError):
        api().validate_skill_policy(host.home, consent="execution", principal=principal)


def test_bot_chat_compression_rotation_keeps_scheduled_principal(host, monkeypatch):
    """The scheduler and attended canonical chat share one profile-scoped principal."""
    host.env.update(
        HERMES_SESSION_PLATFORM="",
        HERMES_SESSION_SOURCE="desktop",
        HERMES_SESSION_ID="bot-tip-a",
        HERMES_SESSION_KEY="bot-tip-a",
    )
    ids = {"tip": "bot-tip-a"}
    db_path = host.home / "state.db"
    db_path.write_bytes(b"fixture")

    class DB:
        def __init__(self, *, db_path, read_only):
            assert db_path == host.home / "state.db"
            assert read_only is True

        def get_session_by_title(self, title):
            assert title == "Bot Chat"
            return {"id": "root"}

        def get_compression_tip(self, root):
            assert root == "root"
            return ids["tip"]

        def get_compression_lineage(self, tip):
            assert tip == ids["tip"]
            return ["root", tip]

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "hermes_state", SimpleNamespace(SessionDB=DB))
    resolver = getattr(api(), "scheduled_bot_identity", None)
    assert callable(resolver), "scheduled Bot Chat identity not implemented"
    scheduled = resolver()
    attended = api().current_identity()
    assert scheduled.principal == attended.principal
    ids["tip"] = "bot-tip-b"
    host.env.update(HERMES_SESSION_ID="bot-tip-b", HERMES_SESSION_KEY="bot-tip-b")
    assert api().current_identity().principal == scheduled.principal
    assert api().scheduled_bot_identity().principal == scheduled.principal


def test_scheduled_review_accepts_native_bot_chat_one_shot_without_granting_consent(
    host, monkeypatch
):
    host.env.update(
        HERMES_SESSION_PLATFORM="",
        HERMES_SESSION_SOURCE="oneshot",
        HERMES_SINGLE_QUERY_SESSION="1",
        HERMES_SESSION_ID="bot-tip",
        HERMES_SESSION_KEY="bot-tip",
    )
    (host.home / "state.db").write_bytes(b"fixture")

    class DB:
        def __init__(self, **kwargs):
            pass

        def get_session_by_title(self, title):
            return {"id": "root"}

        def get_compression_tip(self, root):
            return "bot-tip"

        def get_compression_lineage(self, tip):
            return ["root", "bot-tip"]

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "hermes_state", SimpleNamespace(SessionDB=DB))
    resolver = getattr(api(), "current_scheduled_review_identity", None)
    assert callable(resolver), "one-shot Bot Chat review identity not implemented"
    identity = resolver()
    assert identity.principal == api().scheduled_bot_identity().principal
    with pytest.raises(api().HostContextError):
        api().current_identity()
    with pytest.raises(api().HostContextError):
        api()._bound_identity(identity.principal)


def test_scheduled_review_bot_identity_rejects_mismatched_sid_and_key(host, monkeypatch):
    host.env.update(
        HERMES_SESSION_PLATFORM="",
        HERMES_SESSION_SOURCE="oneshot",
        HERMES_SINGLE_QUERY_SESSION="1",
        HERMES_SESSION_ID="another-session",
        HERMES_SESSION_KEY="bot-tip",
    )
    (host.home / "state.db").write_bytes(b"fixture")

    class DB:
        def __init__(self, **kwargs):
            pass

        def get_session_by_title(self, title):
            return {"id": "root"}

        def get_compression_tip(self, root):
            return "bot-tip"

        def get_compression_lineage(self, tip):
            return ["root", "bot-tip"]

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "hermes_state", SimpleNamespace(SessionDB=DB))
    with pytest.raises(api().HostContextError):
        api().current_scheduled_review_identity()


def test_scheduled_memory_guard_allows_native_policy_off(memory_host):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    factory = getattr(api(), "scheduled_memory_guard", None)
    assert callable(factory), "scheduled memory guard is not implemented"
    guard = factory(ctx, host.home)
    before, after = snapshot("Before"), snapshot("After")
    guard.validate("memories/USER.md", before, after)
    config["memory"]["write_approval"] = True
    with pytest.raises((MemoryGuardError, api().HostContextError)):
        guard.validate("memories/USER.md", before, after)


def test_scheduled_memory_changes_are_blocked_when_native_approval_required(memory_host):
    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = True
    with pytest.raises(api().HostContextError):
        api().scheduled_memory_guard(ctx, host.home)


def test_scheduled_skill_policy_denies_approval_required_and_unknown(memory_host):
    host, config, modules, ctx = memory_host
    for value in (True, "on", "unknown", 1):
        config["skills"]["write_approval"] = value
        with pytest.raises(api().HostContextError):
            api().validate_scheduled_skill_policy(host.home)
    config["skills"]["write_approval"] = False
    api().validate_scheduled_skill_policy(host.home)


def test_scheduled_skill_policy_off_allows_string_boolean_like_native(memory_host):
    host, config, modules, ctx = memory_host
    for value in (False, "off", "false", "0"):
        config["skills"]["write_approval"] = value
        modules["tools.write_approval"].write_approval_enabled = lambda subsystem: False
        api().validate_scheduled_skill_policy(host.home)


def test_native_host_rechecks_runtime_policy_before_every_scheduled_apply(memory_host):
    host, config, modules, ctx = memory_host
    config["skills"]["write_approval"] = False
    api().validate_scheduled_skill_policy(host.home)
    config["skills"]["write_approval"] = True
    with pytest.raises(api().HostContextError):
        api().validate_scheduled_skill_policy(host.home)


def test_native_ui_commands_use_operator_trust_and_require_revision(host, monkeypatch):
    """Operator-configured /loop uses this path too; no physical-human attestation."""
    import json

    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.plugin import register

    host.env.update(HERMES_SESSION_SOURCE="desktop", HERMES_SESSION_PLATFORM="")
    calls = []
    commands = []
    context = SimpleNamespace(
        get_config=lambda key, default=None: {
            "data-repo-url": "https://example.invalid/profile.git",
            "data-repo-branch": "master",
        }.get(key, default),
        register_hook=lambda *args, **kwargs: None,
        register_tool=lambda **kwargs: None,
        register_command=lambda name, handler, **kwargs: commands.append(handler),
    )
    transport = SimpleNamespace(current_transport=lambda: None)
    monkeypatch.setitem(sys.modules, "tui_gateway.transport", transport)
    monkeypatch.setattr(
        SyncService, "command", lambda self, *a, **kw: calls.append((a, kw)) or "{}"
    )
    register(context)
    result = json.loads(commands[0]("answer synthetic-id keep"))
    assert result == {}
    assert calls[0][0] == ("answer synthetic-id keep",)
    assert calls[0][1]["require_revision"] is True


def test_classic_cli_commands_use_operator_trust_and_require_revision(classic_cli, monkeypatch):
    """Classic CLI shares native input trust; it does not attest a physical human."""
    from hermes_agent_sync.integration import SyncService

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    calls = []
    monkeypatch.setattr(
        SyncService, "command", lambda self, *a, **kw: calls.append((a, kw)) or "{}"
    )
    result = classic_cli.dispatch("answer synthetic-id keep")
    assert result == {}
    assert calls[0][0] == ("answer synthetic-id keep",)
    assert calls[0][1]["require_revision"] is True
