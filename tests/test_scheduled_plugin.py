"""Thin supervised-worker context wiring does not confer manual authority."""

import importlib.util
import sys
from pathlib import Path

import pytest
from test_plugin import Context

ROOT = Path(__file__).resolve().parents[1]


def isolated_plugin(monkeypatch):
    name = "hermes_agent_sync._scheduled_wiring_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "src/hermes_agent_sync/plugin.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_worker_can_get_exact_context_only_after_successful_registration(monkeypatch, tmp_path):
    plugin = isolated_plugin(monkeypatch)
    getter = getattr(plugin, "get_scheduled_context", None)
    assert callable(getter), "Worker needs the exact normally registered context"
    with pytest.raises(RuntimeError, match="registered"):
        getter(tmp_path)
    context = registered_host(monkeypatch, plugin, tmp_path)
    assert getter(tmp_path) is context


def test_failed_registration_does_not_publish_context(monkeypatch, tmp_path):
    plugin = isolated_plugin(monkeypatch)

    class RejectCommand(Context):
        def register_command(self, *args, **kwargs):
            raise RuntimeError("native registration rejected")

    with pytest.raises(RuntimeError, match="registration rejected"):
        plugin.register(RejectCommand())
    with pytest.raises(RuntimeError, match="registered"):
        plugin.get_scheduled_context(tmp_path)


def test_schedule_commands_remain_native_revision_bound_service_dispatch(monkeypatch):
    from types import SimpleNamespace

    plugin = isolated_plugin(monkeypatch)
    context = Context()
    plugin.register(context)
    command = context.commands[0]
    assert "schedule-status" in command["args_hint"]
    assert "schedule-approve" in command["args_hint"]
    assert "schedule-stop" in command["args_hint"]
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            assert ctx is context
            return cls()

        def command(self, raw_args, **session):
            calls.append((raw_args, session))
            return "recorded"

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    monkeypatch.setitem(
        sys.modules,
        "gateway.session_context",
        SimpleNamespace(session_is_messaging_surface=lambda: False),
    )
    identities = []
    monkeypatch.setitem(
        sys.modules,
        "hermes_agent_sync.native_host",
        SimpleNamespace(current_identity=lambda **kw: identities.append(kw)),
    )
    source = object()
    for raw in (
        "schedule-status",
        "schedule-approve exact-enrollment-revision",
        "schedule-stop exact-generation-revision",
    ):
        assert command["handler"](raw, session_id="owning-session", source=source) == "recorded"
        assert calls[-1] == (
            raw,
            dict(
                session_id="owning-session",
                session_key="",
                platform="",
                source=source,
                require_revision=True,
            ),
        )
    assert len(identities) == 3


def test_description_separates_supervised_worker_from_model_tool(monkeypatch):
    plugin = isolated_plugin(monkeypatch)
    context = Context()
    plugin.register(context)
    schema = context.tools[0]["schema"]
    description = schema["description"].lower()
    assert "supervised" in description
    assert "in this model tool" in description
    assert "scheduled reports cannot approve" in description
    assert schema["parameters"]["properties"]["action"]["enum"] == [
        "check",
        "status",
        "answer",
        "cancel",
    ]
    assert set(schema["parameters"]["properties"]) == {"action", "pending_id"}


def registered_host(monkeypatch, plugin, home):
    """Unit seam only; native_scheduled_probe exercises real host discovery."""
    from types import SimpleNamespace

    config = {"plugins": {"enabled": ["profile-sync"], "disabled": []}}
    manager = SimpleNamespace(home_path=home)
    context = Context()
    context._manager = manager
    plugin.register(context)
    entry = SimpleNamespace(handler=context.tools[0]["handler"])
    manager.list_plugins = lambda: [dict(key="profile-sync", enabled=True, error=None)]
    monkeypatch.setitem(
        sys.modules, "hermes_cli.plugins", SimpleNamespace(get_plugin_manager=lambda: manager)
    )
    monkeypatch.setitem(
        sys.modules, "hermes_cli.config", SimpleNamespace(load_config_readonly=lambda: config)
    )
    monkeypatch.setitem(
        sys.modules, "hermes_constants", SimpleNamespace(get_hermes_home=lambda: home)
    )
    monkeypatch.setitem(
        sys.modules,
        "tools.registry",
        SimpleNamespace(registry=SimpleNamespace(get_entry=lambda *a, **kw: entry)),
    )
    manager.scope_key = str(home)
    return context


def test_context_lookup_uses_loaded_namespace_not_importing_package(monkeypatch, tmp_path):
    plugin = isolated_plugin(monkeypatch)
    context = registered_host(monkeypatch, plugin, tmp_path)
    spec = importlib.util.spec_from_file_location(
        "hermes_agent_sync._canonical_wiring_test", ROOT / "src/hermes_agent_sync/plugin.py"
    )
    canonical = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, canonical)
    spec.loader.exec_module(canonical)
    assert canonical.get_scheduled_context(tmp_path) is context


def test_context_lookup_rejects_wrong_home_and_home_replacement(monkeypatch, tmp_path):
    plugin = isolated_plugin(monkeypatch)
    registered_host(monkeypatch, plugin, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(RuntimeError):
        plugin.get_scheduled_context(other)
    assert plugin.get_scheduled_context(tmp_path)
    moved = tmp_path.with_name(tmp_path.name + "-old")
    tmp_path.rename(moved)
    tmp_path.mkdir()
    with pytest.raises(RuntimeError):
        plugin.get_scheduled_context(tmp_path)


@pytest.mark.parametrize(
    "policy",
    [
        {"enabled": []},
        {"enabled": ["profile-sync"], "disabled": ["profile-sync"]},
        {"enabled": "profile-sync"},
        {"enabled": ["profile-sync"], "isolation": "host"},
    ],
)
def test_context_lookup_rechecks_native_enablement_and_isolation(monkeypatch, tmp_path, policy):
    plugin = isolated_plugin(monkeypatch)
    registered_host(monkeypatch, plugin, tmp_path)
    assert plugin.get_scheduled_context(tmp_path)
    monkeypatch.setattr(
        sys.modules["hermes_cli.config"], "load_config_readonly", lambda: {"plugins": policy}
    )
    with pytest.raises(RuntimeError):
        plugin.get_scheduled_context(tmp_path)


@pytest.mark.parametrize("raw", ["schedule-status", "schedule-stop revision"])
def test_schedule_command_without_native_identity_never_reaches_service(monkeypatch, raw):
    from types import SimpleNamespace

    plugin = isolated_plugin(monkeypatch)
    context = Context()
    plugin.register(context)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "gateway.session_context",
        SimpleNamespace(session_is_messaging_surface=lambda: False),
    )

    def rejected(**kwargs):
        raise ValueError("not native original command")

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.native_host", SimpleNamespace(current_identity=rejected)
    )
    monkeypatch.setitem(
        sys.modules,
        "hermes_agent_sync.integration",
        SimpleNamespace(SyncService=lambda: calls.append("service")),
    )
    import json

    assert json.loads(context.commands[0]["handler"](raw))["status"] == "error"
    assert calls == []


def test_context_lookup_rejects_unloaded_or_unavailable_native_host(monkeypatch, tmp_path):
    plugin = isolated_plugin(monkeypatch)
    context = registered_host(monkeypatch, plugin, tmp_path)
    assert plugin.get_scheduled_context(tmp_path) is context
    monkeypatch.setattr(context._manager, "list_plugins", lambda: [])
    with pytest.raises(RuntimeError):
        plugin.get_scheduled_context(tmp_path)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", None)
    with pytest.raises(RuntimeError):
        plugin.get_scheduled_context(tmp_path)


def test_entrypoint_registrations_keep_each_profiles_exact_context(monkeypatch, tmp_path):
    from types import SimpleNamespace

    plugin = isolated_plugin(monkeypatch)
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    first = registered_host(monkeypatch, plugin, left)
    assert plugin.get_scheduled_context(left) is first
    second = registered_host(monkeypatch, plugin, right)
    assert plugin.get_scheduled_context(right) is second
    monkeypatch.setattr(
        sys.modules["hermes_cli.plugins"], "get_plugin_manager", lambda: first._manager
    )
    monkeypatch.setattr(sys.modules["hermes_constants"], "get_hermes_home", lambda: left)
    monkeypatch.setattr(
        sys.modules["tools.registry"].registry,
        "get_entry",
        lambda *a, **kw: SimpleNamespace(handler=first.tools[0]["handler"]),
    )
    assert plugin.get_scheduled_context(left) is first
