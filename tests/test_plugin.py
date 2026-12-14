"""Native registration stays inert until a host dispatches a tool or command."""

import importlib
import json
import os
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


class Context:
    """Only the two permitted host registration methods are available."""

    def __init__(self):
        self.tools = []
        self.commands = []

    def register_hook(self, name, handler):
        pass

    def register_middleware(self, name, handler):
        pass

    def register_tool(self, **kwargs):
        self.tools.append(kwargs)

    def register_command(self, name, handler, **kwargs):
        self.commands.append({"name": name, "handler": handler, **kwargs})

    def __getattr__(self, name):
        raise AssertionError(f"Registration must not access ctx.{name}")


def load_plugin():
    assert (ROOT / "src/hermes_agent_sync/plugin.py").is_file(), "Native plugin is missing"
    return importlib.import_module("hermes_agent_sync.plugin")


def test_register_only_declares_tool_and_command(monkeypatch):
    plugin = load_plugin()
    context = Context()

    def forbidden(*args, **kwargs):
        raise AssertionError("Registration must not create state or run external work")

    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setitem(
        importlib.import_module("sys").modules,
        "hermes_agent_sync.integration",
        SimpleNamespace(__getattr__=forbidden),
    )
    plugin.register(context)

    assert len(context.tools) == 1
    tool = context.tools[0]
    assert tool["name"] == "profile_sync"
    assert tool["toolset"] == "profile-sync"
    assert not tool.get("override", False)
    assert not tool.get("is_async", False)
    schema = tool["schema"]
    assert schema["name"] == "profile_sync"
    parameters = schema["parameters"]
    assert parameters["type"] == "object"
    assert parameters["required"] == ["action"]
    assert parameters["additionalProperties"] is False
    assert parameters["properties"] == {
        "action": {
            "type": "string",
            "enum": ["check", "status", "answer", "cancel"],
        },
        "pending_id": {"type": "string"},
    }
    assert "consent" in schema["description"].lower()
    assert [command["name"] for command in context.commands] == ["profile-sync"]
    assert context.commands[0]["args_hint"]


@pytest.mark.parametrize("action", ["check", "status", "answer", "cancel"])
def test_tool_dispatches_unchanged_arguments_without_host_authority(monkeypatch, action):
    plugin = load_plugin()
    context = Context()
    plugin.register(context)
    calls = []
    payload = {"action": action, "pending_id": "pending-17", "answer": "Keep both."}
    response = {"status": "pending", "action": action}

    class Service:
        @classmethod
        def from_context(cls, ctx):
            assert ctx is context
            calls.append("context")
            return cls()

        def tool(self, args):
            assert args is payload
            calls.append("tool")
            return json.dumps(response)

    monkeypatch.setitem(
        importlib.import_module("sys").modules,
        "hermes_agent_sync.integration",
        SimpleNamespace(SyncService=Service),
    )
    result = context.tools[0]["handler"](
        payload, session_id="model-cannot-authorize", source=object(), consent=True
    )
    assert isinstance(result, str)
    assert json.loads(result) == response
    assert calls == ["context", "tool"]


def test_local_command_without_native_ingress_blocks_before_service(monkeypatch):
    context = Context()
    load_plugin().register(context)
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            calls.append(ctx)
            return cls()

        def command(self, *args, **kwargs):
            calls.append(args)
            return json.dumps({"status": "unexpected"})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    result = json.loads(
        context.commands[0]["handler"](
            "answer pending-17 Keep both.",
            session_id="synthetic",
            platform="telegram",
            source=object(),
        )
    )
    assert result["status"] == "error"
    assert calls == []


@pytest.mark.parametrize("raw_args", ["status", "check", "approve pending-17 --writers-paused"])
def test_native_gateway_raw_only_dispatch_reports_unsupported_before_service(monkeypatch, raw_args):
    # gateway.run_inbound calls handler(raw_args), not handler(..., source=source).
    context = Context()
    load_plugin().register(context)
    env = {
        "HERMES_SESSION_PLATFORM": "telegram",
        "HERMES_SESSION_SOURCE": "telegram",
        "HERMES_SESSION_ID": "",
        "HERMES_SESSION_KEY": "agent:telegram:dm:chat",
        "HERMES_SESSION_USER_ID": "user",
        "HERMES_SESSION_CHAT_ID": "chat",
        "HERMES_SESSION_CHAT_TYPE": "dm",
    }
    monkeypatch.setitem(
        sys.modules,
        "gateway.session_context",
        SimpleNamespace(
            get_session_env=lambda key, default="": env.get(key, default),
            session_is_messaging_surface=lambda: True,
        ),
    )
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            calls.append(ctx)
            return cls()

        def command(self, *args, **kwargs):
            return json.dumps({"status": "error", "message": "Command blocked."})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    result = json.loads(__import__("asyncio").run(context.commands[0]["handler"](raw_args)))
    assert result["status"] == "error"
    assert "messaging" in result["message"].lower()
    assert "blocked" in result["message"].lower()
    assert "private DM" in result["message"]
    assert calls == []


def test_native_gateway_tool_reports_unsupported_without_accepting_model_source(monkeypatch):
    context = Context()
    load_plugin().register(context)
    monkeypatch.setitem(
        sys.modules,
        "gateway.session_context",
        SimpleNamespace(session_is_messaging_surface=lambda: True),
    )
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            calls.append(ctx)
            return cls()

        def tool(self, args):
            return json.dumps({"status": "error", "message": "Tool blocked."})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    result = json.loads(
        context.tools[0]["handler"]({"action": "status"}, source=object(), platform="cli")
    )
    assert result["status"] == "error"
    assert "Messaging sync blocked" in result["message"]
    assert calls == []


def test_registered_descriptions_require_private_messaging_and_direct_approval():
    context = Context()
    load_plugin().register(context)
    for description in (
        context.commands[0]["description"],
        context.tools[0]["schema"]["description"],
    ):
        assert "messaging" in description.lower()
        assert "private" in description.lower()
        assert "approval" in description.lower()
        assert "blocked" in description.lower()


@pytest.mark.parametrize("stale_installed", [False, True])
def test_directory_import_is_self_contained_without_sys_path_changes(tmp_path, stale_installed):
    assert (ROOT / "__init__.py").is_file(), "Directory plugin entry point is missing"
    probe = r"""
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
root = Path(sys.argv[1])
assert importlib.util.find_spec("hermes_agent_sync") is None
if sys.argv[2] == "True":
    stale = ModuleType("hermes_agent_sync")
    stale.__path__ = ["/nonexistent/stale-installed-copy"]
    sys.modules["hermes_agent_sync"] = stale
class NoCanonicalPackage(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "hermes_agent_sync" or fullname.startswith("hermes_agent_sync."):
            raise AssertionError("Directory import selected an installed package")
sys.meta_path.insert(0, NoCanonicalPackage())
sys.dont_write_bytecode = True
before = list(sys.path)
spec = importlib.util.spec_from_file_location(
    "hermes_test_directory", root / "__init__.py", submodule_search_locations=[str(root)]
)
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
class Context:
    def register_hook(self, name, handler): pass
    def register_middleware(self, name, handler): pass
    def register_tool(self, **kwargs): self.tool = kwargs
    def register_command(self, name, handler, **kwargs): self.command = handler
    def __getattr__(self, name): raise AssertionError("Unexpected context access: " + name)
context = Context()
plugin.register(context)
handler = context.tool["handler"]
service_name = handler.__module__.rsplit(".", 1)[0] + ".integration"
assert service_name.startswith(spec.name + ".")
assert service_name not in sys.modules
calls = []
class Service:
    @classmethod
    def from_context(cls, ctx):
        assert ctx is context
        return cls()
    def tool(self, args):
        calls.append(args)
        return json.dumps({"status": "pending"})
    def command(self, raw_args, **kwargs):
        calls.append((raw_args, kwargs))
        return "pending"
sys.modules[service_name] = SimpleNamespace(SyncService=Service)
assert json.loads(handler({"action": "check"})) == {"status": "pending"}
source = object()
assert context.command(
    "status", session_id="s", session_key="k", platform="cli", source=source
) == "pending"
assert calls[-1][1]["source"] is source
assert list(sys.path) == before
print("directory import and lazy dispatch verified")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(ROOT), str(stale_installed)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "directory import and lazy dispatch verified"


def test_manifest_declares_native_identity_dependencies_and_only_connection_policy():
    import yaml

    assert (ROOT / "plugin.yaml").is_file(), "Native manifest is missing"
    manifest = yaml.safe_load((ROOT / "plugin.yaml").read_text())
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert manifest["name"] == "profile-sync"
    assert manifest["version"] == project["version"] == "0.1.0.dev0"
    assert manifest["manifest_version"] == 2
    assert manifest["api_version"] == 1
    assert manifest["description"]
    assert manifest["provides_tools"] == ["profile_sync"]
    assert manifest["python_dependencies"] == project["dependencies"] == ["PyYAML>=6,<7"]
    schema = manifest["config_schema"]
    assert set(schema) == {
        "data-repo-url",
        "data-repo-branch",
        "memory-guard-enabled",
        "scheduled-enabled",
    }
    for key in ("data-repo-url", "data-repo-branch"):
        assert schema[key]["type"] == "str"
        assert schema[key]["default"] == ""
        assert schema[key]["required"] is True
        assert schema[key]["description"]
    assert schema["memory-guard-enabled"]["type"] == "bool"
    assert schema["memory-guard-enabled"]["default"] is False
    assert "opt" in schema["memory-guard-enabled"]["description"].lower()
    assert schema["scheduled-enabled"]["type"] == "bool"
    assert schema["scheduled-enabled"]["default"] is False
    assert "opt" in schema["scheduled-enabled"]["description"].lower()
    assert not manifest.get("capabilities")


def test_packaging_advertises_plugin_entrypoint_and_help_only_development_command():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project.get("entry-points", {}).get("hermes_agent.plugins") == {
        "profile-sync": "hermes_agent_sync.plugin:register"
    }
    assert project["scripts"] == {"hermes-agent-sync": "hermes_agent_sync.cli:main"}
    # Version compatibility is checked for build and dev in test_installation_compatibility.
    assert any(value.startswith("setuptools") for value in project["optional-dependencies"]["dev"])


def test_distributions_ship_native_wrapper_manifest_and_loadable_wheel_entrypoint(tmp_path):
    import configparser
    import tarfile
    import zipfile

    result = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(tmp_path / "dist")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    (sdist,) = (tmp_path / "dist").glob("*.tar.gz")
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    with tarfile.open(sdist) as archive:
        names = {name.partition("/")[2] for name in archive.getnames()}
        assert {"__init__.py", "plugin.yaml", "src/hermes_agent_sync/plugin.py"} <= names
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        (manifest,) = [name for name in names if name.endswith("/plugin.yaml")]
        assert archive.read(manifest) == (ROOT / "plugin.yaml").read_bytes()
        assert "hermes_agent_sync/plugin.py" in names
        (metadata,) = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        entries = configparser.ConfigParser()
        entries.read_string(archive.read(metadata).decode())
        assert dict(entries["hermes_agent.plugins"]) == {
            "profile-sync": "hermes_agent_sync.plugin:register"
        }
        assert dict(entries["console_scripts"]) == {
            "hermes-agent-sync": "hermes_agent_sync.cli:main"
        }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--no-compile",
            "--target",
            str(tmp_path / "installed"),
            str(wheel),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = r"""
import importlib.metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
dist = importlib.metadata.distribution("hermes-agent-sync")
entry, = [ep for ep in dist.entry_points if ep.group == "hermes_agent.plugins"]
assert entry.name == "profile-sync"
class Context:
    def register_hook(self, name, handler): pass
    def register_middleware(self, name, handler): pass
    def register_tool(self, **kwargs): self.tool = kwargs
    def register_command(self, name, handler, **kwargs): self.command = handler
context = Context()
entry.load()(context)
assert "hermes_agent_sync.integration" not in sys.modules
class Service:
    @classmethod
    def from_context(cls, ctx):
        assert ctx is context
        return cls()
    def tool(self, args): return json.dumps({"status": args["action"]})
    def command(self, raw_args, **kwargs): return raw_args
sys.modules["hermes_agent_sync.integration"] = SimpleNamespace(SyncService=Service)
assert json.loads(context.tool["handler"]({"action": "status"})) == {"status": "status"}
assert context.command("status") == "status"
print("wheel metadata and dispatch verified")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(tmp_path / "installed")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "wheel metadata and dispatch verified"


def test_native_schema_omits_scheduled_review_and_write_consent():
    context = Context()
    load_plugin().register(context)
    schema = context.tools[0]["schema"]
    actions = schema["parameters"]["properties"]["action"]["enum"]
    assert "scheduled-review" not in actions
    assert "approve" not in actions
    assert "execute" not in actions
    assert "answer" in actions


def test_distributions_ship_profile_local_cron_wrapper(tmp_path):
    import tarfile
    import zipfile

    result = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(tmp_path / "dist")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (sdist,) = (tmp_path / "dist").glob("*.tar.gz")
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    with tarfile.open(sdist) as archive:
        names = {name.partition("/")[2] for name in archive.getnames()}
        assert "scripts/profile-sync-cron.py" in names
    with zipfile.ZipFile(wheel) as archive:
        matches = [name for name in archive.namelist() if name.endswith("/profile-sync-cron.py")]
        assert len(matches) == 1
        assert archive.read(matches[0]) == (ROOT / "scripts/profile-sync-cron.py").read_bytes()


def test_native_schema_marks_scheduled_runner_blocked():
    context = Context()
    load_plugin().register(context)
    description = context.tools[0]["schema"]["description"]
    assert "scheduled" in description.lower()
    assert "disabled" in description.lower()


def test_tool_description_does_not_invite_model_to_invent_human_answer():
    context = Context()
    load_plugin().register(context)
    description = context.tools[0]["schema"]["description"].lower()
    assert "never supply an answer argument" in description
    assert "requesting conversation" in description
    assert "original user turn" in description
    assert "answer" not in context.tools[0]["schema"]["parameters"]["properties"]


def test_native_schema_does_not_invite_bot_chat_scheduled_review():
    context = Context()
    load_plugin().register(context)
    schema = context.tools[0]["schema"]
    actions = schema["parameters"]["properties"]["action"]["enum"]
    description = schema["description"].lower()
    assert "scheduled-review" not in actions
    assert "automatic/scheduled synchronization is disabled" in description


def test_plugin_descriptions_do_not_promise_unverified_dm_human_ingress():
    from hermes_agent_sync.plugin import register

    context = Context()
    register(context)
    for description in (
        context.commands[0]["description"],
        context.tools[0]["schema"]["description"],
    ):
        lowered = description.lower()
        assert "supported authorized private messaging" not in lowered
        assert "direct answer commands work" not in lowered
        assert "private messaging" in lowered
        assert "blocked" in lowered
