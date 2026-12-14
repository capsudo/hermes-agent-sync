"""Installed-host manual sync probe; disposable profiles and artificial LLM only."""

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from native_runtime import bootstrap

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source / "src"))

bootstrap()


def deny_network(*args, **kwargs):
    raise AssertionError("Native manual probe must not use the network")


socket.create_connection = deny_network
socket.socket.connect = deny_network
with tempfile.TemporaryDirectory(prefix="manual-native-", dir=os.environ["TMPDIR"]) as tmp:
    root = Path(tmp)
    home = root / "profile"
    home.mkdir()
    os.environ.update(
        {
            "HOME": str(root),
            "HERMES_HOME": str(home),
            "XDG_CONFIG_HOME": str(root / "xdg"),
            "HERMES_SESSION_ID": "native-session",
            "HERMES_SESSION_KEY": "native-session",
            "HERMES_SESSION_SOURCE": "desktop",
            "HERMES_SESSION_PLATFORM": "desktop",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(root / ".gitconfig"),
            "GIT_ALLOW_PROTOCOL": "file",
        }
    )

    def git(cwd, *args):
        result = subprocess.run(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        return result.stdout.strip()

    remote = root / "remote.git"
    git(root, "init", "--bare", "--initial-branch=master", str(remote))
    left = root / "left"
    git(root, "clone", str(remote), str(left))
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, memories/USER.md, skills/**]\n"
    )
    (left / "SOUL.md").write_text("Synthetic remote instructions")
    (left / "memories").mkdir()
    (left / "memories/USER.md").write_text("Synthetic user preference")
    (left / "skills/fixture").mkdir(parents=True)
    (left / "skills/fixture/SKILL.md").write_text("Synthetic skill instructions")
    git(left, "add", ".")
    git(left, "commit", "-m", "Fixture")
    git(left, "push", "origin", "master")
    (home / "config.yaml").write_text(
        "plugins:\n  entries:\n    profile-sync:\n      enabled: true\n      settings:\n"
        f"        data-repo-url: '{remote}'\n        data-repo-branch: master\n"
        "        memory-guard-enabled: true\n"
    )

    import hermes_cli.plugins as native
    from agent.turn_context import _collect_pre_llm_call_context
    from hermes_cli.plugins_manifest import PluginManifest
    from model_tools import handle_function_call

    from hermes_agent_sync import plugin
    from hermes_agent_sync.git_store import GitStore
    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.native_host import current_identity

    manager = native.PluginManager(scope_key=str(home))
    manager._discovered = True
    native._delivery_manager = lambda: manager
    native.get_plugin_manager = lambda: manager
    manifest = PluginManifest(
        name="profile-sync",
        version="0.1.0.dev0",
        description="Fixture plugin",
        source="user",
        path=str(source),
        provides_hooks=["pre_gateway_dispatch", "on_session_end", "pre_llm_call"],
        provides_tools=["profile_sync"],
    )
    ctx = native.PluginContext(manifest, manager)

    class ArtificialLLM:
        def __init__(self):
            self.ask = True
            self.calls = []

        def complete(self, **kwargs):
            self.calls.append(kwargs)
            body = json.loads(kwargs["messages"][1]["content"])
            body = body.get("original_request", body)
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "request_id": body["request_id"],
                        "decisions": [
                            dict(
                                path=path,
                                action="ask" if self.ask else "accept",
                                text=None,
                                mode=None,
                                question="Keep the remote instructions?" if self.ask else "",
                                reason="Artificial native probe",
                            )
                            for path in body["changed_paths"]
                        ],
                    }
                )
            )

    llm = ArtificialLLM()
    ctx._llm = llm
    service = SyncService(
        ctx,
        home,
        str(remote),
        "master",
        identity_provider=current_identity,
        store_factory=lambda path, url, branch: GitStore(path, url, branch, allow_file=True),
    )
    # Only the local-file Git seam is substituted; host identity and registration are real.
    SyncService.from_context = classmethod(lambda cls, context: service)
    plugin.register(ctx)
    # Native first-use initialization may seed SOUL.md in this disposable home.
    # Complete it before arranging the intended remote-only fixture.
    current_identity()
    ctx.get_config("data-repo-url", "")
    (home / "SOUL.md").unlink(missing_ok=True)
    from tools.registry import registry

    handler = registry.get_entry("profile_sync", scope=manager.scope_key).handler
    command = manager._plugin_commands["profile-sync"]["handler"]

    pending = json.loads(handler({"action": "check"}))
    if pending.get("status") == "error":
        identity = service._identity()
        with service.state.locked():
            service._check(service._load(), identity, authority="turn")
        raise AssertionError(pending)
    pid, revision = pending["pending_id"], pending["revision"]
    assert pending["status"] == "setup-required", pending
    waiting = json.loads(command(f"setup {pid} {revision}"))
    assert waiting["status"] == "pending", waiting
    assert not (home / "SOUL.md").exists()

    agent = SimpleNamespace(session_id="native-session", model="fixture", platform="desktop")
    _collect_pre_llm_call_context(
        agent,
        effective_task_id="task-2",
        turn_id="turn-2",
        original_user_message="Keep the remote instructions exactly.",
        messages=[],
        conversation_history=[{"role": "assistant", "content": "Fixture question"}],
    )
    saved = service.state.read()["pending"]
    assert saved.get("original_reply", {}).get("text") == "Keep the remote instructions exactly.", (
        saved
    )
    llm.ask = False

    def answer(args, turn="turn-2"):
        return json.loads(
            handle_function_call(
                "profile_sync",
                args,
                session_id="native-session",
                task_id="task-2",
                turn_id=turn,
                tool_call_id="call-" + turn,
                enabled_tools=["profile_sync"],
            )
        )

    calls = len(llm.calls)
    assert (
        answer({"action": "answer", "pending_id": pid, "answer": "fabricated"})["status"] == "error"
    )
    assert answer({"action": "answer", "pending_id": pid}, turn="another-turn")["status"] == "error"
    assert len(llm.calls) == calls
    ready = answer({"action": "answer", "pending_id": pid})
    assert ready["status"] == "ready", ready
    sent = json.loads(llm.calls[-1]["messages"][1]["content"])
    assert sent["user_clarifications"] == ["Keep the remote instructions exactly."]
    assert answer({"action": "answer", "pending_id": pid})["status"] == "error"
    assert not (home / "SOUL.md").exists()
    assert json.loads(command(f"approve {pid} stale --writers-paused"))["status"] == "error"
    completed = json.loads(command(f"approve {pid} {ready['revision']} --writers-paused"))
    assert completed["status"] == "completed", completed
    assert (home / "SOUL.md").read_text() == "Synthetic remote instructions"
    assert (home / "memories/USER.md").read_text() == "Synthetic user preference"
    assert (home / "memories/USER.md").stat().st_mode & 0o777 == 0o600
    assert (home / "skills/fixture/SKILL.md").read_text() == "Synthetic skill instructions"
    assert service.journal.read() is None
    assert json.loads(handler({"action": "check"}))["status"] == "no-op"
    print(
        json.dumps(
            {
                "status": "passed",
                "native_hooks": True,
                "native_tool_dispatch": True,
                "native_middleware": True,
                "native_registration": True,
                "native_identity": True,
                "original_reply": True,
                "fabricated_and_stale_reply_denied": True,
                "single_use": True,
                "explicit_revision_approval": True,
                "real_local_git_and_files": True,
                "native_memory_and_skill_policy_off": True,
                "provider_calls": 0,
                "source_hashes": {
                    name: hashlib.sha256(
                        (source / "src/hermes_agent_sync" / name).read_bytes()
                    ).hexdigest()
                    for name in ["plugin.py", "integration.py", "manual_input.py"]
                },
            }
        )
    )
