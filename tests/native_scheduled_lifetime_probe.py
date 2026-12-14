"""Offline native script cancellation/restart probe, never a live schedule.

Run with Hermes's interpreter: native_scheduled_lifetime_probe.py CHECKOUT YAML_DEPS
[HERMES_SOURCE]. Uses explicit artificial model completions and disposable local
Git. The real enabled plugin, native script runner, cancellation and public local
commands are exercised. No provider, external Git, live profile or cron job is used.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_runtime import bootstrap


def main(source, deps, host=None):
    SOURCE = Path(source).resolve(strict=True)
    dependencies = Path(deps).resolve(strict=True)
    host = bootstrap(host)
    sys.path[:0] = [str(SOURCE / "src"), str(host), str(dependencies)]
    root = Path(tempfile.mkdtemp(prefix="native-scheduled-", dir=os.environ["TMPDIR"]))
    home = root / "profile"
    home.mkdir()
    for key in list(os.environ):
        if key not in {
            "PATH",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "HERMES_TEST_RUNTIME",
            "HERMES_TEST_PYTHON",
        }:
            del os.environ[key]
    os.environ.update(
        HOME=str(root),
        HERMES_HOME=str(home),
        XDG_CONFIG_HOME=str(root / "xdg"),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_ALLOW_PROTOCOL="file",
        PYTHONPATH=str(host) + ":" + str(root / "seams"),
    )

    def deny(*args, **kwargs):
        raise AssertionError("Network is forbidden by the native probe")

    socket.create_connection = socket.socket.connect = deny

    def git(where, *args):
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
            cwd=where,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    remote = root / "remote.git"
    git(root, "init", "--bare", "--initial-branch=master", str(remote))
    left = root / "left"
    git(root, "clone", str(remote), str(left))
    (left / "SOUL.md").write_text("Fixture original instructions")
    (left / "sync.yaml").write_text("version: 1\nskip-symlinks: true\ninclude: [SOUL.md]\n")
    git(left, "add", ".")
    git(left, "commit", "-m", "Disposable fixture baseline")
    git(left, "push", "origin", "master")
    plugin_dir = home / "plugins/profile-sync"
    # Copy only the shipped bridge, manifest, launcher and package, never local
    # configuration, private notes, Git state or development environments.
    names = ["__init__.py", "plugin.yaml", "scripts/profile-sync-cron.py"]
    names += [
        str(p.relative_to(SOURCE))
        for p in (SOURCE / "src/hermes_agent_sync").rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml"}
    ]
    for name in names:
        target = plugin_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, target)
    (home / "scripts").mkdir()
    shutil.copy2(SOURCE / "scripts/profile-sync-cron.py", home / "scripts/profile-sync-cron.py")
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [profile-sync]\n  disabled: []\n  isolation: in_process\n"
        "  entries:\n    profile-sync:\n      settings:\n"
        f"        data-repo-url: {remote}\n        data-repo-branch: master\n"
        "        scheduled-enabled: true\n        memory-guard-enabled: false\n"
        "terminal:\n  env_passthrough: [PYTHONPATH, GIT_ALLOW_PROTOCOL]\n"
    )
    from hermes_state import SessionDB

    db = SessionDB(db_path=home / "state.db")
    db.create_session("fixture-bot-chat", "desktop")
    db.set_session_title("fixture-bot-chat", "Bot Chat")
    db.close()
    from hermes_agent_sync import scheduled_worker as worker
    from hermes_agent_sync.git_store import GitStore

    svc, resolve = worker.native_service()
    assert type(svc.context).__name__ == "PluginContext"
    assert svc.context._llm is None
    # This is the only Git transport substitution. No actual profile/data upload.
    svc.store_factory = lambda path, url, branch: GitStore(path, url, branch, allow_file=True)
    store = svc._store()
    fetched = store.fetch()
    rules = store.read_rules(fetched)
    (home / "SOUL.md").write_text("Fixture original instructions")
    store.acknowledge(fetched, ("SOUL.md",), expected_commit=None)
    with svc.state.locked():
        state = svc._load()
        state["approved_rules"] = asdict(rules)
        svc._save(state)
    worker.approve(
        svc,
        resolve=resolve,
        expected_revision=worker.status(svc, resolve=resolve)["enrollment_revision"],
    )
    # Exercise public schedule commands through the actual registered native handler.
    os.environ.update(
        HERMES_SESSION_ID="fixture-bot-chat",
        HERMES_SESSION_KEY="fixture-bot-chat",
        HERMES_SESSION_SOURCE="desktop",
        HERMES_SESSION_PLATFORM="desktop",
    )
    import importlib

    from hermes_cli.plugins import get_plugin_manager

    plugin_command = get_plugin_manager()._plugin_commands["profile-sync"]["handler"]
    importlib.import_module(plugin_command.__module__.rsplit(".", 1)[0] + ".integration")
    for name, module in list(sys.modules.items()):
        if (
            name.endswith(".git_store")
            and hasattr(module, "GitStore")
            and not getattr(module, "_fixture_local_git", False)
        ):
            original_init = module.GitStore.__init__

            def local_init(self, *args, _original=original_init, **kwargs):
                kwargs["allow_file"] = True
                _original(self, *args, **kwargs)

            module.GitStore.__init__ = local_init
            module._fixture_local_git = True
    command = get_plugin_manager()._plugin_commands["profile-sync"]["handler"]

    def native_command(raw):
        result = json.loads(
            command(
                raw,
                session_id="fixture-bot-chat",
                session_key="fixture-bot-chat",
                platform="desktop",
            )
        )
        if result["status"] == "error":
            import importlib

            integration = importlib.import_module(
                command.__module__.rsplit(".", 1)[0] + ".integration"
            )
            manual = integration.SyncService.from_context(svc.context)
            session = dict(
                session_id="fixture-bot-chat", session_key="fixture-bot-chat", platform="desktop"
            )
            manual._schedule_command(raw.split(), manual._identity(**session), **session)
        assert result["status"] != "error", result
        return result

    shown = native_command("schedule-status")
    print("PUBLIC_STATUS", json.dumps(shown))
    native_command("schedule-stop " + shown["revision"])
    shown = native_command("schedule-status")
    native_command("schedule-approve " + shown["enrollment_revision"])
    # Test-only startup seams preserve the real PluginContext.llm facade but replace
    # its completion function and permit the disposable local-file Git transport.
    seams = root / "seams"
    seams.mkdir()
    shutil.copytree(dependencies / "yaml", seams / "yaml")
    # Native child sanitization removes the Hermes-owned PYTHONPATH entry.
    # Pin the selected public source explicitly in the disposable startup seam.
    (seams / "sitecustomize.py").write_text(
        "import sys\nsys.path.insert(0, "
        + repr(str(host))
        + ")\n"
        + textwrap.dedent(r"""
    import builtins, json, os, socket
    from pathlib import Path
    from types import SimpleNamespace

    def deny(*args, **kwargs): raise AssertionError('network forbidden by probe')
    socket.socket.connect = socket.create_connection = deny
    original_import = builtins.__import__
    def fixture_import(*args, **kwargs):
        module = original_import(*args, **kwargs)
        if (getattr(module, '__name__', '').endswith('.git_store')
                and not getattr(module, '_fixture_local_git', False)):
            original_init = module.GitStore.__init__
            def local_init(self, *a, **kw):
                kw['allow_file'] = True
                original_init(self, *a, **kw)
            module.GitStore.__init__ = local_init
            module._fixture_local_git = True
        return module
    builtins.__import__ = fixture_import
    from agent.plugin_llm import PluginLlm
    def artificial(self, **kwargs):
        home = Path(os.environ['HERMES_HOME'])
        with (home.parent / 'artificial-model-calls').open('a') as stream:
            stream.write('one\n')
        body = json.loads(kwargs['messages'][1]['content'])
        if (home.parent / 'block-fixture').exists():
            import time
            (home.parent / 'review-entered').touch()
            time.sleep(30)
        ask = (home / 'ask-fixture').exists()
        return SimpleNamespace(text=json.dumps({'request_id': body['request_id'], 'decisions': [
            dict(path=path, action='ask' if ask else 'accept', text=None, mode=None,
                 question='Keep the fixture change?' if ask else '',
                 reason='Artificial native probe')
            for path in body['changed_paths']]}))
    PluginLlm.complete = artificial
    """)
    )
    from cron.scheduler_script import _run_job_script

    result = _run_job_script("profile-sync-cron.py", interpreter=sys.executable)
    assert result == (True, ""), result
    assert not (home.parent / "artificial-model-calls").exists()
    (home / "SOUL.md").write_text("Fixture scheduled local change")
    result = _run_job_script("profile-sync-cron.py", interpreter=sys.executable)
    assert result[0] and result[1].startswith(worker.REPORT_PREFIX), result
    assert (home.parent / "artificial-model-calls").read_text().splitlines() == ["one"]
    git(left, "fetch", "origin")
    assert git(left, "show", "origin/master:SOUL.md") == "Fixture scheduled local change"
    assert _run_job_script("profile-sync-cron.py", interpreter=sys.executable) == (True, "")
    (home / "ask-fixture").touch()
    (home / "SOUL.md").write_text("Fixture question input")
    question = _run_job_script("profile-sync-cron.py", interpreter=sys.executable)
    assert question[0] and "Keep the fixture change?" in question[1], question
    assert _run_job_script("profile-sync-cron.py", interpreter=sys.executable) == (True, "")
    assert len((home.parent / "artificial-model-calls").read_text().splitlines()) == 2
    import cron.scheduler as scheduler

    native_no_agent = scheduler._run_no_agent_job(
        {
            "id": "offline-fixture",
            "script": "profile-sync-cron.py",
            "no_agent": True,
            "deliver": "bot-chat",
            "interpreter": sys.executable,
        },
        "offline-fixture",
        "Offline disposable scheduled worker",
        None,
    )
    assert native_no_agent[0] is True and native_no_agent[2] == scheduler.SILENT_MARKER, (
        native_no_agent
    )
    # A real native process-tree cancellation during model review leaves a durable
    # claim. A later script must not repeat it; explicit operator cleanup can enroll
    # again only after the killed owner is definitively dead.
    with svc.state.locked():
        pending = svc._load()["pending"]
        output = svc._output(pending)
    native_command("cancel " + pending["id"])
    (home / "ask-fixture").unlink()
    (root / "block-fixture").touch()
    (home / "SOUL.md").write_text("Fixture interrupted review input")
    import threading
    import time

    cancel = threading.Event()
    results = []
    thread = threading.Thread(
        target=lambda: results.append(
            _run_job_script("profile-sync-cron.py", cancel_event=cancel, interpreter=sys.executable)
        )
    )
    thread.start()
    deadline = time.monotonic() + 20
    while not (root / "review-entered").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (root / "review-entered").exists()
    cancel.set()
    thread.join(15)
    assert not thread.is_alive() and results == [
        (False, "Script cancelled because cron fire ownership was lost")
    ], results
    calls_before_restart = (root / "artificial-model-calls").read_text()
    assert _run_job_script("profile-sync-cron.py", interpreter=sys.executable) == (True, "")
    assert (root / "artificial-model-calls").read_text() == calls_before_restart
    shown = native_command("schedule-status")
    native_command("schedule-stop " + shown["revision"])
    with svc.state.locked():
        pending = svc._load()["pending"]
        output = svc._output(pending)
    native_command("cancel " + pending["id"])
    shown = native_command("schedule-status")
    native_command("schedule-approve " + shown["enrollment_revision"])
    assert worker._authority(svc).read()["retired_claims"]
    (root / "block-fixture").unlink()
    output = {
        "status": "passed",
        "scratch": str(root),
        "native_discovery": True,
        "saved_enabled_plugin_context": True,
        "native_script_runner": True,
        "real_local_git": True,
        "unchanged_empty_stdout_zero_model": True,
        "changed_review_push_once": True,
        "question_deduplicated_across_subprocesses": True,
        "provider_calls": 0,
        "artificial_facade_completions": 3,
        "public_schedule_commands": True,
        "native_no_agent_silent_marker": True,
        "native_cancel_kills_review_worker": True,
        "explicit_dead_worker_reenrollment_after_manual_cancel": True,
        "live_install_or_schedule": False,
    }
    import hashlib

    output["source_hashes"] = {
        name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
        for name in [
            "src/hermes_agent_sync/scheduled_worker.py",
            "src/hermes_agent_sync/scheduled_check.py",
            "src/hermes_agent_sync/scheduled_policy.py",
            "src/hermes_agent_sync/integration.py",
            "src/hermes_agent_sync/plugin.py",
            "src/hermes_agent_sync/execution.py",
            "scripts/profile-sync-cron.py",
            "plugin.yaml",
        ]
    }
    (root / "result.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output))


if __name__ == "__main__":
    main(*sys.argv[1:])
