"""Offline installed-host wiring probe, not a live provider/transport acceptance test.

Run with the installed Hermes Python: native_scheduled_probe.py CHECKOUT [YAML_DEPS].
Writes only disposable scratch homes. Native discovery, script supervision, LLM
trust gates and Bot Chat receipts are real; model responses, the live chat owner
and the final prompt-submit endpoint are explicit fixtures. No scheduler job is
created. The shipped synchronization worker runs against disposable local Git.
"""

import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_runtime import bootstrap, runtime_stamp


def isolated_environment(home, scratch):
    runtime = bootstrap()
    python = sys.executable
    os.environ.clear()
    os.environ.update(
        HOME=str(home.parent),
        HERMES_HOME=str(home),
        PATH="/usr/bin:/bin",
        TMPDIR=str(scratch),
        HERMES_TEST_RUNTIME=str(runtime),
        HERMES_TEST_PYTHON=python,
        PYTHONDONTWRITEBYTECODE="1",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_ALLOW_PROTOCOL="file",
        GIT_TERMINAL_PROMPT="0",
        XDG_CONFIG_HOME=str(scratch / "xdg"),
    )
    sys.dont_write_bytecode = True

    def deny_network(*args, **kwargs):
        raise AssertionError("Network is blocked in the native scheduled probe")

    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network


def git(cwd, *args):
    return subprocess.run(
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
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout.strip()


def child(home, mode):
    """Executed by the actual native no-agent script subprocess."""
    home = Path(home)
    isolated_environment(home, home.parent)
    from agent.plugin_llm import PluginLlmTrustError
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.registry import registry

    discover_plugins()
    manager = get_plugin_manager()
    loaded = [p for p in manager.list_plugins() if p["key"] == "profile-sync"]
    assert len(loaded) == 1, loaded
    if mode == "disabled":
        assert loaded[0]["enabled"] is False, loaded
        assert registry.get_entry("profile_sync", scope=manager.scope_key) is None
        (home / "disabled-evidence.json").write_text(json.dumps({"native_disabled_gate": True}))
        print(json.dumps({"wakeAgent": False}))
        return

    assert loaded[0]["enabled"] is True and loaded[0]["error"] is None, loaded
    handler = registry.get_entry("profile_sync", scope=manager.scope_key).handler
    registered = importlib.import_module(handler.__module__)
    assert registered.__name__.startswith("hermes_plugins."), registered.__name__
    context = registered.get_scheduled_context(home)
    assert context is inspect.getclosurevars(handler).nonlocals["ctx"]
    assert context._manager is manager
    assert context.current_cron_execution() is None
    assert context._llm is None, "Registration must not initialize the model"
    assert context.get_config("data-repo-branch", "") == "master"
    assert type(context.llm).__name__ == "PluginLlm"

    # A canonical/launcher import must find the native namespaced context, not
    # construct a new facade or register a second copy of the plugin.
    package_dir = home / "plugins/profile-sync/src/hermes_agent_sync"
    spec = importlib.util.spec_from_file_location(
        "probe_canonical_sync",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    canonical = importlib.import_module(spec.name + ".plugin")
    assert canonical.get_scheduled_context(home) is context
    foreign = home.parent / "foreign"
    foreign.mkdir(exist_ok=True)
    try:
        canonical.get_scheduled_context(foreign)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Foreign profile obtained a native context")

    model_calls = []

    def artificial_model(**kwargs):
        model_calls.append(kwargs)
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Keep the remote fixture instructions?")
                )
            ]
        )
        return "fixture", "artificial-model", response

    # Preserve the real host-owned facade and its live trust-policy loader.
    # Only inference is artificial; no credentials or provider client is used.
    context.llm._sync_caller = artificial_model
    try:
        context.llm.complete(messages=[{"role": "user", "content": "fixture"}], model="forbidden")
    except PluginLlmTrustError:
        pass
    else:
        raise AssertionError("Native LLM override trust gate was bypassed")
    assert model_calls == []
    repo = Path(context.get_config("data-repo-url", ""))
    commit = git(repo, "rev-parse", "refs/heads/master")
    text = git(repo, "show", "refs/heads/master:SOUL.md")
    result = context.llm.complete(messages=[{"role": "user", "content": text}])
    assert result.text == "Keep the remote fixture instructions?"
    assert len(model_calls) == 1
    evidence = {
        "native_discovery": True,
        "exact_registered_context": True,
        "cross_namespace_lookup": True,
        "native_host_owned_llm": True,
        "native_llm_trust_gate": True,
        "cron_identity_in_subprocess": None,
        "local_git_commit": commit,
        "artificial_model_calls": len(model_calls),
        "provider_calls": 0,
    }
    # Native unload/disable must revoke lookup even with an old Python module.
    manager.unload()
    try:
        canonical.get_scheduled_context(home)
    except RuntimeError:
        evidence["unload_denied"] = True
    else:
        raise AssertionError("Unloaded plugin retained discoverable authority")
    (home / "enabled-evidence.json").write_text(json.dumps(evidence))
    print(
        "[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nScheduled report only; not approval or an original "
        "user answer.\n" + json.dumps({"status": "pending", "question": result.text})
    )


def worker_launcher(home):
    """Exercise the shipped wrapper/main/run, substituting only model + file Git."""
    import runpy

    home = Path(home)
    isolated_environment(home, home.parent)
    package_dir = home / "plugins/profile-sync/src/hermes_agent_sync"
    spec = importlib.util.spec_from_file_location(
        "_profile_sync_cron",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    worker = importlib.import_module(spec.name + ".scheduled_worker")
    git_store = importlib.import_module(spec.name + ".git_store")
    original = worker.native_service
    calls = []

    def artificial(**kwargs):
        calls.append(kwargs)
        body = json.loads(kwargs["messages"][1]["content"])
        text = json.dumps(
            {
                "request_id": body["request_id"],
                "decisions": [
                    dict(
                        path=path,
                        action="accept",
                        text=None,
                        mode=None,
                        question="",
                        reason="Artificial supervised worker review",
                    )
                    for path in body["changed_paths"]
                ],
            }
        )
        return (
            "fixture",
            "artificial-worker",
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))]),
        )

    def fixture_native_service():
        service, resolve = original()
        assert service.context is importlib.import_module(
            spec.name + ".plugin"
        ).get_scheduled_context(home)
        service.store_factory = lambda path, url, branch: git_store.GitStore(
            path, url, branch, allow_file=True
        )
        service.context.llm._sync_caller = artificial
        return service, resolve

    worker.native_service = fixture_native_service
    script = home / "plugins/profile-sync/scripts/profile-sync-cron.py"
    result = runpy.run_path(str(script))["_main"]()
    assert result == 0, result
    (home.parent / "worker-evidence.json").write_text(
        json.dumps(
            {
                "shipped_wrapper": True,
                "real_native_service_discovery": True,
                "artificial_worker_model_calls": len(calls),
                "provider_calls": 0,
            }
        )
    )


def actual_worker_route(home, paths, probe):
    import cron.scheduler as scheduler
    import yaml
    from hermes_cli.plugins import get_plugin_manager
    from tools.registry import registry

    manager = get_plugin_manager()
    handler = registry.get_entry("profile_sync", scope=manager.scope_key).handler
    package = importlib.import_module(handler.__module__).__package__
    worker = importlib.import_module(package + ".scheduled_worker")
    git_store = importlib.import_module(package + ".git_store")
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["plugins"]["entries"]["profile-sync"]["settings"]["scheduled-enabled"] = True
    (home / "config.yaml").write_text(yaml.safe_dump(config))
    service, resolve = worker.native_service()
    service.store_factory = lambda path, url, branch: git_store.GitStore(
        path, url, branch, allow_file=True
    )
    # Synthetic fixture enrollment after the preceding manual synchronization.
    # This grants no live authority and does not create a native cron job.
    generation = worker.approve(service, resolve=resolve)
    before = git(home.parent / "remote.git", "rev-parse", "refs/heads/master")
    seed = home.parent / "seed"
    changed = "Synthetic remote instructions; reviewed by supervised fixture.\n"
    (seed / "SOUL.md").write_text(changed)
    git(seed, "add", "SOUL.md")
    git(seed, "commit", "-m", "Synthetic scheduled change")
    git(seed, "push", "origin", "master")
    launcher = home / "scripts/actual-worker.py"
    launcher.write_text(
        "import sys,runpy\nsys.path[:0]="
        + repr(paths)
        + "\n"
        + "runpy.run_path("
        + repr(str(probe))
        + ')["worker_launcher"]('
        + repr(str(home))
        + ")\n"
    )
    job = dict(
        id="offline-worker",
        name="Profile Sync worker",
        execution_id="worker",
        no_agent=True,
        deliver="bot-chat",
        script=launcher.name,
        interpreter=sys.executable,
    )
    outcome = scheduler._run_no_agent_job(job, job["id"], job["name"], None)
    assert outcome[0] is True and outcome[3] is None, outcome
    assert outcome[2].startswith(worker.REPORT_PREFIX), outcome
    assert (home / "SOUL.md").read_text() == changed
    assert git(home.parent / "remote.git", "rev-parse", "refs/heads/master") != before
    evidence = json.loads((home.parent / "worker-evidence.json").read_text())
    assert evidence["artificial_worker_model_calls"] == 1, evidence
    assert worker._authority(service).read()["claim"] is None
    outcome2 = scheduler._run_no_agent_job(job, job["id"], job["name"], None)
    assert outcome2[0] is True and outcome2[2] == scheduler.SILENT_MARKER, outcome2
    second = json.loads((home.parent / "worker-evidence.json").read_text())
    assert second["artificial_worker_model_calls"] == 0, second

    # A real scheduled question survives model actions in its native report turn.
    from contextvars import Context, copy_context

    from agent.turn_context import _collect_pre_llm_call_context
    from model_tools import handle_function_call

    calls = []

    def question_model(**kwargs):
        calls.append(kwargs)
        body = json.loads(kwargs["messages"][1]["content"])
        text = json.dumps(
            {
                "request_id": body["request_id"],
                "decisions": [
                    dict(
                        path=path,
                        action="ask",
                        text=None,
                        mode=None,
                        question="Keep the scheduled local edit?",
                        reason="Artificial R1 regression",
                    )
                    for path in body["changed_paths"]
                ],
            }
        )
        return (
            "fixture",
            "question",
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))]),
        )

    service.context.llm._sync_caller = question_model
    (home / "SOUL.md").write_text("Synthetic pending scheduled local edit.\n")
    assert service.state.read()["pending"] is None
    with patch.object(type(service), "from_context", classmethod(lambda cls, ctx: service)):
        _collect_pre_llm_call_context(
            SimpleNamespace(session_id="existing-bot-chat", model="fixture", platform="desktop"),
            effective_task_id="completed-report-task",
            turn_id="completed-report-turn",
            original_user_message=(
                '[Cronjob "Profile Sync" output — scheduled job, not the user.]\n' + outcome[2]
            ),
            messages=[],
            conversation_history=[],
        )
        denied = Context().run(
            handle_function_call,
            "profile_sync",
            {"action": "check"},
            session_id="existing-bot-chat",
            task_id="completed-report-task",
            turn_id="completed-report-turn",
            tool_call_id="report-new-review",
            enabled_tools=["profile_sync"],
        )
        assert json.loads(denied)["status"] == "error", denied
        assert not calls and service.state.read()["pending"] is None
    question_report = worker.run(service, resolve=resolve)
    assert "Keep the scheduled local edit?" in question_report, question_report
    saved = service.state.read()
    pending_id = saved["pending"]["id"]
    model_count = len(calls)
    agent = SimpleNamespace(session_id="existing-bot-chat", model="fixture", platform="desktop")
    with patch.object(type(service), "from_context", classmethod(lambda cls, ctx: service)):
        _collect_pre_llm_call_context(
            agent,
            effective_task_id="scheduled-report-task",
            turn_id="scheduled-report-turn",
            original_user_message=(
                '[Cronjob "Profile Sync" output — scheduled job, not the user.]\n' + question_report
            ),
            messages=[],
            conversation_history=[],
        )
        copied = copy_context()
        for action in ("check", "cancel", "answer"):
            result = Context().run(
                handle_function_call,
                "profile_sync",
                {"action": action, "pending_id": pending_id},
                session_id="existing-bot-chat",
                task_id="scheduled-report-task",
                turn_id="scheduled-report-turn",
                tool_call_id="scheduled-" + action,
                enabled_tools=["profile_sync"],
            )
            assert json.loads(result)["status"] == "error", result
        assert service.state.read() == saved
        assert worker.run(service, resolve=resolve) == ""
        assert service.state.read() == saved and len(calls) == model_count
        _collect_pre_llm_call_context(
            agent,
            effective_task_id="later-operator-task",
            turn_id="later-operator-turn",
            original_user_message="Inspect current sync status.",
            messages=[],
            conversation_history=[],
        )
        for context in (copied, Context()):
            result = context.run(
                handle_function_call,
                "profile_sync",
                {"action": "cancel", "pending_id": pending_id},
                session_id="existing-bot-chat",
                task_id="scheduled-report-task",
                turn_id="scheduled-report-turn",
                tool_call_id="late-report-cancel",
                enabled_tools=["profile_sync"],
            )
            assert json.loads(result)["status"] == "error", result
        assert service.state.read() == saved
    evidence.update(
        native_report_check_cancel_answer_denied=True,
        native_report_cancel_no_repeat=True,
        stale_report_after_operator_denied=True,
        completed=True,
        unchanged_silent=True,
        unchanged_model_calls=0,
        plugin_generation=bool(generation),
        native_no_agent=True,
    )
    return evidence


def bot_chat_route(home, job, report):
    import cron.scheduler_delivery as delivery
    import tools.bot_live_delivery as mailbox
    from tui_gateway.session_notifications import _poll_bot_live_delivery_once

    owner = dict(
        profile_home=str(home),
        session_id="existing-bot-chat",
        lease_id="fixture-lease",
        live_session_id="fixture-ui",
    )
    seen = []
    os.environ.update(
        HERMES_SESSION_ID=owner["session_id"],
        HERMES_SESSION_KEY=owner["session_id"],
        HERMES_SESSION_SOURCE="desktop",
        HERMES_SESSION_PLATFORM="desktop",
    )
    from agent.turn_context import _collect_pre_llm_call_context
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.registry import registry

    discover_plugins()
    manager = get_plugin_manager()
    handler = registry.get_entry("profile_sync", scope=manager.scope_key).handler
    module = importlib.import_module(handler.__module__)
    ctx = module.get_scheduled_context(home)
    package = module.__package__
    integration = importlib.import_module(package + ".integration")
    native_host = importlib.import_module(package + ".native_host")
    git_store = importlib.import_module(package + ".git_store")
    manual_input = importlib.import_module(package + ".manual_input")
    service = integration.SyncService(
        ctx,
        home,
        ctx.get_config("data-repo-url", ""),
        "master",
        identity_provider=native_host.current_identity,
        store_factory=lambda path, url, branch: git_store.GitStore(
            path, url, branch, allow_file=True
        ),
    )
    from hermes_state import SessionDB

    db = SessionDB(db_path=home / "state.db")
    db.create_session(owner["session_id"], "desktop")
    assert db.set_session_title(owner["session_id"], "Bot Chat")
    db.close()
    native_host.current_identity()
    # A real existing Bot Chat already has its runtime infrastructure. Create
    # that fixture before reviewing files, so mailbox initialization is not a
    # new skipped-path change that correctly invalidates the frozen snapshot.
    (home / "runtime").mkdir(exist_ok=True)
    (home / "SOUL.md").unlink(missing_ok=True)
    ask = [True]
    model_calls = []

    def artificial_review(**kwargs):
        model_calls.append(kwargs)
        body = json.loads(kwargs["messages"][1]["content"])
        body = body.get("original_request", body)
        text = json.dumps(
            {
                "request_id": body["request_id"],
                "decisions": [
                    dict(
                        path=path,
                        action="ask" if ask[0] else "accept",
                        text=None,
                        mode=None,
                        question="Keep the remote instructions?" if ask[0] else "",
                        reason="Artificial native report-handoff fixture",
                    )
                    for path in body["changed_paths"]
                ],
            }
        )
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        return "fixture", "artificial-review", response

    ctx.llm._sync_caller = artificial_review
    command = manager._plugin_commands["profile-sync"]["handler"]
    binding = patch.object(
        integration.SyncService, "from_context", classmethod(lambda cls, context: service)
    )
    binding.start()
    initial = json.loads(handler({"action": "check"}))
    if initial["status"] == "error":
        with service.state.locked():
            service._check(service._load(), service._identity(), authority="turn")
    assert initial["status"] == "setup-required", initial
    pid = initial["pending_id"]
    waiting = json.loads(command(f"setup {pid} {initial['revision']}"))
    assert waiting["status"] == "pending", waiting
    before = service.state.read()
    model_count = len(model_calls)

    def submit(*args, **kwargs):
        seen.append(dict(message=args[3], request=args[0], turn_author=kwargs.get("turn_author")))
        agent = SimpleNamespace(session_id=owner["session_id"], model="fixture", platform="desktop")
        _collect_pre_llm_call_context(
            agent,
            effective_task_id="report-task",
            turn_id="report-turn",
            original_user_message=args[3],
            messages=[],
            conversation_history=[{"role": "assistant", "content": "Fixture pending question"}],
        )
        assert service.state.read() == before, "Native delivered report was captured as an answer"
        rejected = manual_input.tool_execution(
            tool_name="profile_sync",
            args={"action": "answer", "pending_id": pid},
            session_id=owner["session_id"],
            task_id="report-task",
            turn_id="report-turn",
            next_call=service.tool,
        )
        assert json.loads(rejected)["status"] == "error", rejected
        from contextvars import Context

        from model_tools import handle_function_call

        for action in ("check", "answer", "cancel"):
            rejected = Context().run(
                handle_function_call,
                "profile_sync",
                {"action": action, "pending_id": pid},
                session_id=owner["session_id"],
                task_id="report-task",
                turn_id="report-turn",
                tool_call_id="report-" + action,
                enabled_tools=["profile_sync"],
            )
            assert json.loads(rejected)["status"] == "error", rejected
        visible = Context().run(
            handle_function_call,
            "profile_sync",
            {"action": "status"},
            session_id=owner["session_id"],
            task_id="report-task",
            turn_id="report-turn",
            tool_call_id="report-status",
            enabled_tools=["profile_sync"],
        )
        assert json.loads(visible)["status"] == "pending", visible
        assert service.state.read() == before
        assert len(model_calls) == model_count
        assert not (home / "SOUL.md").exists()
        kwargs["terminal_callback"]({"status": "settled", "text": "Artificial report summary"})
        return True

    with (
        patch.object(mailbox, "find_canonical_live_owner", return_value=owner),
        patch.object(mailbox, "find_canonical_owner", return_value=owner),
        patch("hermes_cli.config_effective.load_user_config_effective", return_value={}),
    ):
        error = delivery._deliver_to_bot_chat(job, report, "")
        key = job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["delivery_id"]
        queued = mailbox.read_delivery_result(home, key)
        assert queued["status"] == "queued", (error, queued)
        assert queued["owner"] == owner
        assert "scheduled job, not the user" in queued["message"]
        assert queued["message"].endswith(report)
        assert "author" not in queued
        session = {
            "agent": object(),
            "session_key": owner["session_id"],
            "active_session_lease": SimpleNamespace(released=False, lease_id=owner["lease_id"]),
        }
        with patch.dict(
            _poll_bot_live_delivery_once.__globals__,
            {
                "_session_home": lambda session: home,
                "_session_turn_admission": lambda session: contextlib.nullcontext(True),
                "_run_prompt_submit": submit,
            },
        ):
            assert _poll_bot_live_delivery_once(owner["live_session_id"], session)
        settled = mailbox.read_delivery_result(home, key)
        assert settled["status"] == "settled" and settled["reply"] == "Artificial report summary"
        assert len(seen) == 1 and seen[0]["message"] == queued["message"]
        assert seen[0]["request"] == "__bot_dm__" + key
        assert seen[0]["turn_author"] is None
        assert delivery._deliver_to_bot_chat(dict(job), report, "") is None
        assert mailbox.claim_pending_delivery(home, owner) is None
        assert len(seen) == 1
    # A subsequent original operator turn restores ordinary local commands.
    _collect_pre_llm_call_context(
        SimpleNamespace(session_id=owner["session_id"], model="fixture", platform="desktop"),
        effective_task_id="operator-task",
        turn_id="operator-turn",
        original_user_message="Keep the remote instructions exactly.",
        messages=[],
        conversation_history=[],
    )
    ask[0] = False
    saved_pending = service.state.read()["pending"]
    fresh, same = service._fresh(service._store(), saved_pending)
    if not same:
        actual = integration._prepared(fresh)
        raise AssertionError(
            {
                key: [saved_pending["prepared"][key], actual[key]]
                for key in actual
                if actual[key] != saved_pending["prepared"][key]
            }
        )
    stale = json.loads(command(f"answer {pid} stale Keep the remote instructions exactly."))
    assert stale["status"] == "error", stale
    ready = json.loads(
        command(f"answer {pid} {waiting['revision']} Keep the remote instructions exactly.")
    )
    assert ready["status"] == "ready", ready
    assert not (home / "SOUL.md").exists(), "Answer must not apply the reviewed result"
    completed = json.loads(command(f"approve {pid} {ready['revision']} --writers-paused"))
    assert completed["status"] == "completed", completed
    assert (home / "SOUL.md").read_text() == "Synthetic remote instructions; no user data.\n"
    binding.stop()
    return {
        "native_bot_chat_receipt": True,
        "existing_profile_existing_chat": True,
        "native_hook_report_answer_denied": True,
        "model_report_answer_denied": True,
        "revision_bound_slash_answer": True,
        "separate_manual_apply": True,
        "artificial_review_calls": len(model_calls),
        "provider_calls": 0,
        "native_poll_handoff": True,
        "settled": True,
        "duplicate_suppressed": True,
        "receipt_author": None,
        "fixture_limits": "Owner discovery and final prompt-submit endpoint are fixtures",
    }


def main(source, deps=None):
    source = Path(source).resolve(strict=True)
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    host = bootstrap()
    sys.path.insert(0, str(host))
    if deps:
        sys.path.insert(0, str(Path(deps).resolve(strict=True)))
    with tempfile.TemporaryDirectory(prefix="scheduled-native-", dir=scratch) as tmp:
        root = Path(tmp)
        home = root / "profile"
        home.mkdir()
        isolated_environment(home, root)
        destination = home / "plugins/profile-sync"
        destination.mkdir(parents=True)
        copied = ["__init__.py", "plugin.yaml", "scripts/profile-sync-cron.py"]
        copied += [
            str(p.relative_to(source))
            for p in (source / "src/hermes_agent_sync").rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml"}
        ]
        hashes = {}
        for name in sorted(copied):
            content = (source / name).read_bytes()
            hashes[name] = hashlib.sha256(content).hexdigest()
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        remote = root / "remote.git"
        git(root, "init", "--bare", "--initial-branch=master", str(remote))
        left = root / "seed"
        git(root, "clone", str(remote), str(left))
        (left / "SOUL.md").write_text("Synthetic remote instructions; no user data.\n")
        (left / "sync.yaml").write_text("version: 1\nskip-symlinks: true\ninclude: [SOUL.md]\n")
        git(left, "add", "SOUL.md", "sync.yaml")
        git(left, "commit", "-m", "Synthetic fixture")
        git(left, "push", "origin", "master")
        import cron.scheduler as scheduler
        import yaml

        script_dir = home / "scripts"
        script_dir.mkdir()
        this_probe = Path(__file__).resolve()
        paths = [str(host)] + ([str(Path(deps).resolve())] if deps else [])
        results = {}
        for mode in ("disabled", "enabled"):
            config = {
                "plugins": {
                    "enabled": ["profile-sync"] if mode == "enabled" else [],
                    "disabled": [],
                    "entries": {
                        "profile-sync": {
                            "settings": {
                                "data-repo-url": str(remote),
                                "data-repo-branch": "master",
                                "memory-guard-enabled": False,
                            }
                        }
                    },
                }
            }
            (home / "config.yaml").write_text(yaml.safe_dump(config))
            launcher = script_dir / (mode + ".py")
            launcher.write_text(
                "import sys,runpy\nsys.path[:0]="
                + repr(paths)
                + "\n"
                + "runpy.run_path("
                + repr(str(this_probe))
                + ')["child"]('
                + repr(str(home))
                + ","
                + repr(mode)
                + ")\n"
            )
            job = dict(
                id="offline-fixture",
                name="Profile Sync fixture",
                execution_id=mode,
                no_agent=True,
                deliver="bot-chat",
                script=launcher.name,
                interpreter=sys.executable,
            )
            outcome = scheduler._run_no_agent_job(job, job["id"], job["name"], None)
            assert outcome[0] is True and outcome[3] is None, outcome
            evidence = json.loads((home / (mode + "-evidence.json")).read_text())
            results[mode] = evidence
            if mode == "disabled":
                assert outcome[2] == scheduler.SILENT_MARKER, outcome
            else:
                assert outcome[2].startswith("[PROFILE_SYNC_SCHEDULED_REPORT_V1]"), outcome
                results["bot_chat"] = bot_chat_route(home, job, outcome[2])
                results["actual_worker"] = actual_worker_route(home, paths, this_probe)
        results.update(
            status="passed",
            native_no_agent=True,
            credentials_removed=True,
            network_blocked=True,
            source_hashes=hashes,
            probe_sha256=hashlib.sha256(this_probe.read_bytes()).hexdigest(),
            host_stamp=runtime_stamp(host),
        )
        print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
