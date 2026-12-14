"""Offline installed-Hermes two-profile registration/routing acceptance probe.

Run with Hermes's interpreter: native_installation_probe.py CHECKOUT YAML_DEPS
[WHEEL_SITE]. Directory copies are explicit source-install fixtures, not evidence
that `hermes plugins install /path` works. Optional WHEEL_SITE must be a fresh,
noneditable installation. Models and local-file Git are the only workflow seams.
Native Bot Chat owner discovery and prompt submission use the shipped probe's
explicit fixtures. This does not certify Desktop transport or a provider.
"""

import contextlib
import hashlib
import importlib
import inspect
import json
import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_runtime import bootstrap, runtime_stamp


def main(source, deps, wheel_site=None):
    source = Path(source).resolve(strict=True)
    deps = Path(deps).resolve(strict=True)
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    host = bootstrap()
    sys.path.insert(0, str(deps))
    if wheel_site:
        sys.path.insert(0, str(Path(wheel_site).resolve(strict=True)))
    helpers = runpy.run_path(str(source / "tests/native_scheduled_probe.py"))
    root = Path(tempfile.mkdtemp(prefix="installation-native-", dir=scratch))
    homes = [root / "default", root / "default/profiles/work"]
    for home in homes:
        home.mkdir(parents=True, exist_ok=True)
    helpers["isolated_environment"](homes[0], root)
    import yaml
    from agent.turn_context import _collect_pre_llm_call_context
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from model_tools import handle_function_call
    from tools.registry import registry

    @contextlib.contextmanager
    def routed(home):
        os.environ.update(
            HERMES_HOME=str(home),
            HERMES_SESSION_ID="same-conversation-id",
            HERMES_SESSION_KEY="same-conversation-id",
            HERMES_SESSION_SOURCE="desktop",
            HERMES_SESSION_PLATFORM="desktop",
        )
        token = set_hermes_home_override(home)
        try:
            yield
        finally:
            reset_hermes_home_override(token)

    profiles = []
    for index, home in enumerate(homes):
        remote = root / f"remote-{index}.git"
        seed = root / f"seed-{index}"
        git = helpers["git"]
        git(root, "init", "--bare", "--initial-branch=master", str(remote))
        git(root, "clone", str(remote), str(seed))
        (seed / "sync.yaml").write_text("version: 1\nskip-symlinks: true\ninclude: [SOUL.md]\n")
        (seed / "SOUL.md").write_text(f"Profile {index} fixture instructions.\n")
        git(seed, "add", ".")
        git(seed, "commit", "-m", "Disposable routing fixture")
        git(seed, "push", "origin", "master")
        if not wheel_site:
            destination = home / "plugins/profile-sync"
            destination.mkdir(parents=True)
            for name in ["__init__.py", "plugin.yaml", "scripts", "src"]:
                src, dst = source / name, destination / name
                if src.is_dir():
                    shutil.copytree(
                        src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
                    )
                else:
                    shutil.copy2(src, dst)
        config = {
            "plugins": {
                "enabled": ["profile-sync"],
                "disabled": [],
                "isolation": "in_process",
                "entries": {
                    "profile-sync": {
                        "settings": {
                            "data-repo-url": str(remote),
                            "data-repo-branch": "master",
                            "memory-guard-enabled": False,
                            "scheduled-enabled": False,
                        }
                    }
                },
            }
        }
        (home / "config.yaml").write_text(yaml.safe_dump(config))
        with routed(home):
            discover_plugins(force=True)
            manager = get_plugin_manager()
            loaded = [p for p in manager.list_plugins() if p["key"] == "profile-sync"]
            assert len(loaded) == 1 and loaded[0]["enabled"] and not loaded[0]["error"], loaded
            entry = registry.get_entry("profile_sync", scope=manager.scope_key)
            module = importlib.import_module(entry.handler.__module__)
            if wheel_site:
                assert Path(module.__file__).resolve().is_relative_to(Path(wheel_site).resolve())
            ctx = module.get_scheduled_context(home)
            assert ctx is inspect.getclosurevars(entry.handler).nonlocals["ctx"]
            assert ctx._manager is manager and ctx._llm is None
            package = module.__package__
            integration = importlib.import_module(package + ".integration")
            git_store = importlib.import_module(package + ".git_store")
            if not getattr(git_store, "_installation_fixture", False):
                original = git_store.GitStore.__init__

                def local_git(self, *args, _original=original, **kwargs):
                    kwargs["allow_file"] = True
                    _original(self, *args, **kwargs)

                git_store.GitStore.__init__ = local_git
                git_store._installation_fixture = True
            native_host = importlib.import_module(package + ".native_host")
            native_host.current_identity()
            (home / "SOUL.md").unlink(missing_ok=True)
            calls, ask = [], [True]

            def artificial(*, _calls=calls, _ask=ask, **kwargs):
                _calls.append(kwargs)
                body = json.loads(kwargs["messages"][1]["content"])
                body = body.get("original_request", body)
                decisions = [
                    dict(
                        path=p,
                        action="ask" if _ask[0] else "accept",
                        text=None,
                        mode=None,
                        question="Keep these fixture instructions?" if _ask[0] else "",
                        reason="Artificial two-profile native acceptance",
                    )
                    for p in body["changed_paths"]
                ]
                response = json.dumps({"request_id": body["request_id"], "decisions": decisions})
                return (
                    "fixture",
                    "artificial",
                    SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=response))]
                    ),
                )

            ctx.llm._sync_caller = artificial
            service = integration.SyncService.from_context(ctx)
            command = manager._plugin_commands["profile-sync"]["handler"]
            initial = json.loads(command("check"))
            assert initial["status"] == "setup-required", initial
            waiting = json.loads(command(f"setup {initial['pending_id']} {initial['revision']}"))
            assert waiting["status"] == "pending", waiting
            profiles.append(
                dict(
                    home=home,
                    manager=manager,
                    module=module,
                    context=ctx,
                    service=service,
                    command=command,
                    waiting=waiting,
                    calls=calls,
                    ask=ask,
                    content=(seed / "SOUL.md").read_bytes(),
                )
            )

    assert profiles[0]["manager"] is not profiles[1]["manager"]
    assert profiles[0]["context"] is not profiles[1]["context"]
    assert profiles[0]["context"].llm is not profiles[1]["context"].llm
    assert (profiles[0]["module"] is profiles[1]["module"]) is bool(wheel_site)
    for index, profile in enumerate(profiles):
        other = profiles[1 - index]
        with routed(profile["home"]):
            assert get_plugin_manager() is profile["manager"]
            assert profile["module"].get_scheduled_context(profile["home"]) is profile["context"]
            try:
                profile["module"].get_scheduled_context(other["home"])
            except RuntimeError:
                pass
            else:
                raise AssertionError("A foreign profile obtained a scheduled context")
            _collect_pre_llm_call_context(
                SimpleNamespace(
                    session_id="same-conversation-id", platform="desktop", model="fixture"
                ),
                effective_task_id="same-task-id",
                turn_id="same-turn-id",
                original_user_message=f"Keep profile {index} exactly.",
                messages=[],
                conversation_history=[{"role": "assistant", "content": "Fixture question"}],
            )
            saved = profile["service"].state.read()["pending"]
            assert saved["original_reply"]["text"] == f"Keep profile {index} exactly.", saved

    for index, profile in reversed(list(enumerate(profiles))):
        other = profiles[1 - index]
        untouched = other["service"].state.read()
        with routed(profile["home"]):
            pid = profile["waiting"]["pending_id"]
            before = len(profile["calls"])
            foreign = json.loads(
                handle_function_call(
                    "profile_sync",
                    {"action": "answer", "pending_id": other["waiting"]["pending_id"]},
                    session_id="same-conversation-id",
                    task_id="same-task-id",
                    turn_id="same-turn-id",
                    tool_call_id="foreign-answer",
                    enabled_tools=["profile_sync"],
                )
            )
            assert foreign["status"] == "error" and len(profile["calls"]) == before, foreign
            profile["ask"][0] = False
            ready = json.loads(
                handle_function_call(
                    "profile_sync",
                    {"action": "answer", "pending_id": pid},
                    session_id="same-conversation-id",
                    task_id="same-task-id",
                    turn_id="same-turn-id",
                    tool_call_id="own-answer",
                    enabled_tools=["profile_sync"],
                )
            )
            assert ready["status"] == "ready", ready
            sent = json.loads(profile["calls"][-1]["messages"][1]["content"])
            assert sent["user_clarifications"] == [f"Keep profile {index} exactly."]
            assert not (profile["home"] / "SOUL.md").exists()
            completed = json.loads(
                profile["command"](f"approve {pid} {ready['revision']} --writers-paused")
            )
            assert completed["status"] == "completed", completed
            assert (profile["home"] / "SOUL.md").read_bytes() == profile["content"]
        assert other["service"].state.read() == untouched

    from unittest.mock import patch

    import cron.scheduler_delivery as delivery
    import tools.bot_live_delivery as mailbox
    from hermes_state import SessionDB
    from tui_gateway.session_notifications import _poll_bot_live_delivery_once

    reports = []
    for index, profile in enumerate(profiles):
        other = profiles[1 - index]
        untouched = other["service"].state.read()
        home = profile["home"]
        with routed(home):
            os.environ.update(HERMES_SESSION_ID="same-bot-chat", HERMES_SESSION_KEY="same-bot-chat")
            db = SessionDB(db_path=home / "state.db")
            db.create_session("same-bot-chat", "desktop")
            assert db.set_session_title("same-bot-chat", "Bot Chat")
            db.close()
            (home / "runtime").mkdir(exist_ok=True)
            config = yaml.safe_load((home / "config.yaml").read_text())
            config["plugins"]["entries"]["profile-sync"]["settings"]["scheduled-enabled"] = True
            (home / "config.yaml").write_text(yaml.safe_dump(config))
            worker = importlib.import_module(profile["module"].__package__ + ".scheduled_worker")
            scheduled, resolve = worker.native_service()
            shown = json.loads(profile["command"]("schedule-status"))
            enrollment = json.loads(
                profile["command"]("schedule-approve " + shown["enrollment_revision"])
            )
            assert enrollment["status"] != "error", enrollment
            before_remote = helpers["git"](root / f"remote-{index}.git", "rev-parse", "master")
            profile["ask"][0] = True
            local = profile["content"] + b"Scheduled fixture local addition.\n"
            (home / "SOUL.md").write_bytes(local)
            report = worker.run(scheduled, resolve=resolve)
            assert "Keep these fixture instructions?" in report, report
            waiting = scheduled._output(scheduled.state.read()["pending"])
            assert waiting["status"] == "pending", waiting
            scheduled_calls = len(profile["calls"])
            assert worker.run(scheduled, resolve=resolve) == ""
            assert len(profile["calls"]) == scheduled_calls
            owner = dict(
                profile_home=str(home),
                session_id="same-bot-chat",
                lease_id="fixture-lease",
                live_session_id="fixture-ui",
            )
            job = dict(
                id="same-job-id",
                name="Profile Sync fixture",
                execution_id="same-execution-id",
                no_agent=True,
                deliver="bot-chat",
            )
            seen = []
            saved = profile["service"].state.read()
            call_count = len(profile["calls"])

            def submit(
                *args, _seen=seen, _profile=profile, _saved=saved, _call_count=call_count, **kwargs
            ):
                _seen.append(args[3])
                _collect_pre_llm_call_context(
                    SimpleNamespace(
                        session_id="same-bot-chat", platform="desktop", model="fixture"
                    ),
                    effective_task_id="report-task",
                    turn_id="report-turn",
                    original_user_message=args[3],
                    messages=[],
                    conversation_history=[],
                )
                denied = json.loads(
                    handle_function_call(
                        "profile_sync",
                        {"action": "check"},
                        session_id="same-bot-chat",
                        task_id="report-task",
                        turn_id="report-turn",
                        tool_call_id="report-check",
                        enabled_tools=["profile_sync"],
                    )
                )
                assert denied["status"] == "error" and "report" in denied["message"].lower(), denied
                assert _profile["service"].state.read() == _saved
                assert len(_profile["calls"]) == _call_count
                kwargs["terminal_callback"](
                    {"status": "settled", "text": "Artificial report summary"}
                )
                return True

            with (
                patch.object(mailbox, "find_canonical_live_owner", return_value=owner),
                patch.object(mailbox, "find_canonical_owner", return_value=owner),
                patch("hermes_cli.config_effective.load_user_config_effective", return_value={}),
            ):
                delivery._deliver_to_bot_chat(job, report, "")
                key = job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["delivery_id"]
                queued = mailbox.read_delivery_result(home, key)
                assert queued["status"] == "queued" and queued["owner"] == owner
                assert queued["message"].endswith(report)
                session = dict(
                    agent=object(),
                    session_key="same-bot-chat",
                    active_session_lease=SimpleNamespace(released=False, lease_id="fixture-lease"),
                )
                with patch.dict(
                    _poll_bot_live_delivery_once.__globals__,
                    {
                        "_session_home": lambda session, home=home: home,
                        "_session_turn_admission": lambda session: contextlib.nullcontext(True),
                        "_run_prompt_submit": submit,
                    },
                ):
                    assert _poll_bot_live_delivery_once("fixture-ui", session)
                settled = mailbox.read_delivery_result(home, key)
                assert settled["status"] == "settled"
                assert seen == [queued["message"]]
                delivery._deliver_to_bot_chat(dict(job), report, "")
                assert mailbox.claim_pending_delivery(home, owner) is None
            _collect_pre_llm_call_context(
                SimpleNamespace(session_id="same-bot-chat", platform="desktop", model="fixture"),
                effective_task_id="operator-task",
                turn_id="operator-turn",
                original_user_message="Keep the scheduled fixture change.",
                messages=[],
                conversation_history=[],
            )
            assert "original_reply" not in scheduled.state.read()["pending"]
            profile["ask"][0] = False
            pid = waiting["pending_id"]
            stale = json.loads(
                profile["command"](f"answer {pid} stale Keep the scheduled fixture change.")
            )
            assert stale["status"] == "error", stale
            ready = json.loads(
                profile["command"](
                    f"answer {pid} {waiting['revision']} Keep the scheduled fixture change."
                )
            )
            assert ready["status"] == "ready", ready
            assert worker.run(scheduled, resolve=resolve) == ""
            assert (
                helpers["git"](root / f"remote-{index}.git", "rev-parse", "master") == before_remote
            )
            completed = json.loads(
                profile["command"](f"approve {pid} {ready['revision']} --writers-paused")
            )
            assert completed["status"] == "completed", completed
            assert (
                helpers["git"](root / f"remote-{index}.git", "show", "master:SOUL.md")
                == local.decode().strip()
            )
            final_calls = len(profile["calls"])
            assert worker.run(scheduled, resolve=resolve) == ""
            assert len(profile["calls"]) == final_calls
            reports.append(
                dict(
                    profile_home=str(home),
                    receipt=key,
                    settled=True,
                    report_only_check_denied=True,
                    duplicate_suppressed=True,
                    real_scheduled_worker_question=True,
                    scheduled_plain_text_not_captured=True,
                    revision_bound_slash_resume=True,
                    later_tick_did_not_apply=True,
                    separate_manual_apply=True,
                    later_unchanged_tick_silent=True,
                    owner_and_prompt_submit="fixtures",
                )
            )
        assert other["service"].state.read() == untouched

    with routed(profiles[0]["home"]):
        profiles[0]["manager"].unload()
        try:
            profiles[0]["module"].get_scheduled_context(profiles[0]["home"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("An unloaded profile retained its context")
    with routed(profiles[1]["home"]):
        assert (
            profiles[1]["module"].get_scheduled_context(profiles[1]["home"])
            is profiles[1]["context"]
        )
        assert registry.get_entry("profile_sync", scope=profiles[1]["manager"].scope_key)
    result = dict(
        status="passed",
        mode="wheel" if wheel_site else "directory-copy",
        profiles=2,
        native_managers_distinct=True,
        native_contexts_and_llm_distinct=True,
        same_session_turn_task_ids_isolated=True,
        foreign_pending_answers_denied=True,
        original_replies_separate=True,
        apply_separate=True,
        unload_isolated=True,
        bot_chat_routes=reports,
        provider_calls=0,
        credentials_removed=True,
        namespace_modules=[p["module"].__name__ for p in profiles],
        imported_plugin_files=[p["module"].__file__ for p in profiles],
        source_hashes={
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (source / "src/hermes_agent_sync").glob("*")
            if p.is_file()
        },
        runtime_stamp=runtime_stamp(host),
        scratch=str(root),
    )
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
