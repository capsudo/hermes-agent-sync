"""Supervised script driver; artificial LLM and disposable Git only."""

import importlib
import json

import pytest
from test_integration import service as service_fixture

from hermes_agent_sync.scheduled_check import ScheduledCheckError

service = service_fixture


def worker():
    module = importlib.util.find_spec("hermes_agent_sync.scheduled_worker")
    assert module is not None, "supervised scheduled worker is not implemented"
    return importlib.import_module("hermes_agent_sync.scheduled_worker")


def approved(service):
    build, home, llm, left = service
    svc = build()
    pid = json.loads(svc.tool({"action": "check"}))["pending_id"]
    assert json.loads(svc.command("setup " + pid))["status"] == "ready"
    assert json.loads(svc.command("approve " + pid + " --writers-paused"))["status"] == "completed"
    svc = build()
    settings = {"scheduled-enabled": True}
    svc.context.get_config = lambda key, default=None: settings.get(
        key,
        {
            "data-repo-url": svc.repo_url,
            "data-repo-branch": svc.branch,
            "memory-guard-enabled": False,
        }.get(key, default),
    )

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    return svc, resolve, home, llm, settings


def test_unchanged_tick_has_no_output_or_model_calls(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    calls = len(llm.calls)
    assert w.run(svc, resolve=resolve) == ""
    assert w.run(svc, resolve=resolve) == ""
    assert len(llm.calls) == calls


def test_changed_tick_reviews_publishes_once_and_restart_is_silent(service, monkeypatch, git_run):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    before = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"scheduled local change")
    report = w.run(svc, resolve=resolve)
    assert report.startswith("[PROFILE_SYNC_SCHEDULED_REPORT_V1]")
    assert "not approval" in report.lower()
    assert len(llm.calls) == before + 1
    assert git_run(service[3], "show", "origin/master:SOUL.md") == "remote"
    git_run(service[3], "fetch", "origin")
    assert git_run(service[3], "show", "origin/master:SOUL.md") == "scheduled local change"
    assert svc.journal.read() is None
    assert w.run(svc, resolve=resolve) == ""
    assert len(llm.calls) == before + 1


def test_question_is_durable_deduplicated_and_existing_ready_never_auto_applies(
    service, monkeypatch
):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_bytes(b"question input")
    llm.ask = True
    report = w.run(svc, resolve=resolve)
    assert "Keep this change?" in report
    before = len(llm.calls)
    assert w.run(svc, resolve=resolve) == ""
    assert len(llm.calls) == before
    with svc.state.locked():
        state = svc._load()
        assert state["pending"]["status"] == "pending"
        # Synthetic answered-review state must never become tick permission.
        state["pending"]["status"] = "ready"
        svc._save(state)
    assert w.run(svc, resolve=resolve) == ""
    assert len(llm.calls) == before
    assert svc.journal.read() is None


def test_per_launch_claim_is_one_use_and_denial_is_latched(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    with pytest.raises(w.WorkerBlocked):
        w.Claim(svc, resolve).start()
    settings["scheduled-enabled"] = False
    with pytest.raises(w.WorkerBlocked):
        claim.validate()
    settings["scheduled-enabled"] = True
    with pytest.raises(w.WorkerBlocked):
        claim.validate()
    with pytest.raises(w.WorkerBlocked):
        with claim.admit():
            pytest.fail("latched worker reached mutation")


def test_revoked_worker_cannot_reuse_after_new_generation(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    old = claim.generation
    assert w.stop(svc) != old
    with pytest.raises(w.WorkerBlocked):
        claim.validate()
    with pytest.raises(w.WorkerBlocked):
        w.run(svc, resolve=resolve)


def test_first_sync_and_unapproved_scope_cannot_be_enrolled(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc = service[0]()
    svc.context.get_config = lambda key, default=None: {
        "scheduled-enabled": True,
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
    }.get(key, default)

    def resolve():
        return (svc.home, svc.repo_url, svc.branch, "fixture-user", False)

    with pytest.raises(w.WorkerBlocked):
        w.approve(svc, resolve=resolve)
    assert not service[2].calls


def test_review_crash_is_not_repeated_on_restart(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_bytes(b"new content")
    count = []

    def crash(**kwargs):
        count.append(True)
        raise RuntimeError("synthetic provider uncertainty")

    monkeypatch.setattr(llm, "complete", crash)
    with pytest.raises(ScheduledCheckError):
        w.run(svc, resolve=resolve)
    calls = len(count)
    assert calls > 0
    with pytest.raises(w.WorkerBlocked):
        w.run(svc, resolve=resolve)
    assert len(count) == calls
    with svc.state.locked():
        assert svc._load()["pending"]["status"] == "review-running"


def test_main_uses_worker_and_emits_only_nonempty_report(monkeypatch, capsys):
    w = worker()
    assert callable(getattr(w, "main", None)), "native supervised entrypoint is missing"
    calls = []
    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.scheduled_opt_in_enabled", lambda: True)
    monkeypatch.setattr(w, "native_service", lambda: ("service", "resolve"))
    monkeypatch.setattr(w, "run", lambda svc, *, resolve: calls.append((svc, resolve)) or "")
    assert w.main([]) == 0
    assert capsys.readouterr().out == ""
    assert calls == [("service", "resolve")]
    monkeypatch.setattr(w, "run", lambda svc, *, resolve: "synthetic report")
    assert w.main([]) == 0
    assert capsys.readouterr().out == "synthetic report\n"


def test_typed_admission_rejects_unbound_or_wrong_candidate(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    entered = []
    with pytest.raises(w.WorkerBlocked):
        with claim.admit("push", {"commit": "unrelated", "expected_remote": "unrelated"}):
            entered.append(True)
    assert entered == []


def test_exact_admitted_effect_is_not_repeatable(service, monkeypatch):
    w = worker()
    from hermes_agent_sync import scheduled_check

    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_bytes(b"new")
    claim = w.Claim(svc, resolve)
    claim.start()
    pid = scheduled_check.check(svc, resolve=resolve, worker_id=claim.id)["pending_id"]
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "ready"
    claim.bind_effects(pid)
    effects = []

    def duplicate(kind, details):
        from contextlib import contextmanager

        @contextmanager
        def guard():
            with claim.admit(kind, details):
                yield
            effects.append(kind)
            with pytest.raises(w.WorkerBlocked):
                with claim.admit(kind, details):
                    effects.append("REPEATED")

        return guard()

    # No second request is authorized. Completion can reconcile the first.
    scheduled_check.execute_ready(svc, resolve=resolve, pending_id=pid, mutation_scope=duplicate)
    assert effects == ["push"]


def test_already_started_file_finishes_but_next_apply_and_push_are_denied(
    service, monkeypatch, git_run
):
    w = worker()
    from hermes_agent_sync.safe_io import JournalStore, LockedProfile

    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    left = service[3]
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, instructions.md]\n"
    )
    (left / "instructions.md").write_bytes(b"original second")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Two disposable selected files")
    git_run(left, "push", "origin", "master")
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (left / "SOUL.md").write_bytes(b"first remote update")
    (left / "instructions.md").write_bytes(b"second remote update")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Two remote changes")
    git_run(left, "push", "origin", "master")
    applied = []
    original_apply = LockedProfile.apply
    original_write = JournalStore.write

    def apply(locked, path, before, after):
        original_apply(locked, path, before, after)
        applied.append(path)

    stopped = []

    def write(store, record):
        original_write(store, record)
        if (
            store.path.name == "execution"
            and len(record.get("applied_paths", [])) == 1
            and record.get("applying_path") is None
            and not stopped
        ):
            stopped.append(w.stop(svc))

    monkeypatch.setattr(LockedProfile, "apply", apply)
    monkeypatch.setattr(JournalStore, "write", write)
    with pytest.raises(ScheduledCheckError):
        w.run(svc, resolve=resolve)
    assert stopped
    assert applied == ["SOUL.md"]
    assert (home / "SOUL.md").read_bytes() == b"first remote update"
    assert (home / "instructions.md").read_bytes() == b"original second"
    assert svc.journal.read() is not None
    before = len(llm.calls)
    with pytest.raises(w.WorkerBlocked):
        w.run(svc, resolve=resolve)
    assert len(llm.calls) == before


def test_status_revision_binds_enrollment_and_stop(service, monkeypatch):
    w = worker()
    assert callable(getattr(w, "status", None)), "scheduled command status is missing"
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    status = w.status(svc, resolve=resolve)
    assert len(status["enrollment_revision"]) == len(status["revision"]) == 64
    assert status["approved_scope"] is None
    assert status["proposed_scope"]["url"] == svc.repo_url
    assert status["proposed_scope"]["branch"] == svc.branch
    assert status["proposed_scope"]["home"] == str(svc.home)
    assert status["proposed_scope"]["principal"] == svc._identity().principal
    assert status["proposed_scope"]["rules"] == svc._load()["approved_rules"]
    with pytest.raises(w.WorkerBlocked):
        w.approve(svc, resolve=resolve, expected_revision="stale")
    w.approve(svc, resolve=resolve, expected_revision=status["enrollment_revision"])
    enabled = w.status(svc, resolve=resolve)
    assert enabled["enabled"] is True
    assert enabled["approved_scope"] == enabled["proposed_scope"]
    with pytest.raises(w.WorkerBlocked):
        w.stop(svc, expected_revision=status["revision"])
    w.stop(svc, expected_revision=enabled["revision"])
    assert w.status(svc, resolve=resolve)["enabled"] is False


def test_finished_launch_cannot_be_started_again(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    claim.finish()
    with pytest.raises(w.WorkerBlocked):
        claim.start()


def test_new_launch_cannot_bind_an_existing_ready_result(service, monkeypatch):
    w = worker()
    from hermes_agent_sync import scheduled_check

    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_bytes(b"existing ready input")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "ready"
    claim = w.Claim(svc, resolve)
    claim.start()
    with pytest.raises(w.WorkerBlocked):
        claim.bind_effects(pid)


def test_explicit_reenrollment_can_retire_only_a_definitively_dead_resolved_claim(
    service, monkeypatch
):
    import subprocess
    import sys

    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    w.stop(svc)
    with pytest.raises(w.WorkerBlocked):
        w.approve(
            svc,
            resolve=resolve,
            expected_revision=w.status(svc, resolve=resolve)["enrollment_revision"],
        )
    # A real short-lived child supplies boot/start identity and has exited.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, os; "
            "from hermes_agent_sync.scheduled_worker import _process_identity; "
            "print(json.dumps(_process_identity(os.getpid())))",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    dead = json.loads(result.stdout)
    store = w._authority(svc)
    with store.locked():
        saved = store.read()
        saved["claim"]["owner"] = dead
        store.write(saved)
    token = w.status(svc, resolve=resolve)["enrollment_revision"]
    w.approve(svc, resolve=resolve, expected_revision=token)
    saved = store.read()
    assert saved["claim"] is None
    assert saved["retired_claims"][-1]["claim"]["id"] == claim.id
    assert w.run(svc, resolve=resolve) == ""


@pytest.mark.parametrize(
    "policy",
    [
        {"enabled": [], "disabled": []},
        {"enabled": ["profile-sync"], "disabled": ["profile-sync"]},
        {"enabled": ["profile-sync"], "entries": {}},
        {
            "enabled": ["profile-sync"],
            "entries": {"profile-sync": {"settings": {"scheduled-enabled": False}}},
        },
    ],
)
def test_known_disabled_ticks_do_not_discover_or_emit_native_failures(monkeypatch, capsys, policy):
    import sys
    from types import SimpleNamespace

    w = worker()
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.config",
        SimpleNamespace(load_config_readonly=lambda: {"plugins": policy}),
    )
    entered = []
    monkeypatch.setattr(w, "native_service", lambda: entered.append(True))
    assert w.main([]) == 0
    assert entered == []
    assert capsys.readouterr().out == ""


def test_inference_holds_no_profile_or_state_lock_and_stop_denies_result(service, monkeypatch):
    from hermes_agent_sync.safe_io import JournalStore, SafeProfile

    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_bytes(b"review input")
    original = llm.complete
    observed = []

    def stop_during_model(**kwargs):
        with SafeProfile(home).locked(("SOUL.md",)):
            with JournalStore(svc.state.path).locked():
                observed.append("no locks")
                w.stop(svc)
        return original(**kwargs)

    monkeypatch.setattr(llm, "complete", stop_during_model)
    with pytest.raises(ScheduledCheckError):
        w.run(svc, resolve=resolve)
    assert observed == ["no locks"]
    assert svc.journal.read() is None
    assert (home / "SOUL.md").read_bytes() == b"review input"


def test_report_uncertainty_never_repeats_effect_or_model(service, monkeypatch, git_run):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_bytes(b"once only")

    def crash_after_report_saved(claim):
        raise RuntimeError("synthetic report boundary crash")

    monkeypatch.setattr(w.Claim, "finish", crash_after_report_saved)
    with pytest.raises(RuntimeError, match="report boundary"):
        w.run(svc, resolve=resolve)
    calls = len(llm.calls)
    saved = w._authority(svc).read()
    assert len(saved["reports"]) == 1
    assert saved["reports"][0]["delivery"] == "uncertain"
    with pytest.raises(w.WorkerBlocked):
        w.run(svc, resolve=resolve)
    assert len(llm.calls) == calls
    git_run(service[3], "fetch", "origin")
    assert git_run(service[3], "show", "origin/master:SOUL.md") == "once only"


def test_worker_never_deletes_a_whole_file_without_manual_confirmation(
    service, monkeypatch, git_run
):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    left = service[3]
    (left / "SOUL.md").unlink()
    git_run(left, "add", "SOUL.md")
    git_run(left, "commit", "-m", "Disposable remote deletion")
    git_run(left, "push", "origin", "master")
    report = w.run(svc, resolve=resolve)
    assert '"status": "pending"' in report
    assert (home / "SOUL.md").read_bytes() == b"remote"
    assert svc.journal.read() is None
    before = len(llm.calls)
    assert w.run(svc, resolve=resolve) == ""
    assert len(llm.calls) == before


def test_status_keeps_stop_revision_when_enrollment_scope_cannot_resolve(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)

    def unavailable():
        raise ValueError("private failed scope")

    shown = w.status(svc, resolve=unavailable)
    assert shown["enrollment_revision"] is None
    assert "private" not in str(shown)
    assert len(shown["revision"]) == 64
    w.stop(svc, expected_revision=shown["revision"])


@pytest.mark.parametrize("index,value", [(1, "not-a-boot-id"), (2, "not-start-ticks")])
def test_malformed_saved_process_identity_is_unknown_not_dead(index, value):
    import os

    w = worker()
    identity = w._process_identity(os.getpid())
    assert identity is not None
    identity[index] = value
    assert w._owner_state(identity) == "unknown"


@pytest.mark.parametrize("generation", [None, True, 1, "q" * 32])
def test_malformed_durable_generation_cannot_authorize_a_launch(service, monkeypatch, generation):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, settings = approved(service)
    w.approve(svc, resolve=resolve)
    store = w._authority(svc)
    with store.locked():
        saved = store.read()
        saved["generation"] = generation
        store.write(saved)
    with pytest.raises(w.WorkerBlocked):
        w.Claim(svc, resolve).start()
