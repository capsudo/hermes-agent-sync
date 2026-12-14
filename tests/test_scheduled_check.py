"""Disposable Git/profile tests of the deterministic scheduled precheck."""

import importlib
import json

import pytest
from test_integration import service as service_fixture

service = service_fixture


@pytest.fixture(autouse=True)
def enabled_scheduled_policy(monkeypatch):
    """Most workflow cases use a synthetic explicitly enabled native host."""
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )


def test_unchanged_approved_profile_does_not_wake(service):
    build, home, llm, _ = service
    pending = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pending))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pending + " --writers-paused"))["status"]
        == "completed"
    )
    before = len(llm.calls)
    try:
        scheduled = importlib.import_module("hermes_agent_sync.scheduled_check")
    except ModuleNotFoundError as exc:
        if exc.name != "hermes_agent_sync.scheduled_check":
            raise
        raise AssertionError("deterministic scheduled precheck is not implemented") from exc
    svc = build()
    scope = (home, svc.repo_url, svc.branch, "fixture-user", False)
    result = scheduled.check(svc, resolve=lambda: scope)
    assert result == {"wakeAgent": False}
    assert len(llm.calls) == before


def test_changed_work_is_durable_before_wake_and_never_reemitted(service):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    before = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"new local edit")
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    result = check(svc, resolve=resolve)
    assert result["wakeAgent"] is True
    pending_id = result["pending_id"]
    fresh = build()
    with fresh.state.locked():
        pending = fresh._load()["pending"]
    assert pending["id"] == pending_id
    assert pending["status"] == "reviewing"
    assert pending["principal"] == "fixture-user"
    assert pending["delivery"] == "uncertain"
    assert pending["prepared"]["local"]["files"][0]["data"] == "bmV3IGxvY2FsIGVkaXQ="
    assert check(build(), resolve=resolve) == {"wakeAgent": False}
    assert len(llm.calls) == before
    assert (home / "SOUL.md").read_bytes() == b"new local edit"


def test_supplied_principal_cannot_override_service_identity(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pending = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pending))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pending + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "forged-principal", False))
    with svc.state.locked():
        assert svc._load()["pending"] is None


def test_failed_pending_save_does_not_leave_orphan_git_pin(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    store = svc._store()
    before = store._git("for-each-ref", "--format=%(refname)", "refs/profile-sync/transactions/")
    monkeypatch.setattr(svc, "_save", lambda state: (_ for _ in ()).throw(OSError("save failed")))
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False))
    after = store._git("for-each-ref", "--format=%(refname)", "refs/profile-sync/transactions/")
    assert after == before


def test_delivery_failure_is_visible_after_restart_and_not_retried(service):
    from hermes_agent_sync.scheduled_check import check, delivery_status, record_delivery

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pending_id = check(svc, resolve=resolve)["pending_id"]
    record_delivery(build(), resolve=resolve, pending_id=pending_id, outcome="failed")
    assert delivery_status(build(), resolve=resolve, pending_id=pending_id) == "failed"
    assert check(build(), resolve=resolve) == {"wakeAgent": False}


def test_delivery_access_requires_exact_pending_id(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, delivery_status

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    check(svc, resolve=resolve)
    with pytest.raises(ScheduledCheckError):
        delivery_status(build(), resolve=resolve, pending_id=None)


def test_pending_rechecks_identity_before_suppressing(service):
    from types import SimpleNamespace

    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    check(svc, resolve=resolve)
    count = 0

    def identity(**kwargs):
        nonlocal count
        count += 1
        return SimpleNamespace(
            profile_home=home, principal="fixture-user" if count == 1 else "other"
        )

    svc.identity_provider = identity
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=resolve)


def test_setting_change_during_comparison_blocks_before_pending(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda name, default=None: settings.get(name, default)
    original = scheduled.prepare_comparison

    def change_setting(*args, **kwargs):
        result = original(*args, **kwargs)
        settings["memory-guard-enabled"] = True
        return result

    monkeypatch.setattr(scheduled, "prepare_comparison", change_setting)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.check(
            svc,
            resolve=lambda: (
                home,
                svc.repo_url,
                svc.branch,
                "fixture-user",
                settings["memory-guard-enabled"],
            ),
        )
    with svc.state.locked():
        assert svc._load()["pending"] is None


def test_changed_settings_block_access_to_existing_scheduled_pending(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, delivery_status

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    scope = [home, svc.repo_url, svc.branch, "fixture-user", False]

    def resolve():
        return tuple(scope)

    pending_id = check(svc, resolve=resolve)["pending_id"]
    scope[4] = True
    with pytest.raises(ScheduledCheckError):
        delivery_status(build(), resolve=resolve, pending_id=pending_id)


def test_bootstrap_and_execution_journal_block_without_model(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, llm, _ = service
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=resolve)
    assert not llm.calls
    assert not (home / "SOUL.md").exists()
    with svc.journal.locked():
        svc.journal.write({"fixture": "unfinished execution"})
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=resolve)
    assert svc.journal.read() == {"fixture": "unfinished execution"}
    assert not llm.calls


def test_scheduled_pending_is_manual_workflow_compatible(service):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    before = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    pending_id = check(
        svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False)
    )["pending_id"]
    resumed = json.loads(build().command("resume " + pending_id))
    assert resumed["status"] == "ready"
    assert len(llm.calls) == before + 1
    assert (home / "SOUL.md").read_bytes() == b"changed"


def test_nonboolean_host_setting_cannot_be_mistaken_for_enabled(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": 1,
    }
    svc.context.get_config = lambda name, default=None: settings.get(name, default)
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", True))


def test_noop_does_not_even_initialize_the_model(service):
    from hermes_agent_sync.scheduled_check import check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()

    class NoModel:
        @property
        def llm(self):
            raise AssertionError("model initialized")

    svc.context = NoModel()
    assert check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False)) == {
        "wakeAgent": False
    }


def test_two_profiles_share_branch_but_keep_pending_work_isolated(service, tmp_path):
    from types import SimpleNamespace

    from hermes_agent_sync.integration import SyncService
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, delivery_status

    build, home, _, _ = service
    svc1 = build()
    home2 = tmp_path / "second-profile"
    home2.mkdir()
    identity2 = SimpleNamespace(profile_home=home2, principal="fixture-user", key="fixture-user")

    def build2():
        return SyncService(
            svc1.context,
            home2,
            svc1.repo_url,
            svc1.branch,
            identity_provider=lambda **kwargs: identity2,
            store_factory=svc1.store_factory,
        )

    for make in (build, build2):
        pid = json.loads(make().tool({"action": "check"}))["pending_id"]
        assert json.loads(make().command("setup " + pid))["status"] == "ready"
        assert (
            json.loads(make().command("approve " + pid + " --writers-paused"))["status"]
            == "completed"
        )
    (home / "SOUL.md").write_bytes(b"first profile only")

    def scope1():
        return (home, svc1.repo_url, svc1.branch, "fixture-user", False)

    def scope2():
        return (home2, svc1.repo_url, svc1.branch, "fixture-user", False)

    pid = check(build(), resolve=scope1)["pending_id"]
    assert check(build2(), resolve=scope2) == {"wakeAgent": False}
    with pytest.raises(ScheduledCheckError):
        delivery_status(build2(), resolve=scope2, pending_id=pid)
    assert (home2 / "SOUL.md").read_bytes() == b"remote"


def test_unknown_settings_make_precheck_fail_closed(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda key, default=None: settings.get(key, default)
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", None))


def test_scheduled_pending_stale_on_new_edit_before_manual_review(service):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    before = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"scheduled snapshot")
    svc = build()
    pending_id = check(
        svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False)
    )["pending_id"]
    (home / "SOUL.md").write_bytes(b"newer edit")
    assert json.loads(build().command("resume " + pending_id))["status"] == "stale"
    assert len(llm.calls) == before
    assert (home / "SOUL.md").read_bytes() == b"newer edit"


def test_scope_changed_while_waiting_for_lock_never_fetches(service, monkeypatch):
    from contextlib import contextmanager

    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()
    scope = [home, svc.repo_url, svc.branch, "fixture-user", False]
    original = svc.state.locked

    @contextmanager
    def changed_lock():
        with original() as state:
            scope[4] = True
            yield state

    calls = []

    def observed_fetch(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("comparison began after settings changed")

    monkeypatch.setattr(svc.state, "locked", changed_lock)
    monkeypatch.setattr(scheduled, "prepare_comparison", observed_fetch)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.check(svc, resolve=lambda: tuple(scope))
    assert scope[4] is True
    assert calls == []


def test_pin_failure_does_not_publish_pending_work(service, monkeypatch):
    from hermes_agent_sync.git_store import GitStore
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def fail_pin(*args, **kwargs):
        raise OSError("simulated pin failure")

    monkeypatch.setattr(GitStore, "pin", fail_pin)
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False))
    with svc.state.locked():
        assert svc._load()["pending"] is None


def test_missing_pending_pins_block_silent_suppression(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pending_id = check(svc, resolve=resolve)["pending_id"]
    svc._store().unpin(pending_id)
    with pytest.raises(ScheduledCheckError):
        check(build(), resolve=resolve)


def test_scheduled_delivery_failure_is_visible_through_status(service):
    from hermes_agent_sync.scheduled_check import check, record_delivery

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def resolve():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pending_id = check(svc, resolve=resolve)["pending_id"]
    record_delivery(build(), resolve=resolve, pending_id=pending_id, outcome="failed")
    assert json.loads(build().tool({"action": "status"}))["delivery"] == "failed"


def test_scheduled_resume_rejects_changed_memory_policy(service):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda key, default=None: settings.get(key, default)
    pending_id = check(
        svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False)
    )["pending_id"]
    before = len(llm.calls)
    settings["memory-guard-enabled"] = True
    assert json.loads(build().command("resume " + pending_id))["status"] == "error"
    assert len(llm.calls) == before


def test_same_inputs_with_advanced_remote_acknowledge_new_baseline(service, git_run):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, left = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    git_run(left, "commit", "--allow-empty", "-m", "fixture remote advance")
    git_run(left, "push", "origin", "master")
    remote = git_run(left, "rev-parse", "HEAD")
    svc = build()
    before = len(llm.calls)
    assert check(svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False)) == {
        "wakeAgent": False
    }
    assert svc._store().baseline().commit == remote
    assert len(llm.calls) == before


def test_noop_rechecks_selected_files_immediately_before_acknowledgement(
    service, git_run, monkeypatch
):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, left = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    git_run(left, "commit", "--allow-empty", "-m", "fixture remote advance")
    git_run(left, "push", "origin", "master")
    svc = build()
    before = svc._store().baseline()
    original = scheduled.prepare_comparison

    def changed_after_comparison(*args, **kwargs):
        result = original(*args, **kwargs)
        (home / "SOUL.md").write_bytes(b"later local edit")
        return result

    monkeypatch.setattr(scheduled, "prepare_comparison", changed_after_comparison)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.check(
            svc, resolve=lambda: (home, svc.repo_url, svc.branch, "fixture-user", False)
        )
    assert svc._store().baseline() == before


def test_pending_setting_change_does_not_silently_suppress_schedule(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda key, default=None: settings.get(key, default)

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", settings["memory-guard-enabled"])

    pid = check(svc, resolve=scope)["pending_id"]
    settings["memory-guard-enabled"] = True
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=scope)
    with svc.state.locked():
        assert svc._load()["pending"]["id"] == pid


def test_pin_changed_settings_type_is_not_equal_to_a_boolean(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    with svc.state.locked():
        state = svc._load()
        state["pending"]["scheduled_settings"]["memory-guard-enabled"] = 0
        svc._save(state)
    with pytest.raises(ScheduledCheckError):
        check(svc, resolve=scope)
    with svc.state.locked():
        assert svc._load()["pending"]["id"] == pid


def test_scheduled_review_runs_once_and_persists_question(service):
    from hermes_agent_sync import scheduled_check

    check = scheduled_check.check
    review = getattr(scheduled_check, "review", None)
    assert callable(review), "scheduled review is not implemented"

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    before = len(llm.calls)
    llm.ask = True
    result = review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "pending"
    assert result["pending_id"] == pid
    assert result["questions"][0]["question"] == "Keep this change?"
    assert len(llm.calls) == before + 1
    assert review(build(), resolve=scope, pending_id=pid)["status"] == "pending"
    assert len(llm.calls) == before + 1
    assert (home / "SOUL.md").read_bytes() == b"scheduled change"


def test_scheduled_review_does_not_replay_after_interrupted_inference(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    calls = []

    def fail(**kwargs):
        calls.append(True)
        raise RuntimeError("provider unavailable")

    llm.complete = fail
    with pytest.raises(ScheduledCheckError):
        review(svc, resolve=scope, pending_id=pid)
    before = len(calls)
    with pytest.raises(ScheduledCheckError):
        review(build(), resolve=scope, pending_id=pid)
    assert len(calls) == before
    status = json.loads(build().tool({"action": "status"}))
    assert status["status"] == "review-running"
    assert "next" in status


def test_cancelled_review_cannot_continue_after_cancellation(service):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    complete = llm.complete
    calls = []

    def cancel_during_review(**kwargs):
        calls.append(json.loads(build().command("cancel " + pid))["status"])
        return complete(**kwargs)

    llm.complete = cancel_during_review
    with pytest.raises(ScheduledCheckError):
        review(svc, resolve=scope, pending_id=pid)
    assert calls == ["cancelled"]
    assert json.loads(build().tool({"action": "status"}))["status"] == "idle"
    assert (home / "SOUL.md").read_bytes() == b"scheduled change"


def test_scheduled_review_does_not_repeat_after_changes_in_review(service):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    complete = llm.complete
    calls = []

    def edit_during_review(**kwargs):
        calls.append(True)
        (home / "SOUL.md").write_bytes(b"newer edit")
        return complete(**kwargs)

    llm.complete = edit_during_review
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "stale"
    assert (home / "SOUL.md").read_bytes() == b"newer edit"
    from hermes_agent_sync.scheduled_check import ScheduledCheckError

    with pytest.raises(ScheduledCheckError):
        review(build(), resolve=scope, pending_id=pid)
    assert calls == [True]


def test_review_rechecks_settings_after_fresh_comparison(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda key, default=None: settings.get(key, default)

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", settings["memory-guard-enabled"])

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    original = svc._fresh
    calls = []

    def change_after_second_fetch(*args):
        result = original(*args)
        calls.append(True)
        if len(calls) == 2:
            settings["memory-guard-enabled"] = True
        return result

    monkeypatch.setattr(svc, "_fresh", change_after_second_fetch)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.review(svc, resolve=scope, pending_id=pid)
    with svc.state.locked():
        pending = svc._load()["pending"]
    assert pending["status"] == "review-running"
    assert pending["review"] is None


def test_review_does_not_resume_when_scheduled_git_pins_missing(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    svc._store().unpin(pid)
    before = len(llm.calls)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.review(svc, resolve=scope, pending_id=pid)
    assert len(llm.calls) == before


def test_scheduled_script_emits_only_pending_id_and_silences_unchanged(service):
    from hermes_agent_sync import scheduled_check as scheduled

    emit = getattr(scheduled, "script_output", None)
    assert callable(emit), "scheduled script output adapter not implemented"
    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    before = len(llm.calls)
    assert emit(svc, resolve=scope) == ""
    (home / "SOUL.md").write_bytes(b"private changed instructions")
    output = emit(svc, resolve=scope)
    with svc.state.locked():
        pid = svc._load()["pending"]["id"]
    assert pid in output
    assert "private changed instructions" not in output
    assert emit(build(), resolve=scope) == ""
    assert len(llm.calls) == before


def test_library_scheduled_review_requires_matching_principal(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    before = len(llm.calls)
    with pytest.raises(ScheduledCheckError):
        review(build("other-user"), resolve=scope, pending_id=pid)
    assert len(llm.calls) == before
    result = review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "pending"
    assert result["questions"][0]["question"] == "Keep this change?"
    assert len(llm.calls) == before + 1
    assert review(build(), resolve=scope, pending_id=pid)["status"] == "pending"
    assert len(llm.calls) == before + 1


def test_scheduled_script_entrypoint_runs_in_disposable_profile(service, monkeypatch, capsys):
    from hermes_agent_sync import scheduled_check as scheduled

    main = getattr(scheduled, "main", None)
    assert callable(main), "scheduled native script entrypoint not implemented"
    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    monkeypatch.setattr(scheduled, "native_service", lambda: (svc, scope))
    before = len(llm.calls)
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out) == {"wakeAgent": False}
    (home / "SOUL.md").write_bytes(b"changed in fixture")
    assert main([]) == 0
    output = capsys.readouterr().out
    assert json.loads(output) == {"wakeAgent": True}
    with svc.state.locked():
        assert svc._load()["pending"] is None
    assert "changed in fixture" not in output
    assert len(llm.calls) == before


def test_native_script_service_rechecks_enabled_own_profile_settings(service, monkeypatch):
    import sys
    from types import SimpleNamespace

    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    original = build()
    identity = SimpleNamespace(profile_home=home, principal="fixture-user")
    monkeypatch.setattr("hermes_agent_sync.native_host.scheduled_bot_identity", lambda: identity)
    config = {
        "plugins": {
            "enabled": ["profile-sync"],
            "disabled": [],
            "entries": {
                "profile-sync": {
                    "settings": {
                        "data-repo-url": original.repo_url,
                        "data-repo-branch": original.branch,
                        "memory-guard-enabled": False,
                    }
                }
            },
        }
    }
    monkeypatch.setitem(
        sys.modules, "hermes_cli.config", SimpleNamespace(load_config_readonly=lambda: config)
    )
    svc, scope = scheduled.native_service()
    svc.store_factory = original.store_factory
    before = len(llm.calls)
    assert scheduled.script_output(svc, resolve=scope) == ""
    config["plugins"]["disabled"].append("profile-sync")
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.script_output(svc, resolve=scope)
    assert len(llm.calls) == before


def test_scheduled_module_invokes_main_through_python_module(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    result = subprocess.run(
        [sys.executable, "-m", "hermes_agent_sync.scheduled_check", "unexpected"],
        cwd=tmp_path,
        env={
            **os.environ,
            "HERMES_HOME": str(tmp_path),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "takes no arguments" in result.stderr


def test_profile_local_cron_wrapper_runs_installed_package(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    wrapper = root / "scripts" / "profile-sync-cron.py"
    assert wrapper.is_file(), "profile-local cron wrapper is missing"
    script = tmp_path / "profile-sync-cron.py"
    script.write_bytes(wrapper.read_bytes())
    result = subprocess.run(
        [sys.executable, str(script), "unexpected"],
        cwd=tmp_path,
        env={**os.environ, "HERMES_HOME": str(tmp_path), "PYTHONPATH": str(root / "src")},
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "takes no arguments" in result.stderr


def test_scheduled_review_tool_blocks_even_if_review_identity_is_available(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    identity = svc._identity()
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.current_scheduled_review_identity", lambda: identity
    )
    svc.identity_provider = lambda **kwargs: (_ for _ in ()).throw(ValueError("not attended"))
    before = len(llm.calls)
    result = json.loads(svc.tool({"action": "scheduled-review", "pending_id": pid}))
    assert result["status"] == "error"
    assert len(llm.calls) == before
    assert json.loads(svc.command("approve " + pid + " --writers-paused"))["status"] == "error"
    assert (home / "SOUL.md").read_bytes() == b"scheduled change"


def test_scheduled_review_failure_never_loses_pending_work(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()
    (home / "SOUL.md").write_bytes(b"changed")

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]

    def fail(**kwargs):
        raise OSError("private provider exception")

    llm.complete = fail
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.review(svc, resolve=scope, pending_id=pid)
    result = json.loads(build().tool({"action": "status"}))
    assert result["pending_id"] == pid
    assert result["status"] == "review-running"
    assert "private provider exception" not in json.dumps(result)
    assert scheduled.check(build(), resolve=scope) == {"wakeAgent": False}


def test_user_answer_cannot_be_written_while_scheduled_review_is_running(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    svc = build()
    (home / "SOUL.md").write_bytes(b"changed")

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    complete = llm.complete
    seen = []

    def try_answer(**kwargs):
        seen.append(
            json.loads(build().tool({"action": "answer", "pending_id": pid, "answer": "yes"}))[
                "status"
            ]
        )
        return complete(**kwargs)

    llm.complete = try_answer
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    assert seen == ["error"]


def test_profile_local_cron_wrapper_loads_directory_plugin_without_installed_package(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    home = tmp_path / "profile"
    plugin = home / "plugins" / "profile-sync"
    shutil.copytree(
        root / "src" / "hermes_agent_sync",
        plugin / "src" / "hermes_agent_sync",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    scripts = home / "scripts"
    scripts.mkdir()
    script = scripts / "profile-sync-cron.py"
    script.write_bytes((root / "scripts" / "profile-sync-cron.py").read_bytes())
    result = subprocess.run(
        [sys.executable, "-I", str(script), "unexpected"],
        cwd=tmp_path,
        env={**os.environ, "HERMES_HOME": str(home)},
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "takes no arguments" in result.stderr


def test_library_fixture_scheduled_work_answer_stays_durable_and_rechecks_staleness(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    result = review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "pending"
    llm.ask = False
    result = json.loads(build().command("answer " + pid + " Keep this"))
    assert result["status"] == "ready"
    assert (home / "SOUL.md").read_bytes() == b"scheduled change"
    resumed = build()
    with resumed.state.locked():
        state = resumed._load()
    assert state["pending"]["id"] == pid
    assert state["pending"]["status"] == "ready"
    assert resumed.journal.read() is None
    calls = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"newer edit after answer")
    stale = json.loads(
        resumed.command(
            f"approve {pid} {result['revision']} --writers-paused", require_revision=True
        )
    )
    assert stale["status"] == "stale"
    assert len(llm.calls) == calls
    assert (home / "SOUL.md").read_bytes() == b"newer edit after answer"


def test_scheduled_review_rechecks_pending_after_comparison(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda key, default=None: settings.get(key, default)

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", settings["memory-guard-enabled"])

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    fresh = svc._fresh

    def change_then_restore(*args):
        result = fresh(*args)
        settings["memory-guard-enabled"] = True
        return result

    monkeypatch.setattr(svc, "_fresh", change_then_restore)
    before = len(llm.calls)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.review(svc, resolve=scope, pending_id=pid)
    assert len(llm.calls) == before
    with svc.state.locked():
        assert svc._load()["pending"]["status"] == "reviewing"


def test_scheduled_ready_review_can_complete_without_interactive_command(service):
    from hermes_agent_sync import scheduled_check as scheduled

    execute = getattr(scheduled, "execute_ready", None)
    assert callable(execute), "automatic scheduled apply is not implemented"
    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    result = execute(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "completed"
    status = json.loads(build().tool({"action": "status"}))
    assert status["status"] == "scheduled-outcomes"
    assert any(event["kind"] == "completion" for event in status["scheduled_outcomes"])


def test_library_fixture_scheduled_answer_requires_separate_apply_confirmation(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new local edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "pending"
    llm.ask = False
    result = json.loads(build().command("answer " + pid + " Keep"))
    assert result["status"] == "ready"
    assert build().journal.read() is None
    result = json.loads(
        build().command(
            f"approve {pid} {result['revision']} --writers-paused", require_revision=True
        )
    )
    assert result["status"] == "completed"
    status = json.loads(build().tool({"action": "status"}))
    assert status["status"] == "scheduled-outcomes"
    assert any(event["kind"] == "completion" for event in status["scheduled_outcomes"])


def test_automatic_scheduled_execution_detects_skills_approval_policy(
    service, git_run, monkeypatch
):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, left = service
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, skills/**]\n"
    )
    skill = left / "skills" / "example" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"original")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture skill")
    git_run(left, "push", "origin", "master")
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.validate_skill_policy", lambda *args, **kwargs: None
    )
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    local = home / "skills" / "example" / "SKILL.md"
    local.write_bytes(b"local edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.validate_scheduled_skill_policy",
        lambda home: None,
        raising=False,
    )
    assert scheduled.execute_ready(svc, resolve=scope, pending_id=pid)["status"] == "completed"
    assert local.read_bytes() == b"local edit"


def test_scheduled_skill_policy_is_revalidated_immediately_before_local_apply(
    service, git_run, monkeypatch
):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.safe_io import LockedProfile

    build, home, _, left = service
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, skills/**]\n"
    )
    skill = left / "skills" / "example" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"original")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture skill")
    git_run(left, "push", "origin", "master")
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.validate_skill_policy", lambda *args, **kwargs: None
    )
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    skill.write_bytes(b"remote edit")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture edit")
    git_run(left, "push", "origin", "master")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    calls = []

    def policy(home):
        calls.append(True)
        if len(calls) > 1:
            raise ValueError("native policy changed")

    monkeypatch.setattr("hermes_agent_sync.native_host.validate_scheduled_skill_policy", policy)
    writes = []
    original = LockedProfile.apply

    def observe(self, *args, **kwargs):
        writes.append(args[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LockedProfile, "apply", observe)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    assert writes == []
    assert (home / "skills/example/SKILL.md").read_bytes() == b"original"


def test_scheduled_review_uses_native_memory_guard_on_automatic_apply(
    service, git_run, monkeypatch
):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, left = service
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, memories/USER.md]\n"
    )
    memory = left / "memories" / "USER.md"
    memory.parent.mkdir()
    memory.write_bytes(b"original")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture memory")
    git_run(left, "push", "origin", "master")
    calls = []

    class Guard:
        def bind_approval(self, *args, **kwargs):
            return None

        def validate(self, path, before, after, **kwargs):
            calls.append((path, before, after))

    guard = Guard()
    monkeypatch.setattr("hermes_agent_sync.native_host.memory_guard", lambda *a, **kw: guard)
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.scheduled_memory_guard", lambda *a, **kw: guard
    )
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    calls.clear()
    memory.write_bytes(b"new preference")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture preference")
    git_run(left, "push", "origin", "master")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    assert scheduled.execute_ready(svc, resolve=scope, pending_id=pid)["status"] == "completed"
    # Batch and per-write validation both run, alongside publication-boundary
    # checks. Every check validates the exact same reviewed memory transition.
    assert len(calls) >= 2
    assert all(call == calls[0] for call in calls)
    assert calls[0][0] == "memories/USER.md"
    assert (home / "memories/USER.md").read_bytes() == b"new preference"


def test_library_fixture_scheduled_work_remains_manual_when_native_approval_required(
    service, git_run, monkeypatch
):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, left = service
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, skills/**]\n"
    )
    skill = left / "skills/example/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"original")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture skill")
    git_run(left, "push", "origin", "master")
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.validate_skill_policy", lambda *a, **kw: None
    )
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "skills/example/SKILL.md").write_bytes(b"local edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]

    def deny(home):
        raise ValueError("manual approval")

    monkeypatch.setattr("hermes_agent_sync.native_host.validate_scheduled_skill_policy", deny)
    result = scheduled.review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "ready"
    assert result["pending_id"] == pid
    assert "/profile-sync approve" in result["next"]
    assert (home / "skills/example/SKILL.md").read_bytes() == b"local edit"
    assert svc.journal.read() is None


def test_automatic_sync_does_not_claim_other_writers_were_paused(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"automatic change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    observed = []
    original = SyncExecutor.execute

    def observe(self, *args, **kwargs):
        observed.append(kwargs.copy())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SyncExecutor, "execute", observe)
    assert scheduled.execute_ready(svc, resolve=scope, pending_id=pid)["status"] == "completed"
    assert observed[0].get("writers_paused") is not True
    assert observed[0].get("allow_uncooperative_writers") is True


def test_automatic_refuses_forged_pending_identity_binding(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    before = svc._store().baseline()
    with svc.state.locked():
        state = svc._load()
        state["pending"]["principal"] = "other-owner"
        svc._save(state)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    assert svc.journal.read() is None
    assert svc._store().baseline() == before


def test_automatic_execution_recovers_after_post_apply_interruption(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    original = SyncExecutor._publish

    def interrupt(self, record):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(SyncExecutor, "_publish", interrupt)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    assert svc.journal.read() is not None
    monkeypatch.setattr(SyncExecutor, "_publish", original)
    recover = getattr(scheduled, "recover", None)
    assert callable(recover), "scheduled recovery is not implemented"
    recovered = recover(svc, resolve=scope, pending_id=pid)
    assert recovered["status"] == "completed"
    assert svc.journal.read() is None


def test_scheduled_delivery_uncertainty_remains_visible_when_review_starts(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    result = scheduled.review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "ready"
    assert result["delivery"] == "uncertain"


def test_scheduled_recovery_refuses_incomplete_apply_without_writes(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor

    build, home, _, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"

    def interrupt(self, record):
        if record["stage"] == "applying":
            raise OSError("interrupted")
        return original(self, record)

    original = SyncExecutor._save
    monkeypatch.setattr(SyncExecutor, "_save", interrupt)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    monkeypatch.setattr(SyncExecutor, "_save", original)
    before = (home / "SOUL.md").read_bytes()
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(svc, resolve=scope, pending_id=pid)
    assert (home / "SOUL.md").read_bytes() == before
    assert svc.journal.read() is not None


def test_next_scheduled_tick_reconciles_applied_journal_without_model(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    original = SyncExecutor._publish

    def interrupt(self, record):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(SyncExecutor, "_publish", interrupt)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    monkeypatch.setattr(SyncExecutor, "_publish", original)
    before = len(llm.calls)
    output = scheduled.script_output(build(), resolve=scope)
    assert "completed" in output.lower()
    assert svc.journal.read() is None
    assert len(llm.calls) == before


def test_scheduled_check_blocks_on_different_chat_pending_without_alert_loop(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    svc = build("other-user")

    def scope():
        return (home, svc.repo_url, svc.branch, "other-user", False)

    assert scheduled.check(svc, resolve=scope) == {"wakeAgent": False}
    assert json.loads(build().tool({"action": "status"}))["pending_id"] == pid


def test_too_large_scheduled_review_cannot_execute_before_display_validation(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.integration import IntegrationError

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"

    def blocked(pending):
        raise IntegrationError("display overflow")

    monkeypatch.setattr(svc, "_output", blocked)
    before = svc._store().baseline()
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    assert svc._store().baseline() == before
    assert svc.journal.read() is None


def test_library_fixture_model_answer_does_not_resume_scheduled_work(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "pending"
    llm.ask = False
    calls = len(llm.calls)
    result = json.loads(build().tool({"action": "answer", "pending_id": pid, "answer": "accept"}))
    assert result["status"] == "error"
    assert len(llm.calls) == calls
    with svc.state.locked():
        pending = svc._load()["pending"]
    assert pending["status"] == "pending"
    assert pending["answers"] == []


def test_library_fixture_direct_scheduled_answer_rechecks_then_waits_for_apply(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "pending"
    llm.ask = False
    result = json.loads(build().command("answer " + pid + " Keep"))
    assert result["status"] == "ready"
    assert build().journal.read() is None
    result = json.loads(
        build().command(
            f"approve {pid} {result['revision']} --writers-paused", require_revision=True
        )
    )
    assert result["status"] == "completed"
    status = json.loads(build().tool({"action": "status"}))
    assert status["status"] == "scheduled-outcomes"
    assert any(event["kind"] == "completion" for event in status["scheduled_outcomes"])


def test_completed_pending_after_journal_cleanup_is_not_silently_stranded(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"

    def fail_finish(*args, **kwargs):
        raise OSError("simulated interruption")

    monkeypatch.setattr(svc, "_finish", fail_finish)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    assert svc.journal.read() is None
    fresh = build()
    with fresh.state.locked():
        assert fresh._load()["pending"]["status"] == "completed"
    before = len(llm.calls)
    assert "completed" in scheduled.script_output(fresh, resolve=scope).lower()
    status = json.loads(build().tool({"action": "status"}))
    assert status["status"] == "scheduled-outcomes"
    assert any(event["kind"] == "completion" for event in status["scheduled_outcomes"])
    assert len(llm.calls) == before


def test_cron_wrapper_imports_directory_plugin_in_fresh_python(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    home = tmp_path / "profile"
    plugin = home / "plugins/profile-sync"
    shutil.copytree(
        root / "src/hermes_agent_sync",
        plugin / "src/hermes_agent_sync",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (plugin / "plugin.yaml").write_bytes((root / "plugin.yaml").read_bytes())
    scripts = home / "scripts"
    scripts.mkdir()
    script = scripts / "profile-sync-cron.py"
    script.write_bytes((root / "scripts/profile-sync-cron.py").read_bytes())
    isolated = tmp_path / "plain-python"
    subprocess.run([sys.executable, "-m", "venv", str(isolated)], check=True, timeout=30)
    python = isolated / "bin/python"
    result = subprocess.run(
        [str(python), "-I", str(script), "unexpected"],
        cwd=tmp_path,
        env={**os.environ, "HERMES_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2, result.stderr
    assert "takes no arguments" in result.stderr


def test_library_fixture_scheduled_question_offers_exact_bot_chat_command(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    result = review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "pending"
    assert "Bot Chat" in result["next"]
    assert f"/profile-sync answer {pid} {result['revision']} TEXT" in result["next"]
    assert "does not approve file writes or deletions" in result["next"]
    assert "plain-text reply continuation remains blocked" in result["next"]


def test_scheduled_review_tool_wrong_profile_never_applies(service, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    other = tmp_path / "another-profile"
    other.mkdir()
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.current_scheduled_review_identity",
        lambda: SimpleNamespace(profile_home=other, principal="fixture-user"),
    )
    calls = len(llm.calls)
    assert (
        json.loads(build().tool({"action": "scheduled-review", "pending_id": pid}))["status"]
        == "error"
    )
    assert len(llm.calls) == calls
    assert svc.journal.read() is None


def test_tool_cannot_approve_or_sync_scheduled_without_native_review_permission(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.current_scheduled_review_identity",
        lambda: (_ for _ in ()).throw(ValueError("untrusted")),
    )
    calls = len(llm.calls)
    assert (
        json.loads(build().tool({"action": "scheduled-review", "pending_id": pid}))["status"]
        == "error"
    )
    assert json.loads(build().tool({"action": "approve", "pending_id": pid}))["status"] == "error"
    assert len(llm.calls) == calls
    assert svc.journal.read() is None


def test_wrapper_prefers_profile_directory_package_before_global_install(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    home = tmp_path / "profile"
    plugin = home / "plugins/profile-sync/src/hermes_agent_sync"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("")
    (plugin / "scheduled_worker.py").write_text(
        "def main(argv):\n    print('profile package')\n    return 0\n"
    )
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "hermes_constants.py").write_text(
        "import os\ndef get_hermes_home(): return os.environ['HERMES_HOME']\n"
    )
    script = home / "scripts/profile-sync-cron.py"
    script.parent.mkdir()
    script.write_bytes((root / "scripts/profile-sync-cron.py").read_bytes())
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(modules)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "profile package"


def test_scheduled_review_refuses_when_profile_sync_is_disabled(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import check

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    settings = {
        "data-repo-url": svc.repo_url,
        "data-repo-branch": svc.branch,
        "memory-guard-enabled": False,
    }
    svc.context.get_config = lambda key, default=None: settings.get(key, default)

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    identity = svc._identity()
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.current_scheduled_review_identity", lambda: identity
    )
    settings["data-repo-url"] = "https://other.example.invalid/repo.git"
    before = len(llm.calls)
    assert (
        json.loads(svc.tool({"action": "scheduled-review", "pending_id": pid}))["status"] == "error"
    )
    assert len(llm.calls) == before
    assert svc.journal.read() is None


def test_library_fixture_review_does_not_auto_apply(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    result = review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "ready"
    assert json.loads(build().tool({"action": "status"}))["pending_id"] == pid
    assert svc.journal.read() is None


def test_library_fixture_ordinary_chat_answer_cannot_auto_apply_without_human_provenance(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "pending"
    llm.ask = False
    result = json.loads(build().tool({"action": "answer", "pending_id": pid, "answer": "yes"}))
    assert result["status"] == "error"
    assert svc.journal.read() is None


def test_library_fixture_scheduled_review_uses_fresh_plugin_enabled_gate(service, monkeypatch):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, review

    build, home, llm, _ = service
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    called = []

    def deny():
        called.append(True)
        raise ValueError("disabled")

    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", deny)
    before = len(llm.calls)

    def gated_scope():
        from hermes_agent_sync.scheduled_policy import require_scheduled_plugin_enabled

        require_scheduled_plugin_enabled()
        return scope()

    with pytest.raises(ScheduledCheckError):
        review(svc, resolve=gated_scope, pending_id=pid)
    assert called
    assert len(llm.calls) == before
    assert svc.journal.read() is None


def test_library_fixture_scheduled_direct_answer_blocks_before_review_when_plugin_disabled(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    llm.ask = True
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "pending"

    def deny():
        raise ValueError("disabled")

    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", deny)
    llm.ask = False
    before = len(llm.calls)
    result = json.loads(build().command("answer " + pid + " keep"))
    assert result["status"] == "error"
    assert len(llm.calls) == before
    assert svc.journal.read() is None


def test_library_fixture_plugin_disabled_during_scheduled_review_discards_result(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import ScheduledCheckError, check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    state = {"enabled": True}

    def gate():
        if not state["enabled"]:
            raise ValueError("disabled")

    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", gate)
    complete = llm.complete

    def disable(**kwargs):
        result = complete(**kwargs)
        state["enabled"] = False
        return result

    monkeypatch.setattr(llm, "complete", disable)

    def gated_scope():
        from hermes_agent_sync.scheduled_policy import require_scheduled_plugin_enabled

        require_scheduled_plugin_enabled()
        return scope()

    with pytest.raises(ScheduledCheckError):
        review(svc, resolve=gated_scope, pending_id=pid)
    with svc.state.locked():
        pending = svc._load()["pending"]
    assert pending["status"] == "review-running"
    assert pending["review"] is None
    assert svc.journal.read() is None


def test_library_fixture_scheduled_answer_discards_review_when_disabled_during_inference(
    service, monkeypatch
):
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "pending"
    llm.ask = False
    enabled = [True]

    def gate():
        if not enabled[0]:
            raise ValueError("disabled")

    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", gate)
    original = llm.complete

    def change(**kwargs):
        result = original(**kwargs)
        enabled[0] = False
        return result

    monkeypatch.setattr(llm, "complete", change)
    assert json.loads(build().command("answer " + pid + " keep"))["status"] == "error"
    with svc.state.locked():
        pending = svc._load()["pending"]
    assert pending["status"] != "ready"
    assert svc.journal.read() is None


def test_completed_scheduled_outcome_survives_finish_and_restart(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    result = scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    fresh = build()
    with fresh.state.locked():
        state = fresh._load()
    assert state["pending"] is None
    events = state["scheduled_outcomes"]
    assert len(events) == 1
    assert events[0]["kind"] == "completion"
    assert events[0]["pending_id"] == pid
    assert events[0]["payload"] == result
    assert events[0]["delivery"] == "uncertain"
    before = len(llm.calls)
    assert scheduled.script_output(build(), resolve=scope) == ""
    assert len(llm.calls) == before


def test_question_outcome_is_durable_and_repeated_review_does_not_duplicate(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled question")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    result = scheduled.review(svc, resolve=scope, pending_id=pid)
    calls = len(llm.calls)
    fresh = build()
    with fresh.state.locked():
        events = fresh._load()["scheduled_outcomes"]
    assert len(events) == 1
    assert events[0]["kind"] == "question"
    assert events[0]["pending_id"] == pid
    assert events[0]["payload"] == result
    assert events[0]["delivery"] == "uncertain"
    assert scheduled.review(build(), resolve=scope, pending_id=pid) == result
    with fresh.state.locked():
        assert fresh._load()["scheduled_outcomes"] == events
    assert len(llm.calls) == calls


def test_outcome_receipts_bind_attempts_and_retry_only_definitive_failure(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    event_id, first = event["id"], event["attempt_id"]
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            build(), resolve=scope, outcome_id=event_id, expected_attempt_id=first
        )
    scheduled.record_outcome_delivery(
        build(), resolve=scope, outcome_id=event_id, attempt_id=first, outcome="failed"
    )
    retry = scheduled.retry_outcome(
        build(), resolve=scope, outcome_id=event_id, expected_attempt_id=first
    )
    assert retry["delivery"] == "uncertain"
    assert retry["attempt_id"] != first
    assert scheduled.outcomes(build(), resolve=scope) == [retry]
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.record_outcome_delivery(
            build(), resolve=scope, outcome_id=event_id, attempt_id=first, outcome="delivered"
        )
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event_id,
        attempt_id=retry["attempt_id"],
        outcome="delivered",
    )
    assert scheduled.outcomes(build(), resolve=scope)[0]["delivery"] == "delivered"
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            build(), resolve=scope, outcome_id=event_id, expected_attempt_id=first
        )


def test_failed_question_retry_rejects_changed_profile_without_delivering(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"first edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event["id"],
        attempt_id=event["attempt_id"],
        outcome="failed",
    )
    (home / "SOUL.md").write_bytes(b"newer edit")
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            build(), resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
        )
    assert scheduled.outcomes(build(), resolve=scope)[0]["delivery"] == "failed"
    assert (home / "SOUL.md").read_bytes() == b"newer edit"


def test_duplicate_identical_outcome_receipt_is_idempotent_after_restart(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    scheduled.review(svc, resolve=scope, pending_id=pid)
    scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    kwargs = dict(resolve=scope, outcome_id=event["id"], attempt_id=event["attempt_id"])
    scheduled.record_outcome_delivery(build(), outcome="delivered", **kwargs)
    scheduled.record_outcome_delivery(build(), outcome="delivered", **kwargs)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.record_outcome_delivery(build(), outcome="failed", **kwargs)
    assert scheduled.outcomes(build(), resolve=scope)[0]["delivery"] == "delivered"


def test_completion_outcome_is_recovered_after_marker_save_fails(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    scheduled.review(svc, resolve=scope, pending_id=pid)
    original = svc._save

    def interrupt(state):
        if state["pending"] and state["pending"].get("status") == "completed":
            raise OSError("completion write interrupted")
        return original(state)

    monkeypatch.setattr(svc, "_save", interrupt)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    assert svc.journal.read()["stage"] == "acknowledged"
    assert scheduled.outcomes(build(), resolve=scope) == []
    result = scheduled.recover(build(), resolve=scope, pending_id=pid)
    events = scheduled.outcomes(build(), resolve=scope)
    assert len(events) == 1
    assert events[0]["payload"] == result
    assert events[0]["delivery"] == "uncertain"
    assert build().journal.read() is None


def test_old_question_retry_is_denied_after_direct_answer(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event["id"],
        attempt_id=event["attempt_id"],
        outcome="failed",
    )
    llm.ask = False
    result = json.loads(build().command("answer " + pid + " keep"))
    assert result["status"] in {"ready", "completed"}
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            build(), resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
        )
    assert scheduled.outcomes(build(), resolve=scope)[0]["delivery"] == "failed"


def test_outcomes_are_hidden_from_other_principals_and_recheck_policy(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    other = build("other-user")

    def other_scope():
        return (home, other.repo_url, other.branch, "other-user", False)

    assert scheduled.outcomes(other, resolve=other_scope) == []
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.record_outcome_delivery(
            other,
            resolve=other_scope,
            outcome_id=event["id"],
            attempt_id=event["attempt_id"],
            outcome="delivered",
        )

    def changed_scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", True)

    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.outcomes(build(), resolve=changed_scope)
    assert scheduled.outcomes(build(), resolve=scope)[0]["delivery"] == "uncertain"


def test_retry_refuses_forged_question_binding_before_fetch(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event["id"],
        attempt_id=event["attempt_id"],
        outcome="failed",
    )
    with svc.state.locked():
        state = svc._load()
        state["scheduled_outcomes"][0]["payload"]["questions"][0]["question"] = "Forged"
        svc._save(state)
    calls = []
    monkeypatch.setattr(svc, "_fresh", lambda *args: calls.append(True))
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            svc, resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
        )
    assert calls == []


def test_question_retry_after_proven_failure_is_claimed_once(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event["id"],
        attempt_id=event["attempt_id"],
        outcome="failed",
    )
    calls = len(llm.calls)
    retry = scheduled.retry_outcome(
        build(), resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
    )
    assert retry["payload"] == event["payload"]
    assert retry["attempt_id"] != event["attempt_id"]
    assert retry["delivery"] == "uncertain"
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            build(), resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
        )
    assert scheduled.script_output(build(), resolve=scope) == ""
    assert len(llm.calls) == calls


def test_completed_pending_reconciliation_rejects_changed_settings(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    scheduled.review(svc, resolve=scope, pending_id=pid)
    monkeypatch.setattr(svc, "_finish", lambda *args: (_ for _ in ()).throw(OSError()))
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    with svc.state.locked():
        state = svc._load()
        state["pending"]["scheduled_settings"]["memory-guard-enabled"] = True
        svc._save(state)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.check(build(), resolve=scope)
    with svc.state.locked():
        assert svc._load()["pending"]["id"] == pid


def test_scheduled_outcome_status_is_visible_without_claiming_delivery(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    status = scheduled.outcome_status(build(), resolve=scope, pending_id=pid)
    assert status["pending_id"] == pid
    assert status["outcomes"][0]["kind"] == "question"
    assert status["outcomes"][0]["payload"]["questions"][0]["question"] == "Keep this change?"
    assert status["outcomes"][0]["delivery"] == "uncertain"
    assert scheduled.script_output(build(), resolve=scope) == ""
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.outcome_status(build(), resolve=scope, pending_id="unknown")


def test_scheduled_review_result_remains_visible_through_existing_status(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    question = scheduled.review(svc, resolve=scope, pending_id=pid)
    visible = json.loads(build().tool({"action": "status"}))
    assert visible["pending_id"] == pid
    assert visible["questions"] == question["questions"]
    assert visible["delivery"] == "uncertain"
    assert scheduled.script_output(build(), resolve=scope) == ""


def test_repeated_scheduled_review_marks_changed_inputs_stale(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"first edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "pending"
    calls = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"newer edit")
    assert scheduled.review(build(), resolve=scope, pending_id=pid)["status"] == "stale"
    assert len(llm.calls) == calls
    assert scheduled.script_output(build(), resolve=scope) == ""


def test_full_outcome_ledger_blocks_new_work_without_losing_receipts(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    scheduled.review(svc, resolve=scope, pending_id=pid)
    scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    original = scheduled.outcomes(build(), resolve=scope)
    assert len(original) == 1 and original[0]["delivery"] == "uncertain"
    monkeypatch.setattr(scheduled, "MAX_SCHEDULED_OUTCOMES", 2, raising=False)
    (home / "SOUL.md").write_bytes(b"second edit")
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.check(build(), resolve=scope)
    assert scheduled.outcomes(build(), resolve=scope) == original
    with svc.state.locked():
        assert svc._load()["pending"] is None


def test_delayed_retry_request_cannot_claim_a_new_failed_attempt(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    (home / "SOUL.md").write_bytes(b"edit")
    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    scheduled.review(svc, resolve=scope, pending_id=pid)
    scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    event = scheduled.outcomes(build(), resolve=scope)[0]
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event["id"],
        attempt_id=event["attempt_id"],
        outcome="failed",
    )
    retry = scheduled.retry_outcome(
        build(), resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
    )
    scheduled.record_outcome_delivery(
        build(),
        resolve=scope,
        outcome_id=event["id"],
        attempt_id=retry["attempt_id"],
        outcome="failed",
    )
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(
            build(), resolve=scope, outcome_id=event["id"], expected_attempt_id=event["attempt_id"]
        )
    assert scheduled.outcomes(build(), resolve=scope)[0]["attempt_id"] == retry["attempt_id"]
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.retry_outcome(build(), resolve=scope, outcome_id=event["id"])


def test_outcome_status_marks_question_inactive_after_inputs_change(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"first edit")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    scheduled.review(svc, resolve=scope, pending_id=pid)
    assert (
        scheduled.outcome_status(build(), resolve=scope, pending_id=pid)["outcomes"][0]["current"]
        is True
    )
    (home / "SOUL.md").write_bytes(b"newer edit")
    question = scheduled.outcome_status(build(), resolve=scope, pending_id=pid)["outcomes"][0]
    assert question["current"] is False
    assert question["delivery"] == "uncertain"


def test_completed_outcome_status_survives_restart_without_delivery_claim(service):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    (home / "SOUL.md").write_bytes(b"edit")
    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    scheduled.review(svc, resolve=scope, pending_id=pid)
    result = scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    status = scheduled.outcome_status(build(), resolve=scope, pending_id=pid)
    assert status["outcomes"][0]["payload"] == result
    assert status["outcomes"][0]["delivery"] == "uncertain"
    assert scheduled.script_output(build(), resolve=scope) == ""


def test_question_commit_failure_never_exposes_undurable_outcome(service, monkeypatch):
    from hermes_agent_sync import scheduled_check as scheduled

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    (home / "SOUL.md").write_bytes(b"edit")
    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    save = svc._save

    def interrupt(state):
        if state.get("scheduled_outcomes"):
            raise OSError("question ledger write failed")
        return save(state)

    monkeypatch.setattr(svc, "_save", interrupt)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.review(svc, resolve=scope, pending_id=pid)
    assert scheduled.outcomes(build(), resolve=scope) == []
    fresh = build()
    with fresh.state.locked():
        pending = fresh._load()["pending"]
    assert pending["status"] == "review-running"
    assert pending["review"] is None
    assert scheduled.script_output(build(), resolve=scope) == ""
