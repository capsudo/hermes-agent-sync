"""Offline native-cron precheck and admission regressions."""

import json

import pytest
from test_integration import service as service_fixture

service = service_fixture


@pytest.fixture(autouse=True)
def enabled_scheduled_policy(monkeypatch):
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )


def _approved(service):
    build, home, llm, _ = service
    pending = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pending))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pending + " --writers-paused"))["status"]
        == "completed"
    )
    svc = build()

    def resolve():
        return home, svc.repo_url, svc.branch, "fixture-user", False

    return svc, home, llm, resolve


def test_gate_checks_for_changes_without_creating_pending_or_calling_model(service):
    from hermes_agent_sync import cron_admission

    svc, home, llm, resolve = _approved(service)
    calls = len(llm.calls)
    assert cron_admission.precheck(svc, resolve=resolve) == {"wakeAgent": False}
    (home / "SOUL.md").write_bytes(b"changed")
    assert cron_admission.precheck(svc, resolve=resolve) == {"wakeAgent": True}
    with svc.state.locked():
        assert svc._load()["pending"] is None
    assert len(llm.calls) == calls


def test_precheck_does_not_silence_stale_pending_policy(service, monkeypatch):
    from hermes_agent_sync import cron_admission, scheduled_check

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

    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    (home / "SOUL.md").write_bytes(b"changed")
    scheduled_check.check(svc, resolve=scope)
    with svc.state.locked():
        state = svc._load()
        state["pending"]["scheduled_settings"]["memory-guard-enabled"] = 0
        svc._save(state)
    with pytest.raises(ValueError):
        cron_admission.precheck(svc, resolve=scope)


def test_scheduled_execution_is_blocked_without_host_lifetime_authority(service, monkeypatch):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"pending change")
    calls = []
    before = len(llm.calls)
    for name in ("check", "review", "execute_ready"):
        monkeypatch.setattr(
            scheduled_check,
            name,
            lambda *args, _name=name, **kwargs: calls.append(_name),
        )
    runner = getattr(cron_admission, "run_scheduled_occurrence", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="host lifetime"):
        runner(object(), svc, resolve=resolve)
    assert calls == []
    assert len(llm.calls) == before
    with svc.state.locked():
        assert svc._load()["pending"] is None
    assert (home / "SOUL.md").read_bytes() == b"pending change"


def test_native_script_gate_is_read_only_and_wakes_scheduled_agent(service, monkeypatch, capsys):
    from hermes_agent_sync import scheduled_check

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

    monkeypatch.setattr(scheduled_check, "native_service", lambda: (svc, scope))
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    before = len(llm.calls)
    assert scheduled_check.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {"wakeAgent": False}
    (home / "SOUL.md").write_bytes(b"changed in fixture")
    assert scheduled_check.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {"wakeAgent": True}
    with svc.state.locked():
        assert svc._load()["pending"] is None
    assert len(llm.calls) == before


def test_precheck_does_not_silence_corrupt_owning_pending_record(service):
    from hermes_agent_sync import cron_admission

    svc, _, _, resolve = _approved(service)
    with svc.state.locked():
        state = svc._load()
        state["pending"] = {
            "principal": "fixture-user",
            "scheduled_settings": {"memory-guard-enabled": False},
        }
        svc._save(state)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)


def test_precheck_does_not_silence_corrupt_pending_record_without_principal(service):
    from hermes_agent_sync import cron_admission

    svc, _, _, resolve = _approved(service)
    with svc.state.locked():
        state = svc._load()
        state["pending"] = {"status": "pending"}
        svc._save(state)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)


def test_precheck_checks_pin_targets_against_exact_saved_commits(service):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, _, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    with svc.state.locked():
        state = svc._load()
        state["pending"]["prepared"]["baseline_commit"] = None
        svc._save(state)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    assert pid


def test_equal_inputs_with_advanced_remote_are_silently_acknowledged(service, git_run):
    from hermes_agent_sync import cron_admission

    svc, _, llm, resolve = _approved(service)
    left = service[3]
    previous = svc._store().baseline()
    git_run(left, "commit", "--allow-empty", "-m", "fixture remote advance")
    git_run(left, "push", "origin", "master")
    remote = git_run(left, "rev-parse", "HEAD")
    before = len(llm.calls)
    assert cron_admission.precheck(svc, resolve=resolve) == {"wakeAgent": False}
    assert svc._store().baseline() != previous
    assert svc._store().baseline().commit == remote
    assert len(llm.calls) == before


def test_precheck_acknowledgement_stops_if_local_input_changes(service, git_run, monkeypatch):
    from hermes_agent_sync import comparison, cron_admission

    svc, home, _, resolve = _approved(service)
    left = service[3]
    previous = svc._store().baseline()
    git_run(left, "commit", "--allow-empty", "-m", "fixture remote advance")
    git_run(left, "push", "origin", "master")
    original = comparison.prepare_comparison

    def change_after_snapshot(*args, **kwargs):
        prepared = original(*args, **kwargs)
        (home / "SOUL.md").write_bytes(b"late fixture edit")
        return prepared

    monkeypatch.setattr(comparison, "prepare_comparison", change_after_snapshot)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    assert svc._store().baseline() == previous
    assert (home / "SOUL.md").read_bytes() == b"late fixture edit"


def test_precheck_acknowledgement_stops_if_plugin_is_disabled(service, git_run, monkeypatch):
    from hermes_agent_sync import comparison, cron_admission, scheduled_policy

    svc, _, _, resolve = _approved(service)
    left = service[3]
    previous = svc._store().baseline()
    git_run(left, "commit", "--allow-empty", "-m", "fixture remote advance")
    git_run(left, "push", "origin", "master")
    original = comparison.prepare_comparison
    enabled = True

    def require_enabled():
        if not enabled:
            raise ValueError("disabled")

    def disable_after_snapshot(*args, **kwargs):
        nonlocal enabled
        prepared = original(*args, **kwargs)
        enabled = False
        return prepared

    monkeypatch.setattr(comparison, "prepare_comparison", disable_after_snapshot)
    monkeypatch.setattr(scheduled_policy, "require_scheduled_plugin_enabled", require_enabled)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    assert svc._store().baseline() == previous


def test_legacy_script_output_does_not_instruct_bot_chat_to_review(service):
    from hermes_agent_sync import scheduled_check

    svc, home, llm, resolve = _approved(service)
    before = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"private changed instructions")
    output = scheduled_check.script_output(svc, resolve=resolve)
    assert "scheduled-review" not in output
    assert "review the saved" not in output.lower()
    assert "private changed instructions" not in output
    assert len(llm.calls) == before


def test_precheck_refuses_completed_unreconciled_work_instead_of_silencing(service):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, _, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "ready"
    # Simulate a completed transaction whose final pending-state cleanup crashed.
    original_finish = svc._finish
    svc._finish = lambda *args, **kwargs: (_ for _ in ()).throw(OSError("fixture crash"))
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.execute_ready(svc, resolve=resolve, pending_id=pid)
    svc._finish = original_finish
    with svc.state.locked():
        assert svc._load()["pending"]["status"] == "completed"
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)


@pytest.mark.parametrize("status", ["reviewing", "review-running", "ready", "stale", "unknown"])
def test_precheck_does_not_suppress_unresolved_nonquestion_work(service, status):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    with svc.state.locked():
        state = svc._load()
        state["pending"]["status"] = status
        svc._save(state)
    before = len(llm.calls)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    with svc.state.locked():
        assert svc._load()["pending"]["id"] == pid
    assert len(llm.calls) == before


def test_precheck_silences_unchanged_pending_question(service):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    before = len(llm.calls)
    assert cron_admission.precheck(svc, resolve=resolve) == {"wakeAgent": False}
    assert len(llm.calls) == before


def test_precheck_does_not_suppress_question_after_selected_files_change(service):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    before = len(llm.calls)
    (home / "SOUL.md").write_bytes(b"different edit after question")
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    with svc.state.locked():
        assert svc._load()["pending"]["id"] == pid
    assert len(llm.calls) == before


def test_precheck_does_not_suppress_question_after_remote_revision_changes(service, git_run):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    left = service[3]
    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    git_run(left, "commit", "--allow-empty", "-m", "fixture remote advance")
    git_run(left, "push", "origin", "master")
    before = len(llm.calls)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    assert len(llm.calls) == before
    with svc.state.locked():
        assert svc._load()["pending"]["id"] == pid


def test_precheck_does_not_suppress_corrupted_pending_review(service):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    with svc.state.locked():
        state = svc._load()
        state["pending"]["review"] = {"corrupt": True}
        svc._save(state)
    before = len(llm.calls)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    assert len(llm.calls) == before


def test_scheduled_check_does_not_silence_malformed_pending_without_owner(service):
    from hermes_agent_sync import scheduled_check

    svc, _, _, resolve = _approved(service)
    with svc.state.locked():
        state = svc._load()
        state["pending"] = {"status": "pending"}
        svc._save(state)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.check(svc, resolve=resolve)


def test_scheduled_check_does_not_silence_scheduled_pending_when_inputs_changed(service):
    from hermes_agent_sync import scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    (home / "SOUL.md").write_bytes(b"new edit")
    before = len(llm.calls)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.check(svc, resolve=resolve)
    assert len(llm.calls) == before


def test_precheck_does_not_silence_scheduled_pending_with_missing_review(service):
    from hermes_agent_sync import cron_admission, scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    with svc.state.locked():
        state = svc._load()
        state["pending"]["review"] = None
        svc._save(state)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.check(svc, resolve=resolve)


def test_scheduled_review_revalidates_plugin_enablement_before_persisting_result(
    service, monkeypatch
):
    from hermes_agent_sync import scheduled_check, scheduled_policy

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    enabled = True
    calls = []
    original = llm.complete

    def require_enabled():
        calls.append(enabled)
        if not enabled:
            raise ValueError("profile-sync disabled")

    def disable_during_model(*args, **kwargs):
        nonlocal enabled
        result = original(*args, **kwargs)
        enabled = False
        return result

    monkeypatch.setattr(scheduled_policy, "require_scheduled_plugin_enabled", require_enabled)
    monkeypatch.setattr(llm, "complete", disable_during_model)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert calls
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["status"] == "review-running"
        assert pending["review"] is None


def test_scheduled_apply_rechecks_plugin_enabled_at_final_write(service, monkeypatch):
    from hermes_agent_sync import scheduled_check, scheduled_policy
    from hermes_agent_sync.execution import SyncExecutor

    svc, home, _, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "ready"
    enabled = True
    calls = []
    original = SyncExecutor._execute

    def require_enabled():
        calls.append(enabled)
        if not enabled:
            raise ValueError("profile-sync disabled")

    def disable_before_execute(self, *args, **kwargs):
        nonlocal enabled
        enabled = False
        return original(self, *args, **kwargs)

    monkeypatch.setattr(scheduled_policy, "require_scheduled_plugin_enabled", require_enabled)
    monkeypatch.setattr(SyncExecutor, "_execute", disable_before_execute)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.execute_ready(svc, resolve=resolve, pending_id=pid)
    assert calls and calls[-1] is False
    assert (home / "SOUL.md").read_bytes() == b"changed"


def test_scheduled_recovery_rechecks_plugin_enabled_before_journal_processing(service, monkeypatch):
    from hermes_agent_sync import scheduled_check, scheduled_policy
    from hermes_agent_sync.execution import SyncExecutor

    svc, home, _, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"scheduled local edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "ready"
    real_publish = SyncExecutor._publish
    monkeypatch.setattr(
        SyncExecutor, "_publish", lambda *args: (_ for _ in ()).throw(RuntimeError("crash"))
    )
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.execute_ready(svc, resolve=resolve, pending_id=pid)
    monkeypatch.setattr(SyncExecutor, "_publish", real_publish)
    calls = []

    def disabled():
        calls.append("checked")
        raise ValueError("disabled")

    monkeypatch.setattr(scheduled_policy, "require_scheduled_plugin_enabled", disabled)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.recover(svc, resolve=resolve, pending_id=pid)
    assert calls == ["checked"]
    assert svc.journal.read() is not None


def test_scheduled_apply_identifies_unavailable_skill_approval(service, git_run, monkeypatch):
    from hermes_agent_sync import scheduled_check

    build, home, _, left = service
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
        return home, svc.repo_url, svc.branch, "fixture-user", False

    pid = scheduled_check.check(svc, resolve=scope)["pending_id"]
    assert scheduled_check.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.validate_scheduled_skill_policy",
        lambda *args: (_ for _ in ()).throw(ValueError("approval required")),
    )
    result = scheduled_check.execute_ready(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "policy-blocked"
    assert "skill" in result["message"].lower()
    assert svc.journal.read() is None
    assert (home / "skills/example/SKILL.md").read_bytes() == b"local edit"


def test_scheduled_apply_reports_unavailable_memory_policy(service, git_run, monkeypatch):
    from hermes_agent_sync import scheduled_check

    build, home, _, left = service
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, memories/USER.md]\n"
    )
    memory = left / "memories/USER.md"
    memory.parent.mkdir(parents=True)
    memory.write_bytes(b"original")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture memory")
    git_run(left, "push", "origin", "master")

    class Guard:
        def bind_approval(self, *args, **kwargs):
            pass

        def validate(self, *args, **kwargs):
            pass

    monkeypatch.setattr("hermes_agent_sync.native_host.memory_guard", lambda *a, **kw: Guard())
    pid = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + pid))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    (home / "memories/USER.md").write_bytes(b"local preference")
    svc = build()

    def scope():
        return home, svc.repo_url, svc.branch, "fixture-user", False

    pid = scheduled_check.check(svc, resolve=scope)["pending_id"]
    assert scheduled_check.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.scheduled_memory_guard",
        lambda *args: (_ for _ in ()).throw(ValueError("approval required")),
    )
    result = scheduled_check.execute_ready(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "policy-blocked"
    assert "memory" in result["message"].lower()
    assert svc.journal.read() is None
    assert (home / "memories/USER.md").read_bytes() == b"local preference"


def test_scheduled_review_stops_retry_after_policy_revoked(service, monkeypatch):
    from types import SimpleNamespace

    from hermes_agent_sync import scheduled_check, scheduled_policy

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    enabled = True
    model_calls = []

    def require_enabled():
        if not enabled:
            raise ValueError("disabled")

    def invalid_then_disable(**kwargs):
        nonlocal enabled
        model_calls.append(kwargs)
        enabled = False
        return SimpleNamespace(text="invalid response")

    monkeypatch.setattr(scheduled_policy, "require_scheduled_plugin_enabled", require_enabled)
    monkeypatch.setattr(llm, "complete", invalid_then_disable)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert len(model_calls) == 1
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["status"] == "review-running"
        assert pending["review"] is None


def test_scheduled_review_rejects_revision_changed_during_model_wait(service, monkeypatch):
    from hermes_agent_sync import scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    original = llm.complete
    calls = []

    def change_answers(**kwargs):
        calls.append(kwargs)
        result = original(**kwargs)
        with svc.state.locked():
            state = svc._load()
            state["pending"]["answers"].append("new answer during model wait")
            svc._save(state)
        return result

    monkeypatch.setattr(llm, "complete", change_answers)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert len(calls) == 1
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["answers"] == ["new answer during model wait"]
        assert pending["status"] == "review-running"
        assert pending["review"] is None


@pytest.mark.parametrize("changed", ["answers", "local", "remote", "scope", "prepared"])
def test_scheduled_review_revalidates_scope_and_inputs_before_retry(
    service, git_run, monkeypatch, changed
):
    from types import SimpleNamespace

    from hermes_agent_sync import scheduled_check

    svc, home, llm, base_resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled_check.check(svc, resolve=base_resolve)["pending_id"]
    scope_changed = False
    calls = []

    def resolve():
        scope = base_resolve()
        return (*scope[:3], "different-user", scope[4]) if scope_changed else scope

    def invalid_then_change(**kwargs):
        nonlocal scope_changed
        calls.append(kwargs)
        if changed in {"answers", "prepared"}:
            with svc.state.locked():
                state = svc._load()
                if changed == "answers":
                    state["pending"]["answers"].append("new answer")
                else:
                    state["pending"]["prepared"]["baseline_commit"] = None
                svc._save(state)
        elif changed == "local":
            (home / "SOUL.md").write_bytes(b"second edit")
        elif changed == "remote":
            left = service[3]
            git_run(left, "commit", "--allow-empty", "-m", "remote during review")
            git_run(left, "push", "origin", "master")
        else:
            scope_changed = True
        return SimpleNamespace(text="invalid response")

    monkeypatch.setattr(llm, "complete", invalid_then_change)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert len(calls) == 1
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["status"] == "review-running"
        assert pending["review"] is None


def test_scheduled_review_rejects_inconsistent_saved_prepared_before_first_attempt(
    service, monkeypatch
):
    from hermes_agent_sync import scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    with svc.state.locked():
        state = svc._load()
        state["pending"]["prepared"]["skipped_paths"].append("tampered")
        svc._save(state)
    calls = []
    monkeypatch.setattr(llm, "complete", lambda **kw: calls.append(kw))
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert not calls


def test_scheduled_review_retries_invalid_response_when_scope_unchanged(service, monkeypatch):
    from types import SimpleNamespace

    from hermes_agent_sync import scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    original = llm.complete
    calls = []

    def invalid_once(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(text="invalid response")
        return original(**kwargs)

    monkeypatch.setattr(llm, "complete", invalid_once)
    result = scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert result["status"] == "ready"
    assert len(calls) == 2
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["status"] == "ready"
        assert pending["review"] is not None


@pytest.mark.parametrize("changed", ["local", "remote", "prepared"])
def test_scheduled_review_does_not_persist_result_if_inputs_change_during_model_wait(
    service, git_run, monkeypatch, changed
):
    from hermes_agent_sync import scheduled_check

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"first edit")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    original = llm.complete
    calls = []

    def valid_then_change(**kwargs):
        calls.append(kwargs)
        result = original(**kwargs)
        if changed == "local":
            (home / "SOUL.md").write_bytes(b"second edit")
        elif changed == "remote":
            left = service[3]
            git_run(left, "commit", "--allow-empty", "-m", "remote during review")
            git_run(left, "push", "origin", "master")
        else:
            with svc.state.locked():
                state = svc._load()
                state["pending"]["prepared"]["skipped_paths"].append("tampered")
                svc._save(state)
        return result

    monkeypatch.setattr(llm, "complete", valid_then_change)
    if changed == "prepared":
        with pytest.raises(scheduled_check.ScheduledCheckError):
            scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    else:
        assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "stale"
    assert len(calls) == 1
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["review"] is None
        assert pending["status"] == ("review-running" if changed == "prepared" else "stale")


def test_scheduled_review_rechecks_policy_after_post_model_input_refresh(service, monkeypatch):
    from hermes_agent_sync import scheduled_check, scheduled_policy

    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    enabled = True
    model_calls = []
    original_model = llm.complete
    original_fresh = svc._fresh

    def require_enabled():
        if not enabled:
            raise ValueError("disabled")

    def mark_model(**kwargs):
        model_calls.append(kwargs)
        return original_model(**kwargs)

    def revoke_during_fresh(*args):
        nonlocal enabled
        result = original_fresh(*args)
        if model_calls:
            enabled = False
        return result

    monkeypatch.setattr(scheduled_policy, "require_scheduled_plugin_enabled", require_enabled)
    monkeypatch.setattr(llm, "complete", mark_model)
    monkeypatch.setattr(svc, "_fresh", revoke_during_fresh)
    with pytest.raises(scheduled_check.ScheduledCheckError):
        scheduled_check.review(svc, resolve=resolve, pending_id=pid)
    assert len(model_calls) == 1
    with svc.state.locked():
        pending = svc._load()["pending"]
        assert pending["status"] == "review-running"
        assert pending["review"] is None
