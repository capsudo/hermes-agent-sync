"""Scheduled recovery authorization at real local-Git publication boundaries."""

import json

import pytest
from test_integration import service as service_fixture

service = service_fixture


@pytest.fixture(autouse=True)
def enabled_plugin(monkeypatch):
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )


def _interrupted_upload(service, monkeypatch):
    """Begin a synthetic unattended upload and stop before publication."""
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"new scheduled upload")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    original = SyncExecutor._publish

    def interrupt(self, record):
        raise RuntimeError("simulated interruption before push")

    monkeypatch.setattr(SyncExecutor, "_publish", interrupt)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    monkeypatch.setattr(SyncExecutor, "_publish", original)
    record = svc.journal.read()
    assert record["stage"] == "applied"
    assert record["publish_started"] is False
    assert record["result"] != record["fetched"]
    return svc, scope, pid, record


def test_recovery_does_not_promote_generic_consent(service, monkeypatch, git_run):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.git_store import GitStore

    svc, scope, pid, record = _interrupted_upload(service, monkeypatch)
    _, home, _, left = service
    publishes = []
    publish = GitStore.publish

    def observe_publish(self, *args, **kwargs):
        publishes.append(args)
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "publish", observe_publish)
    # A manually approved transaction can carry a scheduled pending ID and an
    # execution digest; neither is evidence of unattended publication authority.
    with svc.state.locked():
        state = svc._load()
        state["pending"].pop("scheduled_execution", None)
        svc._save(state)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(svc, resolve=scope, pending_id=pid)
    assert publishes == []
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["fetched"]
    assert svc.journal.read()["stage"] == "applied"
    assert (home / "SOUL.md").read_bytes() == b"new scheduled upload"


def test_recovery_rechecks_plugin_after_blocking_fetch_before_push(service, monkeypatch, git_run):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.git_store import GitStore

    svc, scope, pid, record = _interrupted_upload(service, monkeypatch)
    _, home, _, left = service
    baseline = svc._store().baseline()
    remote = git_run(left, "ls-remote", "origin", "refs/heads/master")
    assert remote.split()[0] == record["fetched"]
    enabled = True
    fetches = []
    publishes = []
    fetch, publish = GitStore.fetch, GitStore.publish

    def gate():
        if not enabled:
            raise ValueError("fixture disabled plugin")

    def fetch_then_revoke(self):
        nonlocal enabled
        result = fetch(self)
        fetches.append(result)
        # First fetch checks result ancestry, second is recovery's fresh preflight.
        if len(fetches) == 2:
            enabled = False
        return result

    def observe_publish(self, *args, **kwargs):
        publishes.append(args)
        return publish(self, *args, **kwargs)

    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", gate)
    monkeypatch.setattr(GitStore, "fetch", fetch_then_revoke)
    monkeypatch.setattr(GitStore, "publish", observe_publish)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(svc, resolve=scope, pending_id=pid)
    assert len(fetches) == 2 and enabled is False
    assert publishes == []
    assert git_run(left, "ls-remote", "origin", "refs/heads/master") == remote
    assert svc._store().baseline() == baseline
    assert svc.journal.read()["stage"] == "applied"
    assert (home / "SOUL.md").read_bytes() == b"new scheduled upload"

    enabled = True
    result = scheduled.recover(service[0](), resolve=scope, pending_id=pid)
    assert result == {"status": "completed", "commit": record["result"]}
    assert len(publishes) == 1
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["result"]
    assert svc._store().baseline().commit == record["result"]
    assert svc.journal.read() is None


@pytest.mark.parametrize("kind", ["skill", "memory"])
def test_recovery_rechecks_native_policy_after_fetch_before_push(
    service, monkeypatch, git_run, kind
):
    from types import SimpleNamespace

    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor
    from hermes_agent_sync.git_store import GitStore

    build, home, _, left = service
    path = "skills/example/SKILL.md" if kind == "skill" else "memories/USER.md"
    (left / "sync.yaml").write_text(
        f"version: 1\nskip-symlinks: true\ninclude: [SOUL.md, {path}]\n"
    )
    local_source = left / path
    local_source.parent.mkdir(parents=True)
    local_source.write_bytes(b"original")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "fixture policy target")
    git_run(left, "push", "origin", "master")
    policy = {"allow": True}
    checks = []

    class Guard:
        policy = SimpleNamespace(policy_digest="synthetic-off")

        def bind_approval(self, *args, **kwargs):
            return None

        def validate(self, path, before, after, **kwargs):
            checks.append((path, policy["allow"]))
            if not policy["allow"]:
                raise ValueError("native memory policy revoked")

    guard = Guard()
    monkeypatch.setattr("hermes_agent_sync.native_host.memory_guard", lambda *a, **k: guard)
    monkeypatch.setattr("hermes_agent_sync.native_host.validate_skill_policy", lambda *a, **k: None)
    monkeypatch.setattr(
        "hermes_agent_sync.native_host.scheduled_memory_guard", lambda *a, **k: guard
    )

    def skill_policy(home):
        checks.append((path, policy["allow"]))
        if not policy["allow"]:
            raise ValueError("native skill policy revoked")

    monkeypatch.setattr(
        "hermes_agent_sync.native_host.validate_scheduled_skill_policy", skill_policy
    )
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / path).write_bytes(b"local upload")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    publish_runner = SyncExecutor._publish
    monkeypatch.setattr(
        SyncExecutor, "_publish", lambda *args: (_ for _ in ()).throw(RuntimeError())
    )
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.execute_ready(svc, resolve=scope, pending_id=pid)
    monkeypatch.setattr(SyncExecutor, "_publish", publish_runner)
    record = svc.journal.read()
    assert record["stage"] == "applied" and record["result"] != record["fetched"]
    fetch, publish = GitStore.fetch, GitStore.publish
    fetches, publishes = [], []

    def fetch_then_revoke(self):
        result = fetch(self)
        fetches.append(result)
        if len(fetches) == 2:
            policy["allow"] = False
        return result

    def observe_publish(self, *args, **kwargs):
        publishes.append(args)
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "fetch", fetch_then_revoke)
    monkeypatch.setattr(GitStore, "publish", observe_publish)
    checks.clear()
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(svc, resolve=scope, pending_id=pid)
    assert len(fetches) == 2 and not policy["allow"]
    assert (path, False) in checks
    assert publishes == []
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["fetched"]
    assert svc.journal.read()["stage"] == "applied"
    policy["allow"] = True
    result = scheduled.recover(build(), resolve=scope, pending_id=pid)
    assert result["commit"] == record["result"] and result["status"] == "completed"
    assert len(publishes) == 1


def test_recovery_of_published_result_never_republishes_or_overwrites_new_edit(
    service, monkeypatch, git_run
):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.git_store import GitStore

    svc, scope, pid, record = _interrupted_upload(service, monkeypatch)
    build, home, _, left = service
    store = svc._store()
    store.publish(record["result"], expected_remote=record["fetched"])
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["result"]
    (home / "SOUL.md").write_bytes(b"newer local edit")
    # Simulate a pre-marker or manual transaction with generic consent only.
    with svc.state.locked():
        state = svc._load()
        state["pending"].pop("scheduled_execution", None)
        svc._save(state)
    calls = []

    def no_republish(self, *args, **kwargs):
        calls.append(args)
        raise AssertionError("published result was pushed again")

    monkeypatch.setattr(GitStore, "publish", no_republish)
    baseline = svc._store().baseline()
    # Without the transaction marker, even acknowledgement requires separate
    # authority. Keep the exact-result journal for a verified recovery.
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(build(), resolve=scope, pending_id=pid)
    assert calls == []
    assert (home / "SOUL.md").read_bytes() == b"newer local edit"
    assert svc._store().baseline() == baseline
    assert svc.journal.read() is not None


def test_recovery_rechecks_destination_after_fetch(service, monkeypatch, git_run):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.git_store import GitStore

    svc, scope, pid, record = _interrupted_upload(service, monkeypatch)
    _, _, _, left = service
    current = list(scope())
    fetch, publish = GitStore.fetch, GitStore.publish
    fetches, publishes = [], []

    def fetch_then_revoke(self):
        result = fetch(self)
        fetches.append(result)
        if len(fetches) == 2:
            current[1] = "fixture://different-destination"
        return result

    def observe_publish(self, *args, **kwargs):
        publishes.append(args)
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "fetch", fetch_then_revoke)
    monkeypatch.setattr(GitStore, "publish", observe_publish)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(svc, resolve=lambda: tuple(current), pending_id=pid)
    assert len(fetches) == 2 and current[1] == "fixture://different-destination"
    assert publishes == []
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["fetched"]
    assert svc.journal.read()["stage"] == "applied"


def test_manual_approval_interrupted_before_push_is_not_scheduled_authority(
    service, monkeypatch, git_run
):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.execution import SyncExecutor
    from hermes_agent_sync.git_store import GitStore

    build, home, _, left = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"manual upload")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled.check(svc, resolve=scope)["pending_id"]
    assert scheduled.review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    original = SyncExecutor._publish

    def interrupt(self, record):
        raise RuntimeError("interrupted manual publication")

    monkeypatch.setattr(SyncExecutor, "_publish", interrupt)
    response = json.loads(build().command("approve " + pid + " --writers-paused"))
    assert response["status"] == "error"
    monkeypatch.setattr(SyncExecutor, "_publish", original)
    record = svc.journal.read()
    assert record["stage"] == "applied" and record["result"] != record["fetched"]
    with svc.state.locked():
        pending = svc._load()["pending"]
    assert pending["execution_identity"] == record["identity"]
    assert "scheduled_execution" not in pending
    calls = []
    publish = GitStore.publish

    def observe(self, *args, **kwargs):
        calls.append(args)
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "publish", observe)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(build(), resolve=scope, pending_id=pid)
    assert calls == []
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["fetched"]
    assert svc.journal.read()["stage"] == "applied"


def test_recovery_rechecks_policy_after_push_intent_is_durable(service, monkeypatch, git_run):
    from hermes_agent_sync import scheduled_check as scheduled
    from hermes_agent_sync.git_store import GitStore
    from hermes_agent_sync.safe_io import JournalStore

    svc, scope, pid, record = _interrupted_upload(service, monkeypatch)
    _, _, _, left = service
    allowed = True
    writes, publishes = [], []
    write, publish = JournalStore.write, GitStore.publish

    def gate():
        if not allowed:
            raise ValueError("fixture authorization revoked")

    def persist_then_revoke(self, saved):
        nonlocal allowed
        write(self, saved)
        if self.path == svc.journal.path and saved.get("stage") == "pushing":
            writes.append(saved["stage"])
            allowed = False

    def observe_publish(self, *args, **kwargs):
        publishes.append(args)
        return publish(self, *args, **kwargs)

    monkeypatch.setattr("hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", gate)
    monkeypatch.setattr(JournalStore, "write", persist_then_revoke)
    monkeypatch.setattr(GitStore, "publish", observe_publish)
    with pytest.raises(scheduled.ScheduledCheckError):
        scheduled.recover(svc, resolve=scope, pending_id=pid)
    assert writes == ["pushing"] and allowed is False
    assert publishes == []
    saved = svc.journal.read()
    assert saved["stage"] == "applied" and saved["publish_started"] is False
    assert git_run(left, "ls-remote", "origin", "refs/heads/master").split()[0] == record["fetched"]
