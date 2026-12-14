"""Point-in-time policy checks around real disposable Git publication."""

import pytest
from test_execution_integration import prepare, run, setup

from hermes_agent_sync.execution import ExecutionError, SyncExecutor
from hermes_agent_sync.safe_io import JournalStore


def test_revocation_during_publish_fetch_blocks_real_push(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, _, rules = setup(tmp_path, git_repositories, git_run)
    inputs, review, identity = prepare(runner, profile, rules)
    baseline = runner.store.baseline()
    fetch = runner.store.fetch
    git = runner.store._git
    revoked = False
    push_calls, checks, completed = [], [], []

    def fetch_and_revoke():
        nonlocal revoked
        tip = fetch()
        record = runner.journal.read()
        if record and record["stage"] == "pushing":
            revoked = True
        return tip

    def observe_git(*args, **kwargs):
        if args and args[0] == "push":
            push_calls.append(args)
        return git(*args, **kwargs)

    def authority():
        checks.append(revoked)
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    runner.on_completed = completed.append
    monkeypatch.setattr(runner.store, "fetch", fetch_and_revoke)
    monkeypatch.setattr(runner.store, "_git", observe_git)
    error = None
    try:
        run(runner, inputs, review, identity, rules)
    except ExecutionError as exc:
        error = exc
    assert revoked and push_calls == []
    assert isinstance(error, ExecutionError)
    assert checks[-1] is True
    assert completed == []
    assert (
        git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
        == inputs.fetched_commit
    )
    assert runner.store.baseline() == baseline
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "applied" and record["publish_started"] is False

    monkeypatch.setattr(runner.store, "fetch", fetch)
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=lambda: None,
    )
    result = fresh.recover(
        action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "completed" and result.commit == record["result"]
    assert len(push_calls) == 1
    assert runner.store.baseline().commit == result.commit


@pytest.mark.parametrize("revoke_at", ["before_ancestry", "during_ancestry"])
def test_revoked_noop_never_acknowledges_or_completes(
    tmp_path, git_repositories, git_run, monkeypatch, revoke_at
):
    runner, profile, _, rules = setup(
        tmp_path, git_repositories, git_run, local=b"same", remote=b"same"
    )
    inputs, review, identity = prepare(runner, profile, rules)
    assert review.status == "no-op"
    baseline = runner.store.baseline()
    journal_write = runner.journal.write
    is_published = runner.store.is_published
    acknowledge = runner.store.acknowledge
    revoked = False
    ancestry_calls, acknowledgements, completed = [], [], []

    def save(record):
        nonlocal revoked
        journal_write(record)
        if revoke_at == "before_ancestry" and record["stage"] == "applied":
            revoked = True

    def ancestry(commit):
        nonlocal revoked
        ancestry_calls.append(commit)
        result = is_published(commit)
        if revoke_at == "during_ancestry":
            revoked = True
        return result

    def ack(*args, **kwargs):
        acknowledgements.append(args)
        return acknowledge(*args, **kwargs)

    def authority():
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    runner.on_completed = completed.append
    monkeypatch.setattr(runner.journal, "write", save)
    monkeypatch.setattr(runner.store, "is_published", ancestry)
    monkeypatch.setattr(runner.store, "acknowledge", ack)
    error = None
    try:
        run(runner, inputs, review, identity, rules)
    except ExecutionError as exc:
        error = exc
    assert revoked and isinstance(error, ExecutionError)
    assert len(ancestry_calls) == (0 if revoke_at == "before_ancestry" else 1)
    assert acknowledgements == [] and completed == []
    assert runner.store.baseline() == baseline
    with runner.journal.locked():
        assert runner.journal.read() is not None

    monkeypatch.setattr(runner.store, "is_published", is_published)
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=lambda: None,
    )
    result = fresh.recover(
        action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "completed" and result.commit == inputs.fetched_commit


@pytest.mark.parametrize("revoke_at", ["before_ancestry", "during_ancestry"])
def test_revoked_published_recovery_never_acknowledges_or_completes(
    tmp_path, git_repositories, git_run, monkeypatch, revoke_at
):
    runner, profile, _, rules = setup(tmp_path, git_repositories, git_run)
    inputs, review, identity = prepare(runner, profile, rules)
    baseline = runner.store.baseline()
    publish = runner.store.publish
    push_calls = []

    def push_then_crash(commit, *, expected_remote):
        push_calls.append(commit)
        publish(commit, expected_remote=expected_remote)
        raise KeyboardInterrupt

    monkeypatch.setattr(runner.store, "publish", push_then_crash)
    with pytest.raises(KeyboardInterrupt):
        run(runner, inputs, review, identity, rules)
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "pushing" and record["publish_started"] is True
    assert git_run(git_repositories["remote"], "rev-parse", "refs/heads/master") == record["result"]
    (profile / "SOUL.md").write_bytes(b"newer edit")
    revoked = revoke_at == "before_ancestry"
    ancestry = runner.store.is_published
    ack = runner.store.acknowledge
    ancestry_calls, acknowledgements, completed = [], [], []

    def check(commit):
        nonlocal revoked
        ancestry_calls.append(commit)
        value = ancestry(commit)
        revoked = True
        return value

    def acknowledge(*args, **kwargs):
        acknowledgements.append(args)
        return ack(*args, **kwargs)

    def authority():
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    monkeypatch.setattr(runner.store, "is_published", check)
    monkeypatch.setattr(runner.store, "acknowledge", acknowledge)
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=authority,
        on_completed=completed.append,
    )
    with pytest.raises(ExecutionError):
        fresh.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert len(ancestry_calls) == (0 if revoke_at == "before_ancestry" else 1)
    assert acknowledgements == [] and completed == []
    assert runner.store.baseline() == baseline
    assert push_calls == [record["result"]]
    assert (profile / "SOUL.md").read_bytes() == b"newer edit"
    with fresh.journal.locked():
        assert fresh.journal.read()["stage"] == "pushing"

    monkeypatch.setattr(runner.store, "is_published", ancestry)
    fresh.before_apply = lambda: None
    result = fresh.recover(
        action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "completed" and result.commit == record["result"]
    assert push_calls == [record["result"]]
    assert (profile / "SOUL.md").read_bytes() == b"newer edit"
    assert runner.store.baseline().commit == record["result"]


@pytest.mark.parametrize(
    "revoke_at", ["push_lost", "published_save", "baseline_read", "acknowledged_save"]
)
def test_revocation_never_completes_after_remote_publication(
    tmp_path, git_repositories, git_run, monkeypatch, revoke_at
):
    runner, profile, _, rules = setup(tmp_path, git_repositories, git_run)
    inputs, review, identity = prepare(runner, profile, rules)
    baseline = runner.store.baseline()
    publish = runner.store.publish
    journal_write = runner.journal.write
    is_published = runner.store.is_published
    baseline_read = runner.store.baseline
    acknowledge = runner.store.acknowledge
    revoked = False
    ancestry_calls, acknowledgements, completed, push_calls = [], [], [], []

    def push(commit, *, expected_remote, before_push=None):
        nonlocal revoked
        push_calls.append(commit)
        publish(commit, expected_remote=expected_remote, before_push=before_push)
        if revoke_at == "push_lost":
            revoked = True
            raise OSError("Synthetic lost push response")

    def save(record):
        nonlocal revoked
        journal_write(record)
        if (revoke_at, record["stage"]) in {
            ("published_save", "published"),
            ("acknowledged_save", "acknowledged"),
        }:
            revoked = True

    def read_baseline():
        nonlocal revoked
        result = baseline_read()
        record = runner.journal.read()
        if revoke_at == "baseline_read" and record and record["stage"] == "published":
            revoked = True
        return result

    def ancestry(commit):
        ancestry_calls.append((commit, revoked))
        return is_published(commit)

    def ack(*args, **kwargs):
        acknowledgements.append((args, revoked))
        return acknowledge(*args, **kwargs)

    def authority():
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    runner.on_completed = completed.append
    monkeypatch.setattr(runner.store, "publish", push)
    monkeypatch.setattr(runner.journal, "write", save)
    monkeypatch.setattr(runner.store, "is_published", ancestry)
    monkeypatch.setattr(runner.store, "baseline", read_baseline)
    monkeypatch.setattr(runner.store, "acknowledge", ack)
    error = None
    try:
        run(runner, inputs, review, identity, rules)
    except ExecutionError as exc:
        error = exc
    assert revoked and isinstance(error, ExecutionError)
    assert len(push_calls) == 1 and completed == []
    assert not any(was_revoked for _, was_revoked in ancestry_calls)
    assert not any(was_revoked for _, was_revoked in acknowledgements)
    assert len(acknowledgements) == (1 if revoke_at == "acknowledged_save" else 0)
    if revoke_at != "acknowledged_save":
        assert baseline_read() == baseline
    with runner.journal.locked():
        record = runner.journal.read()
    assert record is not None and record["result"] == push_calls[0]
    assert git_run(git_repositories["remote"], "rev-parse", "refs/heads/master") == record["result"]

    (profile / "SOUL.md").write_bytes(b"newer edit")
    monkeypatch.setattr(runner.store, "is_published", is_published)
    monkeypatch.setattr(runner.store, "baseline", baseline_read)
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=lambda: None,
    )
    result = fresh.recover(
        action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "completed" and result.commit == record["result"]
    assert len(push_calls) == 1 and (profile / "SOUL.md").read_bytes() == b"newer edit"


def test_denial_after_publish_fetch_cleanup_failure_preserves_uncertain_intent(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, _, rules = setup(tmp_path, git_repositories, git_run)
    inputs, review, identity = prepare(runner, profile, rules)
    fetch, git, write = runner.store.fetch, runner.store._git, runner.journal.write
    revoked = False
    pushes, completed = [], []

    def fetch_and_revoke():
        nonlocal revoked
        tip = fetch()
        record = runner.journal.read()
        if record and record["stage"] == "pushing":
            revoked = True
        return tip

    def save(record):
        if revoked and record["stage"] == "applied":
            raise OSError("Synthetic cleanup failure")
        write(record)

    def observe_git(*args, **kwargs):
        if args and args[0] == "push":
            pushes.append(args)
        return git(*args, **kwargs)

    def authority():
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    runner.on_completed = completed.append
    monkeypatch.setattr(runner.store, "fetch", fetch_and_revoke)
    monkeypatch.setattr(runner.store, "_git", observe_git)
    monkeypatch.setattr(runner.journal, "write", save)
    with pytest.raises(ExecutionError, match="persist"):
        run(runner, inputs, review, identity, rules)
    assert revoked and pushes == [] and completed == []
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "pushing" and record["publish_started"] is True
    assert (
        git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
        == inputs.fetched_commit
    )
    monkeypatch.setattr(runner.store, "fetch", fetch)
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=lambda: None,
    )
    for action in ("continue", "restore"):
        with pytest.raises(ExecutionError, match="Uncertain"):
            fresh.recover(
                action=action, approved_identity=identity, approved_rules=rules, writers_paused=True
            )
    assert pushes == []
