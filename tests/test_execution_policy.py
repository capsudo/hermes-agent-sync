"""Disposable real profile and journal with synthetic, offline store and policy."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_execution import reviewed

from hermes_agent_sync.comparison import PreparedComparison, compare_snapshots
from hermes_agent_sync.execution import ExecutionError, SyncExecutor, execution_identity
from hermes_agent_sync.safe_io import JournalStore
from hermes_agent_sync.selection import SelectionRules
from hermes_agent_sync.snapshot import collect_snapshot


class OfflineStore:
    repo_url, branch = "fixture://offline", "master"

    def __init__(self, path):
        self.path = path
        self.commit = "a" * 40
        self.base = SimpleNamespace(commit="b" * 40, observed_paths=())
        self.pins = set()

    def fetch(self):
        return self.commit

    def baseline(self):
        return self.base

    def prepare_commit(self, parent, files, deletions=(), *, transaction_id):
        assert parent == self.commit and not files and not deletions
        return parent

    def pin(self, transaction_id, commits):
        self.pins.add(transaction_id)

    def unpin(self, transaction_id):
        self.pins.remove(transaction_id)

    def is_published(self, commit):
        return commit == self.commit

    def acknowledge(self, commit, observed_paths, *, expected_commit):
        assert self.base.commit == expected_commit
        self.base = SimpleNamespace(commit=commit, observed_paths=observed_paths)


def setup(tmp_path):
    profile = tmp_path / "profile"
    paths = ("skills/a/SKILL.md", "skills/b/SKILL.md")
    for path in paths:
        target = profile / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"old")
    rules = SelectionRules(("skills/**",))
    local = collect_snapshot(profile, rules, approved_rules=rules)
    remote = replace(local, files=tuple(replace(item, data=b"new") for item in local.files))
    comparison = compare_snapshots(local, local, remote, observed_paths=paths)
    prepared = PreparedComparison("a" * 40, "b" * 40, local, remote, local, comparison)
    review = reviewed(prepared)
    store = OfflineStore(tmp_path / "cache")
    journal = JournalStore(tmp_path / "journal")
    runner = SyncExecutor(store, profile, journal, binding="fixture-profile")
    identity = execution_identity(
        prepared, review, profile, store.repo_url, store.branch, runner.binding
    )
    return runner, prepared, review, identity, profile, paths


def test_changed_policy_blocks_second_real_write_and_preserves_recoverable_progress(tmp_path):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    checks = []

    def current_policy(path, before, after):
        checks.append((path, before.data, after.data))
        if (profile / paths[0]).read_bytes() == b"new":
            raise ExecutionError("Synthetic policy revoked")

    runner.before_write = current_policy
    baseline = runner.store.baseline()
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert checks == [(paths[0], b"old", b"new"), (paths[1], b"old", b"new")]
    assert (profile / paths[0]).read_bytes() == b"new"
    assert (profile / paths[1]).read_bytes() == b"old"
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "applying"
    assert record["applied_paths"] == [paths[0]]
    assert record["applying_path"] is None
    assert runner.store.baseline() == baseline
    assert runner.store.pins


def test_policy_changed_during_progress_save_blocks_pending_write(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    enabled = True
    checks = []
    save = runner.journal.write

    def save_and_revoke(record):
        nonlocal enabled
        save(record)
        if record["applying_path"] == paths[1]:
            enabled = False

    def current_policy(path, before, after):
        checks.append((path, enabled))
        if not enabled:
            raise ExecutionError("Synthetic policy revoked")

    monkeypatch.setattr(runner.journal, "write", save_and_revoke)
    runner.before_write = current_policy
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert checks == [(paths[0], True), (paths[1], False)]
    assert (profile / paths[0]).read_bytes() == b"new"
    assert (profile / paths[1]).read_bytes() == b"old"
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["applied_paths"] == [paths[0]]
    assert record["applying_path"] is None


@pytest.mark.parametrize("action", ["continue", "restore"])
def test_restart_revalidates_policy_on_recovery_write(tmp_path, action):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)

    def first_policy(path, before, after):
        if path == paths[1]:
            raise ExecutionError("Synthetic policy revoked")

    runner.before_write = first_policy
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    expected_path = paths[1] if action == "continue" else paths[0]
    expected_before = b"old" if action == "continue" else b"new"
    expected_after = b"new" if action == "continue" else b"old"
    checks = []

    def deny(path, before, after):
        checks.append((path, before.data, after.data))
        raise ExecutionError("Synthetic policy still revoked")

    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_write=deny,
    )
    baseline = runner.store.baseline()
    with pytest.raises(ExecutionError):
        fresh.recover(
            action=action,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert checks == [(expected_path, expected_before, expected_after)]
    assert (profile / paths[0]).read_bytes() == b"new"
    assert (profile / paths[1]).read_bytes() == b"old"
    with fresh.journal.locked():
        record = fresh.journal.read()
    assert record["stage"] == "applying"
    assert record["applied_paths"] == [paths[0]]
    assert record["applying_path"] is None
    assert runner.store.baseline() == baseline
    assert runner.store.pins

    checks.clear()
    fresh.before_write = lambda path, before, after: checks.append((path, before.data, after.data))
    result = fresh.recover(
        action=action,
        approved_identity=identity,
        approved_rules=prepared.local.rules,
        writers_paused=True,
    )
    assert checks == [(expected_path, expected_before, expected_after)]
    assert result.status == ("completed" if action == "continue" else "restored")
    expected = b"new" if action == "continue" else b"old"
    assert all((profile / path).read_bytes() == expected for path in paths)
    with fresh.journal.locked():
        assert fresh.journal.read() is None
    assert not runner.store.pins


def test_explicit_false_policy_result_rejects_write(tmp_path):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    checks = []
    runner.before_write = lambda path, before, after: checks.append(path) or False
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert checks == [paths[0]]
    assert all((profile / path).read_bytes() == b"old" for path in paths)
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["applied_paths"] == []
    assert record["applying_path"] is None


def test_legacy_pre_apply_callback_is_rechecked_per_write(tmp_path):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    states = []

    def before_apply():
        states.append((profile / paths[0]).read_bytes())
        if states[-1] == b"new":
            raise ExecutionError("Synthetic policy revoked")

    runner.before_apply = before_apply
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert states == [b"old", b"old", b"new"]
    assert (profile / paths[0]).read_bytes() == b"new"
    assert (profile / paths[1]).read_bytes() == b"old"
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["applied_paths"] == [paths[0]]
    assert record["applying_path"] is None


def test_policy_callback_cannot_replace_exact_execution_consent(tmp_path):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    checks = []
    runner.before_write = lambda *args: checks.append(args)
    with pytest.raises(ExecutionError, match="consent"):
        runner.execute(
            prepared,
            review,
            approved_identity="0" * 64,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert not checks
    assert all((profile / path).read_bytes() == b"old" for path in paths)
    assert runner.journal.read() is None


def test_memory_policy_change_after_preflight_blocks_own_real_write(tmp_path):
    from hermes_agent_sync.snapshot import FileSnapshot

    runner, _, _, _, profile, _ = setup(tmp_path)
    for path in ("skills/a/SKILL.md", "skills/b/SKILL.md"):
        (profile / path).unlink()
    paths = ("memories/USER.md", "skills/z/SKILL.md")
    for path in paths:
        target = profile / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"old")
    rules = SelectionRules(("memories/USER.md", "skills/**"))
    local = collect_snapshot(profile, rules, approved_rules=rules)
    remote = replace(local, files=tuple(replace(item, data=b"new") for item in local.files))
    prepared = PreparedComparison(
        "a" * 40,
        "b" * 40,
        local,
        remote,
        local,
        compare_snapshots(local, local, remote, observed_paths=paths),
    )
    review = reviewed(prepared)
    identity = execution_identity(
        prepared, review, profile, runner.store.repo_url, runner.store.branch, runner.binding
    )
    evidence = object()
    calls = []

    class Guard:
        def validate(self, path, before, after, *, approval):
            calls.append((path, before, after, approval))
            if len(calls) == 2:
                raise ValueError("Synthetic revoked memory policy")

    runner.memory_guard = Guard()
    with pytest.raises(ExecutionError, match="Memory write policy"):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=rules,
            writers_paused=True,
            memory_approvals={paths[0]: evidence},
        )
    expected = (
        paths[0],
        FileSnapshot(paths[0], b"old", 0o100644),
        FileSnapshot(paths[0], b"new", 0o100644),
        evidence,
    )
    assert calls == [expected, expected]
    assert all((profile / path).read_bytes() == b"old" for path in paths)
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["applying_path"] is None
    assert record["applied_paths"] == []


def test_failed_policy_denial_journal_cleanup_keeps_ambiguous_intent(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    write = runner.journal.write
    checked = []
    deny_cleanup = False

    def policy(path, before, after):
        nonlocal deny_cleanup
        checked.append(path)
        deny_cleanup = True
        raise ValueError("Artificial unavailable policy")

    def fail_cleanup(record):
        if deny_cleanup and record["applying_path"] is None:
            raise OSError("Artificial journal failure")
        write(record)

    runner.before_write = policy
    monkeypatch.setattr(runner.journal, "write", fail_cleanup)
    with pytest.raises(RecoveryRequired, match="persist"):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert checked == [paths[0]]
    assert all((profile / path).read_bytes() == b"old" for path in paths)
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["applied_paths"] == []
    assert record["applying_path"] == paths[0]
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_write=lambda *args: pytest.fail("Ambiguous write must not be replayed"),
    )
    with pytest.raises(RecoveryRequired, match="uncertain"):
        fresh.recover(
            action="continue",
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )


class UploadStore(OfflineStore):
    def __init__(self, path):
        super().__init__(path)
        self.publish_calls = []
        self.prepared_result = "c" * 40

    def prepare_commit(self, parent, files, deletions=(), *, transaction_id):
        assert parent == self.commit and files and not deletions
        return self.prepared_result

    def publish(self, commit, *, expected_remote, before_push=None):
        if before_push is not None:
            before_push()
        self.publish_calls.append((commit, expected_remote))
        assert expected_remote == self.commit
        self.commit = commit


def setup_upload(tmp_path):
    runner, _, _, _, profile, paths = setup(tmp_path)
    # One local change must be uploaded while the other is applied locally.
    (profile / paths[1]).write_bytes(b"local-new")
    rules = SelectionRules(("skills/**",))
    local = collect_snapshot(profile, rules, approved_rules=rules)
    baseline = replace(local, files=tuple(replace(item, data=b"old") for item in local.files))
    remote = replace(
        baseline,
        files=tuple(
            replace(item, data=b"remote-new") if item.path == paths[0] else item
            for item in baseline.files
        ),
    )
    prepared = PreparedComparison(
        "a" * 40,
        "b" * 40,
        local,
        remote,
        baseline,
        compare_snapshots(baseline, local, remote, observed_paths=paths),
    )
    review = reviewed(prepared)
    runner.store = UploadStore(tmp_path / "upload-cache")
    identity = execution_identity(
        prepared, review, profile, runner.store.repo_url, runner.store.branch, runner.binding
    )
    return runner, prepared, review, identity, profile, paths


def test_revoked_authority_after_last_apply_blocks_initial_publication(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, paths = setup_upload(tmp_path)
    allowed = True
    checks = []
    write = runner.journal.write

    def save_and_revoke(record):
        nonlocal allowed
        write(record)
        if record["stage"] == "applied":
            allowed = False

    def authority():
        checks.append(allowed)
        if not allowed:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    monkeypatch.setattr(runner.journal, "write", save_and_revoke)
    error = None
    try:
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    except ExecutionError as exc:
        error = exc
    assert runner.store.publish_calls == []
    assert isinstance(error, ExecutionError)
    assert checks[-1] is False
    assert runner.store.commit == prepared.fetched_commit
    assert (profile / paths[0]).read_bytes() == b"remote-new"
    assert runner.store.baseline().commit == prepared.baseline_commit
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "applied"
    assert record["publish_started"] is False
    assert runner.store.pins


def test_recovery_rechecks_revoked_authority_before_unstarted_publication(tmp_path):
    runner, prepared, review, identity, profile, _ = setup_upload(tmp_path)

    # Simulate process interruption after applied state is durable, before push.
    def interrupt(record):
        raise ExecutionError("Synthetic interruption before publication")

    runner._publish = interrupt
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "applied" and record["publish_started"] is False
    assert runner.store.publish_calls == []
    checks = []

    def deny():
        checks.append("denied")
        raise ExecutionError("Synthetic authority revoked")

    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=deny,
    )
    error = None
    try:
        fresh.recover(
            action="continue",
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    except ExecutionError as exc:
        error = exc
    assert runner.store.publish_calls == []
    assert isinstance(error, ExecutionError)
    assert checks == ["denied"]
    assert runner.store.commit == prepared.fetched_commit
    assert runner.store.baseline().commit == prepared.baseline_commit
    with fresh.journal.locked():
        record = fresh.journal.read()
    assert record["stage"] == "applied" and record["publish_started"] is False
    assert runner.store.pins


def test_authority_revoked_during_push_intent_save_does_not_publish(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, paths = setup_upload(tmp_path)
    allowed = True
    checks = []
    write = runner.journal.write

    def save_and_revoke(record):
        nonlocal allowed
        write(record)
        if record["stage"] == "pushing":
            allowed = False

    def authority():
        checks.append(allowed)
        if not allowed:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    monkeypatch.setattr(runner.journal, "write", save_and_revoke)
    error = None
    try:
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    except ExecutionError as exc:
        error = exc
    assert runner.store.publish_calls == []
    assert isinstance(error, ExecutionError)
    assert checks[-1] is False
    assert (profile / paths[0]).read_bytes() == b"remote-new"
    assert runner.store.baseline().commit == prepared.baseline_commit
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "applied" and record["publish_started"] is False
    assert runner.store.pins


def test_already_published_reconciliation_does_not_republish_with_revoked_authority(tmp_path):
    runner, prepared, review, identity, profile, paths = setup_upload(tmp_path)
    publish = runner.store.publish

    def push_then_crash(commit, *, expected_remote):
        publish(commit, expected_remote=expected_remote)
        raise KeyboardInterrupt("Synthetic process death after push")

    runner.store.publish = push_then_crash
    with pytest.raises(KeyboardInterrupt):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    exact = runner.store.prepared_result
    assert runner.store.publish_calls == [(exact, prepared.fetched_commit)]
    assert runner.store.is_published(exact)
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "pushing" and record["publish_started"] is True
    (profile / paths[0]).write_bytes(b"newer local edit")
    checks = []

    def denied():
        checks.append("denied")
        raise ExecutionError("Synthetic authority revoked")

    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=denied,
    )
    with pytest.raises(ExecutionError, match="authority revoked"):
        fresh.recover(
            action="continue",
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert checks == ["denied"]
    assert runner.store.baseline().commit == prepared.baseline_commit
    with fresh.journal.locked():
        assert fresh.journal.read()["stage"] == "pushing"
    fresh.before_apply = lambda: None
    result = fresh.recover(
        action="continue",
        approved_identity=identity,
        approved_rules=prepared.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed" and result.commit == exact
    assert runner.store.publish_calls == [(exact, prepared.fetched_commit)]
    assert runner.store.baseline().commit == exact
    assert (profile / paths[0]).read_bytes() == b"newer local edit"
    with fresh.journal.locked():
        assert fresh.journal.read() is None
    assert not runner.store.pins


def test_unknown_push_is_not_retried_even_when_authority_is_restored(tmp_path):
    runner, prepared, review, identity, profile, _ = setup_upload(tmp_path)

    def unknown_push(commit, *, expected_remote):
        runner.store.publish_calls.append((commit, expected_remote))
        raise OSError("Synthetic unknown outcome")

    runner.store.publish = unknown_push
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "pushing" and record["publish_started"] is True
    assert runner.store.publish_calls == [(runner.store.prepared_result, prepared.fetched_commit)]
    checks = []
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=lambda: checks.append("allowed"),
    )
    for action in ("continue", "restore"):
        with pytest.raises(ExecutionError, match="Uncertain"):
            fresh.recover(
                action=action,
                approved_identity=identity,
                approved_rules=prepared.local.rules,
                writers_paused=True,
            )
    assert checks == ["allowed"] * 4
    assert runner.store.publish_calls == [(runner.store.prepared_result, prepared.fetched_commit)]
    assert runner.store.baseline().commit == prepared.baseline_commit
    assert runner.store.pins


def test_authority_denial_cleanup_failure_keeps_uncertain_push_intent(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, prepared, review, identity, profile, _ = setup_upload(tmp_path)
    write = runner.journal.write
    deny = False

    def save(record):
        nonlocal deny
        if deny and record["stage"] == "applied":
            raise OSError("Synthetic journal failure")
        write(record)
        if record["stage"] == "pushing":
            deny = True

    def authority():
        if deny:
            raise ExecutionError("Synthetic authority revoked")

    runner.before_apply = authority
    monkeypatch.setattr(runner.journal, "write", save)
    with pytest.raises(RecoveryRequired, match="persist"):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert runner.store.publish_calls == []
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "pushing" and record["publish_started"] is True
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
    )
    with pytest.raises(RecoveryRequired, match="Uncertain"):
        fresh.recover(
            action="continue",
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert runner.store.publish_calls == []


def test_revocation_blocks_actual_git_publication_then_recovery_can_publish(
    tmp_path, git_repositories, git_run, monkeypatch
):
    from test_execution_integration import prepare_actual_merge

    runner, profile, rules, inputs, review, identity, _, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run
    )
    checks, calls = [], []
    write = runner.journal.write
    publish = runner.store.publish
    revoked = False

    def save(record):
        nonlocal revoked
        write(record)
        if record["stage"] == "applied":
            revoked = True

    def authority():
        checks.append(revoked)
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    def count_publish(commit, *, expected_remote, before_push=None):
        calls.append(commit)
        return publish(commit, expected_remote=expected_remote, before_push=before_push)

    runner.before_apply = authority
    monkeypatch.setattr(runner.journal, "write", save)
    monkeypatch.setattr(runner.store, "publish", count_publish)
    with pytest.raises(ExecutionError):
        runner.execute(
            inputs,
            review,
            approved_identity=identity,
            approved_rules=rules,
            writers_paused=True,
        )
    assert checks[-1] is True and calls == []
    assert (
        git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
        == inputs.fetched_commit
    )
    assert (profile / "SOUL.md").read_bytes() == merged
    with runner.journal.locked():
        record = runner.journal.read()
    assert record["stage"] == "applied" and record["publish_started"] is False
    assert record["result"] != inputs.fetched_commit
    assert not runner.store.is_published(record["result"])
    fresh = SyncExecutor(
        runner.store,
        profile,
        JournalStore(runner.journal.path),
        binding=runner.binding,
        before_apply=lambda: checks.append("allowed"),
    )
    result = fresh.recover(
        action="continue",
        approved_identity=identity,
        approved_rules=rules,
        writers_paused=True,
    )
    assert checks[-2:] == ["allowed", "allowed"]
    assert calls == [record["result"]]
    assert result.commit == record["result"] and result.status == "completed"
    assert git_run(git_repositories["remote"], "rev-parse", "refs/heads/master") == result.commit
    assert runner.store.baseline().commit == result.commit
    with fresh.journal.locked():
        assert fresh.journal.read() is None


def test_authorized_initial_upload_checks_authority_and_publishes_once(tmp_path):
    runner, prepared, review, identity, _, _ = setup_upload(tmp_path)
    checks = []

    def authority():
        record = runner.journal.read()
        checks.append((record["stage"], record["publish_started"]))

    runner.before_apply = authority
    result = runner.execute(
        prepared,
        review,
        approved_identity=identity,
        approved_rules=prepared.local.rules,
        writers_paused=True,
    )
    assert ("applied", False) in checks
    assert checks.count(("pushing", True)) >= 2
    assert checks[-1] == ("acknowledged", True)
    assert runner.store.publish_calls == [(runner.store.prepared_result, prepared.fetched_commit)]
    assert result.status == "completed" and result.commit == runner.store.prepared_result
    assert runner.store.baseline().commit == result.commit
    with runner.journal.locked():
        assert runner.journal.read() is None
    assert not runner.store.pins


def test_recovery_denial_after_push_intent_save_preserves_unstarted_record(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, _ = setup_upload(tmp_path)
    runner._publish = lambda record: (_ for _ in ()).throw(ExecutionError("Synthetic stop"))
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    fresh = SyncExecutor(
        runner.store, profile, JournalStore(runner.journal.path), binding=runner.binding
    )
    write = fresh.journal.write
    revoked = False
    checks = []

    def save(record):
        nonlocal revoked
        write(record)
        if record["stage"] == "pushing":
            revoked = True

    def authority():
        checks.append(revoked)
        if revoked:
            raise ExecutionError("Synthetic authority revoked")

    fresh.before_apply = authority
    monkeypatch.setattr(fresh.journal, "write", save)
    error = None
    try:
        fresh.recover(
            action="continue",
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    except ExecutionError as exc:
        error = exc
    assert runner.store.publish_calls == []
    assert isinstance(error, ExecutionError)
    assert checks[-2:] == [False, True]
    assert all(not check for check in checks[:-1])
    with fresh.journal.locked():
        record = fresh.journal.read()
    assert record["stage"] == "applied" and record["publish_started"] is False
    assert runner.store.baseline().commit == prepared.baseline_commit
    assert runner.store.pins
