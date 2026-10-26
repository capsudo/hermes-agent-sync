"""Synthetic fault injection at transaction boundaries; real Git/IO tested separately."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from test_execution import prepared, reviewed


class Journal:
    def __init__(self, path):
        self.path, self.record = path, None

    @contextmanager
    def locked(self):
        yield

    def read(self):
        import copy

        return copy.deepcopy(self.record)

    def write(self, record):
        import copy

        self.record = copy.deepcopy(record)

    def clear(self):
        self.record = None


class Store:
    repo_url, branch = "https://example.invalid/repo", "master"

    def __init__(self, path):
        self.path, self.tip = path, "a" * 40
        self.base = SimpleNamespace(commit="b" * 40, observed_paths=("SOUL.md",))
        self.published, self.pins = set(), set()

    def fetch(self):
        return self.tip

    def baseline(self):
        return self.base

    def read_rules(self, commit):
        return prepared().local.rules

    def prepare_commit(self, parent, files, deletions=(), *, transaction_id):
        assert parent == "a" * 40
        self.pins.add(transaction_id)
        return "c" * 40 if files or deletions else parent

    def pin(self, transaction_id, commits):
        self.pins.add(transaction_id)

    def unpin(self, transaction_id):
        self.pins.discard(transaction_id)

    def publish(self, commit, *, expected_remote):
        assert self.tip == expected_remote
        self.tip = commit
        self.published.add(commit)

    def is_published(self, commit):
        return commit in self.published or commit == "a" * 40

    def acknowledge(self, commit, observed_paths, *, expected_commit):
        assert self.base.commit == expected_commit
        self.base = SimpleNamespace(commit=commit, observed_paths=observed_paths)


class Profile:
    def __init__(self, root):
        self.current = prepared().local.files[0]

    @contextmanager
    def locked(self, paths):
        yield self

    def read(self, path):
        return self.current

    def apply(self, path, expected, desired):
        assert self.current == expected
        self.current = desired


def setup(tmp_path, monkeypatch):
    import hermes_agent_sync.execution as execution

    store, journal, profile = (
        Store(tmp_path / "cache"),
        Journal(tmp_path / "journal"),
        Profile(tmp_path),
    )
    monkeypatch.setattr(execution, "_profile", lambda root: profile)
    runner = execution.SyncExecutor(store, tmp_path / "profile", journal, binding="fixture-profile")
    inputs = prepared(b=b"old", c=b"remote")
    review = reviewed(inputs)
    consent = execution.execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, "fixture-profile"
    )
    return runner, inputs, review, consent, store, journal, profile


def test_apply_publish_ack_clears_journal_and_pins(tmp_path, monkeypatch):
    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]
    result = runner.execute(
        inputs,
        review,
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert result.commit == store.base.commit
    assert profile.current == inputs.remote.files[0]
    assert journal.record is None
    assert not store.pins


def test_lost_successful_push_response_acknowledges_exact_commit(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import execution_identity

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    # Synthetic upload, not the separate already-published remote-only fixture.
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, "fixture-profile"
    )
    profile.current = inputs.local.files[0]
    publish = store.publish
    attempts = []

    def lose(commit, *, expected_remote):
        attempts.append(commit)
        publish(commit, expected_remote=expected_remote)
        raise RuntimeError("Artificial lost response")

    store.publish = lose
    result = runner.execute(
        inputs,
        review,
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed"
    assert store.base.commit == result.commit
    assert attempts == [result.commit]
    assert result.commit != inputs.fetched_commit
    assert journal.record is None


def test_unknown_publication_retains_journal_and_baseline(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]
    # Use a local update that needs a prepared commit/publication.
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    from hermes_agent_sync.execution import execution_identity

    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, "fixture-profile"
    )
    profile.current = inputs.local.files[0]

    def unavailable(*args, **kwargs):
        raise RuntimeError("Artificial unavailable remote")

    store.publish = unavailable
    store.is_published = unavailable
    with pytest.raises(RecoveryRequired, match="unknown"):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert journal.record["stage"] == "pushing"
    assert store.base.commit == "b" * 40
    assert store.pins


def test_recover_after_applied_crash_publishes_saved_result(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]
    original_publish = runner._publish

    def crash(record):
        raise RuntimeError("Artificial process death after apply")

    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert journal.record["stage"] == "applied"
    monkeypatch.setattr(runner, "_publish", original_publish)
    result = runner.recover(
        action="continue",
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed"
    assert journal.record is None


def test_unknown_outcome_blocks_restore_even_with_local_match(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired, execution_identity

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, "fixture-profile"
    )
    profile.current = inputs.local.files[0]

    def unavailable(*args, **kwargs):
        raise RuntimeError("Artificial unavailable")

    store.publish = unavailable
    store.is_published = unavailable
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    before = profile.current
    with pytest.raises(RecoveryRequired, match="unknown"):
        runner.recover(
            action="restore",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert profile.current == before
    assert journal.record


def test_recovery_preserves_later_local_edits(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired
    from hermes_agent_sync.snapshot import FileSnapshot

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]

    def crash(record):
        raise RuntimeError("Artificial crash")

    publish_saved = runner._publish
    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    monkeypatch.setattr(runner, "_publish", publish_saved)
    later = FileSnapshot("SOUL.md", b"later independent edit", 0o100644)
    profile.current = later
    result = runner.recover(
        action="continue",
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed"
    assert profile.current == later
    assert journal.record is None


def test_restore_before_any_publication_reverses_only_applied_result(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired, execution_identity

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    # Both-sided content needs review; use local-only byte result with additional remote
    # baseline mismatch not necessary: remote-only already published cannot restore.
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, "fixture-profile"
    )
    profile.current = inputs.local.files[0]

    def crash(record):
        raise RuntimeError("Artificial crash before publish attempt")

    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert journal.record["publish_started"] is False
    restored = runner.recover(
        action="restore",
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert restored.status == "restored"
    assert profile.current == inputs.local.files[0]
    assert store.base.commit == "b" * 40
    assert journal.record is None


def test_partial_apply_with_newer_edit_blocks_recovery(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired
    from hermes_agent_sync.snapshot import FileSnapshot

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]
    original = profile.apply

    def crash(*args):
        original(*args)
        raise RuntimeError("Artificial crash during apply")

    profile.apply = crash
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    profile.current = FileSnapshot("SOUL.md", b"later edit", 0o100644)
    with pytest.raises(RecoveryRequired):
        runner.recover(
            action="continue",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert profile.current.data == b"later edit"
    assert store.base.commit == "b" * 40


def test_corrupt_journal_never_causes_profile_write(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    journal.record = {"profile": str(runner.profile_home), "checksum": "broken"}
    before = profile.current
    with pytest.raises(RecoveryRequired, match="record"):
        runner.recover(
            action="restore",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert profile.current == before


def test_download_already_in_remote_can_resume_partial_apply(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]
    apply = profile.apply

    def crash(*args):
        apply(*args)
        raise RuntimeError("Artificial crash after atomic downloaded file save")

    profile.apply = crash
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert journal.record["result"] == journal.record["fetched"]
    assert journal.record["stage"] == "applying"
    profile.apply = apply
    result = runner.recover(
        action="continue",
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed"
    assert profile.current == inputs.remote.files[0]


def test_stale_local_file_blocks_before_any_apply(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import ExecutionError

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    original = profile.current
    with pytest.raises(ExecutionError, match="local"):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert profile.current == original
    assert store.base.commit == "b" * 40


@pytest.mark.parametrize(
    "progress, inflight",
    [
        ("SOUL.md", None),
        (["SOUL.md", "SOUL.md"], None),
        (["skills/unreviewed.md"], None),
        ([{}], None),
        ([], "skills/unreviewed.md"),
        (["SOUL.md"], "SOUL.md"),
    ],
)
def test_synthetic_malformed_path_progress_blocks_recovery(
    tmp_path, monkeypatch, progress, inflight
):
    from hermes_agent_sync.execution import RecoveryRequired

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]
    write = journal.write

    def die_after_applying(record):
        write(record)
        if record["stage"] == "applying":
            raise RuntimeError("Synthetic death before file write")

    journal.write = die_after_applying
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    journal.write = write
    record = journal.read()
    record["applied_paths"], record["applying_path"] = progress, inflight
    runner._save(record)  # Synthetic structurally invalid metadata, valid corruption checksum.
    before = profile.current
    with pytest.raises(RecoveryRequired, match="record"):
        runner.recover(
            action="continue",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert profile.current == before
    assert store.base.commit == "b" * 40


@pytest.mark.parametrize("failure", ["journal", "acknowledgement"])
def test_synthetic_recovery_backend_errors_are_sanitized(tmp_path, monkeypatch, failure):
    from hermes_agent_sync.execution import RecoveryRequired, SyncExecutor

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    profile.current = inputs.local.files[0]

    def crash(record):
        raise RuntimeError("Synthetic interruption after durable applied")

    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    fresh = SyncExecutor(store, runner.profile_home, journal, binding=runner.binding)

    def private_error(*args, **kwargs):
        raise OSError("private synthetic backend contents")

    if failure == "journal":
        journal.write = private_error
    else:
        store.acknowledge = private_error
    with pytest.raises(RecoveryRequired) as caught:
        fresh.recover(
            action="continue",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    import traceback

    rendered = "".join(traceback.format_exception(caught.type, caught.value, caught.tb))
    assert "private synthetic backend contents" not in rendered
    assert journal.record is not None
    assert store.base.commit == "b" * 40


def test_synthetic_unpublished_recovery_progress_write_error_is_sanitized(tmp_path, monkeypatch):
    from hermes_agent_sync.execution import RecoveryRequired, SyncExecutor, execution_identity

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, runner.binding
    )
    profile.current = inputs.local.files[0]

    def crash(record):
        raise RuntimeError("Synthetic interruption before publication")

    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    fresh = SyncExecutor(store, runner.profile_home, journal, binding=runner.binding)

    def private_error(*args, **kwargs):
        raise OSError("private synthetic journal contents")

    journal.write = private_error
    with pytest.raises(RecoveryRequired) as caught:
        fresh.recover(
            action="continue",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    import traceback

    assert "private synthetic journal contents" not in "".join(
        traceback.format_exception(caught.type, caught.value, caught.tb)
    )
    assert journal.record is not None
    assert store.base.commit == "b" * 40


@pytest.mark.parametrize("public_error", [False, True])
def test_unpublished_recovery_ack_error_keeps_published_journal_and_retries_once(
    tmp_path, monkeypatch, public_error
):
    import traceback

    from hermes_agent_sync.execution import (
        ExecutionError,
        RecoveryRequired,
        SyncExecutor,
        execution_identity,
    )
    from hermes_agent_sync.safe_io import JournalStore
    from hermes_agent_sync.snapshot import FileSnapshot

    runner, inputs, review, consent, store, _, profile = setup(tmp_path, monkeypatch)
    # Upload result is not already in remote ancestry (unlike a download).
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, runner.binding
    )
    profile.current = inputs.local.files[0]
    runner.journal = journal = JournalStore(tmp_path / "journal")

    def crash(record):
        raise RuntimeError("Synthetic interruption before publication")

    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    saved = journal.read()
    assert saved["stage"] == "applied"
    assert not store.is_published(saved["result"])
    pins = set(store.pins)
    assert pins == {saved["transaction_id"]}
    publish, acknowledge = store.publish, store.acknowledge
    attempts = []

    def counted_publish(commit, *, expected_remote):
        attempts.append(commit)
        return publish(commit, expected_remote=expected_remote)

    error = (
        ExecutionError("Public execution refusal")
        if public_error
        else RuntimeError("private synthetic acknowledgement fixture")
    )

    def fail_ack(*args, **kwargs):
        raise error

    monkeypatch.setattr(store, "publish", counted_publish)
    monkeypatch.setattr(store, "acknowledge", fail_ack)
    fresh = SyncExecutor(store, runner.profile_home, journal, binding=runner.binding)
    with pytest.raises(Exception) as caught:
        fresh.recover(
            action="continue",
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    if public_error:
        assert caught.value is error
    else:
        assert isinstance(caught.value, RecoveryRequired)
        assert caught.value.__suppress_context__
        assert "private synthetic acknowledgement fixture" not in "".join(
            traceback.format_exception(caught.type, caught.value, caught.tb)
        )
    assert attempts == [saved["result"]]
    persisted = JournalStore(journal.path).read()
    assert persisted["stage"] == "published"
    assert persisted["result"] == saved["result"]
    assert store.pins == pins
    assert store.base.commit == saved["baseline"]
    later = FileSnapshot("SOUL.md", b"newer local edit after publication", 0o100644)
    profile.current = later
    monkeypatch.setattr(store, "acknowledge", acknowledge)
    restarted = SyncExecutor(
        store, runner.profile_home, JournalStore(journal.path), binding=runner.binding
    )
    result = restarted.recover(
        action="continue",
        approved_identity=consent,
        approved_rules=inputs.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed"
    assert attempts == [saved["result"]]
    assert profile.current == later
    assert store.base.commit == saved["result"]
    assert JournalStore(journal.path).read() is None
    assert not store.pins


@pytest.mark.parametrize("action", ["continue", "restore"])
@pytest.mark.parametrize("failure", ["clear", "unpin"])
def test_unpublished_recovery_final_cleanup_errors_are_sanitized(
    tmp_path, monkeypatch, action, failure
):
    import traceback

    from hermes_agent_sync.execution import RecoveryRequired, SyncExecutor, execution_identity

    runner, inputs, review, consent, store, journal, profile = setup(tmp_path, monkeypatch)
    inputs = prepared(b=b"local", c=b"old")
    review = reviewed(inputs)
    consent = execution_identity(
        inputs, review, runner.profile_home, store.repo_url, store.branch, runner.binding
    )
    profile.current = inputs.local.files[0]

    def crash(record):
        raise RuntimeError("Synthetic interruption before publication")

    monkeypatch.setattr(runner, "_publish", crash)
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            review,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert not store.is_published(journal.record["result"])
    pins = set(store.pins)

    def private_error(*args, **kwargs):
        raise RuntimeError("private synthetic cleanup fixture")

    monkeypatch.setattr(journal if failure == "clear" else store, failure, private_error)
    fresh = SyncExecutor(store, runner.profile_home, journal, binding=runner.binding)
    with pytest.raises(Exception) as caught:
        fresh.recover(
            action=action,
            approved_identity=consent,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )
    assert isinstance(caught.value, RecoveryRequired)
    assert caught.value.__suppress_context__
    assert "private synthetic cleanup fixture" not in "".join(
        traceback.format_exception(caught.type, caught.value, caught.tb)
    )
    assert store.pins == pins
    if failure == "clear":
        assert journal.record is not None
