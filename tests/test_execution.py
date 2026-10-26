"""Explicit consent and reviewed transaction boundaries, never live profiles."""

from dataclasses import replace

import pytest

from hermes_agent_sync.comparison import PreparedComparison, compare_snapshots
from hermes_agent_sync.merging import build_merge_plan
from hermes_agent_sync.review import ReviewedFile, ReviewResult, build_review_request
from hermes_agent_sync.selection import SelectionRules
from hermes_agent_sync.snapshot import FileSnapshot, Snapshot


def prepared(a=b"old", b=b"local", c=b"old", *, known=True):
    rules = SelectionRules(("SOUL.md", "skills/**", "memories/USER.md"))

    def snap(data):
        return Snapshot(
            rules, () if data is None else (FileSnapshot("SOUL.md", data, 0o100644),), (), ("",)
        )

    before = snap(a) if known else None
    left, right = snap(b), snap(c)
    comparison = compare_snapshots(
        before, left, right, observed_paths=("SOUL.md",) if known else ()
    )
    return PreparedComparison(
        "a" * 40, "b" * 40 if known else None, left, right, before, comparison
    )


def reviewed(inputs, binding="fixture-profile"):
    plan = build_merge_plan(inputs.comparison)
    if not plan.candidates:
        return ReviewResult(None, "no-op", ())
    request = build_review_request(plan, binding=binding)
    outcomes = tuple(
        ReviewedFile(
            candidate.change.path,
            candidate.result,
            "ready" if candidate.status == "ready" else "pending",
            "" if candidate.status == "ready" else "Which result?",
            "Artificial fixture.",
        )
        for candidate in plan.candidates
    )
    return ReviewResult(
        request.request_id,
        "ready" if all(x.status == "ready" for x in outcomes) else "pending",
        outcomes,
    )


def test_identity_binds_profile_destination_rules_and_exact_inputs(tmp_path):
    from hermes_agent_sync.execution import execution_identity

    inputs = prepared()
    args = (
        inputs,
        reviewed(inputs),
        tmp_path,
        "https://example.invalid/repo",
        "master",
        "fixture-profile",
    )
    identity = execution_identity(*args)
    assert len(identity) == 64
    assert identity != execution_identity(
        *((prepared(b=b"new"), reviewed(prepared(b=b"new"))) + args[2:])
    )
    assert identity != execution_identity(*args[:2], tmp_path / "other", *args[3:])
    assert identity != execution_identity(*args[:4], "work", args[5])


def test_unresolved_review_never_produces_execution_targets(tmp_path):
    from hermes_agent_sync.execution import ExecutionError, _targets

    inputs = prepared(a=b"old", b=b"left", c=b"right")
    with pytest.raises(ExecutionError, match="unresolved"):
        _targets(inputs, reviewed(inputs), "fixture-profile", ())


def test_stale_review_identity_is_rejected():
    from hermes_agent_sync.execution import ExecutionError, _targets

    inputs = prepared()
    with pytest.raises(ExecutionError, match="review"):
        _targets(inputs, replace(reviewed(inputs), request_id="c" * 64), "fixture-profile", ())


def test_confirmed_deletion_is_explicit_and_exact():
    from hermes_agent_sync.execution import ExecutionError, _targets

    inputs = prepared(b=None)
    review = reviewed(inputs)
    with pytest.raises(ExecutionError):
        _targets(inputs, review, "fixture-profile", ())
    assert _targets(inputs, review, "fixture-profile", ("SOUL.md",)) == {"SOUL.md": None}
    with pytest.raises(ExecutionError):
        _targets(inputs, review, "fixture-profile", ("skills/unrelated/SKILL.md",))


def test_execute_requires_exact_explicit_consent_before_effects(tmp_path):
    from hermes_agent_sync.execution import ExecutionError, SyncExecutor

    class Store:
        repo_url = "https://example.invalid/repo"
        branch = "master"
        path = tmp_path / "cache"

        def fetch(self):
            pytest.fail("No fetch is allowed before consent is checked")

    class Journal:
        path = tmp_path / "journal"

    inputs = prepared()
    runner = SyncExecutor(Store(), tmp_path / "profile", Journal(), binding="fixture-profile")
    with pytest.raises(ExecutionError, match="consent"):
        runner.execute(
            inputs,
            reviewed(inputs),
            approved_identity="0" * 64,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )


def test_pending_transaction_blocks_new_run_before_fetch(tmp_path):
    from contextlib import contextmanager

    from hermes_agent_sync.execution import RecoveryRequired, SyncExecutor, execution_identity

    inputs = prepared()

    class Store:
        repo_url = "https://example.invalid/repo"
        branch = "master"
        path = tmp_path / "cache"

        def fetch(self):
            pytest.fail("Existing journal must block a new comparison")

    class Journal:
        path = tmp_path / "journal"

        @contextmanager
        def locked(self):
            yield

        def read(self):
            return {"pending": "artificial previous transaction"}

    runner = SyncExecutor(Store(), tmp_path / "profile", Journal(), binding="fixture-profile")
    identity = execution_identity(
        inputs,
        reviewed(inputs),
        runner.profile_home,
        Store.repo_url,
        Store.branch,
        "fixture-profile",
    )
    with pytest.raises(RecoveryRequired):
        runner.execute(
            inputs,
            reviewed(inputs),
            approved_identity=identity,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )


def test_execution_requires_pause_for_uncooperative_writers(tmp_path):
    from hermes_agent_sync.execution import ExecutionError, SyncExecutor, execution_identity

    class Store:
        repo_url = "https://example.invalid/repo"
        branch = "master"
        path = tmp_path / "cache"

    class Journal:
        path = tmp_path / "journal"

    inputs = prepared()
    runner = SyncExecutor(Store(), tmp_path / "profile", Journal(), binding="fixture-profile")
    identity = execution_identity(
        inputs,
        reviewed(inputs),
        runner.profile_home,
        Store.repo_url,
        Store.branch,
        "fixture-profile",
    )
    with pytest.raises(ExecutionError, match="writers"):
        runner.execute(
            inputs,
            reviewed(inputs),
            approved_identity=identity,
            approved_rules=inputs.local.rules,
            writers_paused=False,
        )


def test_execute_checks_remote_and_baseline_before_preparing_commit(tmp_path):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from hermes_agent_sync.execution import ExecutionError, SyncExecutor, execution_identity

    inputs = prepared()

    class Store:
        repo_url = "https://example.invalid/repo"
        branch = "master"
        path = tmp_path / "cache"

        def fetch(self):
            return "c" * 40

        def baseline(self):
            return SimpleNamespace(commit=inputs.baseline_commit, observed_paths=("SOUL.md",))

        def prepare_commit(self, *args, **kwargs):
            pytest.fail("Changed remote must be rejected before preparing result")

    class Journal:
        path = tmp_path / "journal"

        @contextmanager
        def locked(self):
            yield

        def read(self):
            return None

    runner = SyncExecutor(Store(), tmp_path / "profile", Journal(), binding="fixture-profile")
    identity = execution_identity(
        inputs,
        reviewed(inputs),
        runner.profile_home,
        Store.repo_url,
        Store.branch,
        "fixture-profile",
    )
    with pytest.raises(ExecutionError, match="remote"):
        runner.execute(
            inputs,
            reviewed(inputs),
            approved_identity=identity,
            approved_rules=inputs.local.rules,
            writers_paused=True,
        )


def test_missing_memory_guard_blocks_whole_batch():
    from hermes_agent_sync.execution import ExecutionError, SyncExecutor
    from hermes_agent_sync.snapshot import FileSnapshot

    runner = object.__new__(SyncExecutor)
    runner.memory_guard = None
    before = FileSnapshot("memories/USER.md", b"old", 0o100644)
    after = FileSnapshot("memories/USER.md", b"new", 0o100644)
    with pytest.raises(ExecutionError, match="guard"):
        runner._memory("memories/USER.md", before, after, {})


def test_memory_policy_receives_exact_reviewed_bytes_and_host_approval():
    from hermes_agent_sync.execution import SyncExecutor
    from hermes_agent_sync.snapshot import FileSnapshot

    calls = []

    class Guard:
        def validate(self, *args, **kwargs):
            calls.append((args, kwargs))

    runner = object.__new__(SyncExecutor)
    runner.memory_guard = Guard()
    before = FileSnapshot("memories/USER.md", b"old", 0o100644)
    after = FileSnapshot("memories/USER.md", b"new", 0o100644)
    evidence = object()
    runner._memory("memories/USER.md", before, after, {"memories/USER.md": evidence})
    assert calls == [(("memories/USER.md", before, after), {"approval": evidence})]


def test_execution_rejects_storage_inside_selected_content(tmp_path):
    from hermes_agent_sync.execution import ExecutionError, SyncExecutor

    class Store:
        repo_url, branch = "https://example.invalid/repo", "master"
        path = tmp_path / "profile/skills/cache"

    class Journal:
        path = tmp_path / "journal"

    with pytest.raises(ExecutionError, match="storage"):
        SyncExecutor(Store(), tmp_path / "profile", Journal(), binding="fixture-profile")


def test_forged_prepared_snapshot_cannot_disagree_with_reviewed_comparison():
    from hermes_agent_sync.execution import ExecutionError, _targets

    original = prepared()
    other = prepared(b=b"different reviewed snapshot")
    forged = replace(original, local=other.local)
    with pytest.raises(ExecutionError, match="comparison"):
        _targets(forged, reviewed(original), "fixture-profile", ())


def test_noop_derives_complete_unchanged_state_not_empty_review_output():
    from hermes_agent_sync.execution import _targets

    inputs = prepared(b=b"same", c=b"same")
    assert _targets(inputs, reviewed(inputs), "fixture-profile", ())["SOUL.md"].data == b"same"
