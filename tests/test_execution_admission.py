"""Mutation admission encloses real IO, rather than returning a stale ticket."""

from contextlib import contextmanager

import pytest
from test_execution_integration import prepare, run
from test_execution_integration import setup as git_setup
from test_execution_policy import setup

from hermes_agent_sync.execution import ExecutionError
from hermes_agent_sync.safe_io import LockedProfile


def test_each_real_file_apply_is_inside_exact_mutation_scope(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    inside = []
    scopes = []
    applied = []

    @contextmanager
    def admission(kind, details):
        scopes.append((kind, details))
        inside.append((kind, details))
        try:
            yield
        finally:
            inside.pop()

    real_apply = LockedProfile.apply

    def apply(self, path, before, after):
        applied.append((path, list(inside)))
        return real_apply(self, path, before, after)

    runner.mutation_scope = admission
    monkeypatch.setattr(LockedProfile, "apply", apply)
    result = runner.execute(
        prepared,
        review,
        approved_identity=identity,
        approved_rules=prepared.local.rules,
        writers_paused=True,
    )
    assert result.status == "completed"
    assert [path for path, _ in applied] == list(paths)
    assert len(scopes) == len(paths)
    for path, observed in applied:
        assert len(observed) == 1, "Actual file apply escaped mutation admission"
        kind, details = observed[0]
        assert kind == "file"
        assert details["path"] == path
        assert details["before"].data == b"old"
        assert details["after"].data == b"new"
    assert inside == []
    assert all((profile / path).read_bytes() == b"new" for path in paths)


@pytest.mark.parametrize("action", ["continue", "restore"])
def test_recovery_file_effect_uses_exact_admission_scope(tmp_path, monkeypatch, action):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)

    def interrupt(path, before, after):
        if path == paths[1]:
            raise ExecutionError("Fixture stop before second file")

    runner.before_write = interrupt
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert (profile / paths[0]).read_bytes() == b"new"
    assert (profile / paths[1]).read_bytes() == b"old"
    runner.before_write = None
    inside, effects = [], []

    @contextmanager
    def admission(kind, details):
        inside.append((kind, details))
        try:
            yield
        finally:
            inside.pop()

    real_apply = LockedProfile.apply

    def apply(self, path, before, after):
        effects.append((path, before, after, list(inside)))
        return real_apply(self, path, before, after)

    runner.mutation_scope = admission
    monkeypatch.setattr(LockedProfile, "apply", apply)
    result = runner.recover(
        action=action,
        approved_identity=identity,
        approved_rules=prepared.local.rules,
        writers_paused=True,
    )
    assert result.status == ("completed" if action == "continue" else "restored")
    assert len(effects) == 1
    path, before, after, observed = effects[0]
    assert observed == [("file", {"path": path, "before": before, "after": after})]
    assert inside == []


def test_actual_git_push_is_inside_exact_mutation_scope(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, _, rules = git_setup(tmp_path, git_repositories, git_run)
    prepared, review, identity = prepare(runner, profile, rules)
    inside, pushes = [], []

    @contextmanager
    def admission(kind, details):
        inside.append((kind, details))
        try:
            yield
        finally:
            inside.pop()

    real_git = runner.store._git

    def git(*args, **kwargs):
        if args and args[0] == "push":
            pushes.append(list(inside))
        return real_git(*args, **kwargs)

    runner.mutation_scope = admission
    monkeypatch.setattr(runner.store, "_git", git)
    result = run(runner, prepared, review, identity, rules)
    assert pushes == [
        [("push", {"commit": result.commit, "expected_remote": prepared.fetched_commit})]
    ]
    assert git_run(git_repositories["remote"], "show", f"{result.commit}:SOUL.md") == "local"


def test_policy_is_rechecked_after_waiting_for_file_admission(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    enabled = True
    effects = []

    @contextmanager
    def admission(kind, details):
        nonlocal enabled
        enabled = False  # Policy was revoked while acquiring admission.
        yield

    def policy(path, before, after):
        if not enabled:
            raise ExecutionError("Fixture policy revoked while waiting")

    real_apply = LockedProfile.apply

    def apply(self, path, before, after):
        effects.append(path)
        return real_apply(self, path, before, after)

    runner.mutation_scope = admission
    runner.before_write = policy
    monkeypatch.setattr(LockedProfile, "apply", apply)
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert effects == []
    assert all((profile / path).read_bytes() == b"old" for path in paths)
    assert runner.journal.read()["applying_path"] is None


def test_started_file_can_finish_but_no_next_file_starts_after_stop(tmp_path, monkeypatch):
    runner, prepared, review, identity, profile, paths = setup(tmp_path)
    stopped = False
    inside = False
    effects = []

    @contextmanager
    def admission(kind, details):
        nonlocal inside
        if stopped:
            raise ExecutionError("Fixture stop was already observed")
        inside = True
        try:
            yield
        finally:
            inside = False

    real_apply = LockedProfile.apply

    def apply(self, path, before, after):
        nonlocal stopped
        effects.append((path, inside))
        stopped = True  # The admitted operation has started, not merely got a ticket.
        return real_apply(self, path, before, after)

    runner.mutation_scope = admission
    monkeypatch.setattr(LockedProfile, "apply", apply)
    with pytest.raises(ExecutionError):
        runner.execute(
            prepared,
            review,
            approved_identity=identity,
            approved_rules=prepared.local.rules,
            writers_paused=True,
        )
    assert effects == [(paths[0], True)]
    assert (profile / paths[0]).read_bytes() == b"new"
    assert (profile / paths[1]).read_bytes() == b"old"
    assert runner.journal.read()["applied_paths"] == [paths[0]]
    assert runner.journal.read()["applying_path"] is None
    assert inside is False


def test_push_admission_denial_is_known_nonpublication(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, _, rules = git_setup(tmp_path, git_repositories, git_run)
    prepared, review, identity = prepare(runner, profile, rules)
    pushes = []

    @contextmanager
    def admission(kind, details):
        raise ExecutionError("Fixture denied push admission")
        yield  # pragma: no cover - context manager intentionally never admits.

    real_git = runner.store._git

    def git(*args, **kwargs):
        if args and args[0] == "push":
            pushes.append(args)
        return real_git(*args, **kwargs)

    runner.mutation_scope = admission
    monkeypatch.setattr(runner.store, "_git", git)
    with pytest.raises(ExecutionError):
        run(runner, prepared, review, identity, rules)
    assert pushes == []
    record = runner.journal.read()
    assert record["stage"] == "applied"
    assert record["publish_started"] is False
    assert (
        git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
        == prepared.fetched_commit
    )
