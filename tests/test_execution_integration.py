"""Actual files, durable journals and local Git; review responses are artificial."""

import json

import pytest

from hermes_agent_sync.comparison import prepare_comparison
from hermes_agent_sync.execution import (
    ExecutionError,
    RecoveryRequired,
    SyncExecutor,
    execution_identity,
)
from hermes_agent_sync.git_store import GitError, GitStore
from hermes_agent_sync.merging import build_merge_plan
from hermes_agent_sync.review import review_plan
from hermes_agent_sync.safe_io import JournalStore
from hermes_agent_sync.selection import SelectionRules


class ArtificialReviewer:
    def complete(self, request):
        return json.dumps(
            {
                "request_id": request.request_id,
                "decisions": [
                    {
                        "path": path,
                        "action": "accept",
                        "text": None,
                        "mode": None,
                        "question": "",
                        "reason": "Artificial test decision.",
                    }
                    for path in request.paths
                ],
            }
        )


def setup(
    tmp_path, git_repositories, git_run, *, local=b"local", remote=b"remote", paths=("SOUL.md",)
):
    left = git_repositories["left"]
    rules = SelectionRules(paths)
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: " + json.dumps(list(paths)) + "\n"
    )
    for path in paths:
        target = left / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(remote)
    (left / "unselected.txt").write_bytes(b"do not drop")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Synthetic profile data")
    git_run(left, "push", "origin", "master")
    profile = tmp_path / "profile"
    profile.mkdir()
    for path in paths:
        target = profile / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if local is not None:
            target.write_bytes(local)
    store = GitStore(tmp_path / "cache", str(git_repositories["remote"]), "master", allow_file=True)
    store.fetch()
    # Establish a fixture baseline so one-sided changes have deterministic candidates.
    baseline = store.fetch()
    store.acknowledge(baseline, paths, expected_commit=None)
    if local != remote:
        # Local-only fixture change, or remote-only fixture by making old content match local.
        pass
    journal = JournalStore(tmp_path / "journal")
    runner = SyncExecutor(store, profile, journal, binding="fixture-profile/repo/master")
    return runner, profile, left, rules


def prepare(runner, profile, rules):
    inputs = prepare_comparison(runner.store, profile, approved_rules=rules)
    reviewed = review_plan(
        build_merge_plan(inputs.comparison), ArtificialReviewer(), binding=runner.binding
    )
    identity = execution_identity(
        inputs, reviewed, profile, runner.store.repo_url, runner.store.branch, runner.binding
    )
    return inputs, reviewed, identity


def run(runner, inputs, reviewed, identity, rules):
    return runner.execute(
        inputs, reviewed, approved_identity=identity, approved_rules=rules, writers_paused=True
    )


def test_actual_local_change_publishes_and_acknowledges(tmp_path, git_repositories, git_run):
    runner, profile, left, rules = setup(tmp_path, git_repositories, git_run)
    inputs, reviewed, identity = prepare(runner, profile, rules)
    result = run(runner, inputs, reviewed, identity, rules)
    assert result.status == "completed"
    assert runner.store.baseline().commit == result.commit
    assert git_run(git_repositories["remote"], "show", f"{result.commit}:SOUL.md") == "local"
    assert (
        git_run(git_repositories["remote"], "show", f"{result.commit}:unselected.txt")
        == "do not drop"
    )
    with runner.journal.locked():
        assert runner.journal.read() is None
    assert (profile / "SOUL.md").read_bytes() == b"local"


def test_actual_remote_download_creates_no_empty_commit(tmp_path, git_repositories, git_run):
    runner, profile, left, rules = setup(
        tmp_path, git_repositories, git_run, local=b"old", remote=b"old"
    )
    (left / "SOUL.md").write_bytes(b"download")
    git_run(left, "add", "SOUL.md")
    git_run(left, "commit", "-m", "Synthetic remote update")
    git_run(left, "push", "origin", "master")
    inputs, reviewed, identity = prepare(runner, profile, rules)
    result = run(runner, inputs, reviewed, identity, rules)
    assert result.commit == inputs.fetched_commit
    assert (profile / "SOUL.md").read_bytes() == b"download"
    assert git_run(git_repositories["remote"], "rev-parse", "refs/heads/master") == result.commit


def test_actual_noop_rechecks_and_acknowledges_without_new_commit(
    tmp_path, git_repositories, git_run
):
    runner, profile, left, rules = setup(
        tmp_path, git_repositories, git_run, local=b"same", remote=b"same"
    )
    inputs, reviewed, identity = prepare(runner, profile, rules)
    assert reviewed.status == "no-op"
    result = run(runner, inputs, reviewed, identity, rules)
    assert result.commit == inputs.fetched_commit
    assert (profile / "SOUL.md").read_bytes() == b"same"


def test_actual_mutation_after_review_blocks_apply(tmp_path, git_repositories, git_run):
    runner, profile, left, rules = setup(tmp_path, git_repositories, git_run)
    inputs, reviewed, identity = prepare(runner, profile, rules)
    (profile / "SOUL.md").write_bytes(b"later")
    baseline = runner.store.baseline()
    with pytest.raises(ExecutionError, match="local"):
        run(runner, inputs, reviewed, identity, rules)
    assert (profile / "SOUL.md").read_bytes() == b"later"
    assert runner.store.baseline() == baseline


def test_actual_lost_push_response_is_reconciled(tmp_path, git_repositories, git_run, monkeypatch):
    runner, profile, left, rules = setup(tmp_path, git_repositories, git_run)
    inputs, reviewed, identity = prepare(runner, profile, rules)
    publish = runner.store.publish

    def lose(commit, *, expected_remote):
        publish(commit, expected_remote=expected_remote)
        raise GitError("Synthetic lost response")

    monkeypatch.setattr(runner.store, "publish", lose)
    assert run(runner, inputs, reviewed, identity, rules).status == "completed"


def test_remote_preflight_race_can_explicitly_restore_without_reset(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, left, rules = setup(tmp_path, git_repositories, git_run)
    inputs, reviewed, identity = prepare(runner, profile, rules)
    publish = runner.store.publish

    def advance(commit, *, expected_remote):
        (left / "new-unselected.txt").write_bytes(b"concurrent remote update")
        git_run(left, "add", "new-unselected.txt")
        git_run(left, "commit", "-m", "Concurrent synthetic update")
        git_run(left, "push", "origin", "master")
        return publish(commit, expected_remote=expected_remote)

    monkeypatch.setattr(runner.store, "publish", advance)
    with pytest.raises(RecoveryRequired, match="advanced"):
        run(runner, inputs, reviewed, identity, rules)
    tip = git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
    with runner.journal.locked():
        assert runner.journal.read()["stage"] == "rejected"
    result = runner.recover(
        action="restore", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "restored"
    assert (profile / "SOUL.md").read_bytes() == b"local"
    assert git_run(git_repositories["remote"], "rev-parse", "refs/heads/master") == tip


def test_actual_restart_after_acknowledgement_preserves_new_local_edit(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, left, rules = setup(tmp_path, git_repositories, git_run)
    inputs, reviewed, identity = prepare(runner, profile, rules)
    clear = runner.journal.clear
    monkeypatch.setattr(
        runner.journal, "clear", lambda: (_ for _ in ()).throw(RuntimeError("Synthetic crash"))
    )
    with pytest.raises(RecoveryRequired):
        run(runner, inputs, reviewed, identity, rules)
    (profile / "SOUL.md").write_bytes(b"post-sync edit")
    monkeypatch.setattr(runner.journal, "clear", clear)
    result = runner.recover(
        action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "completed"
    assert (profile / "SOUL.md").read_bytes() == b"post-sync edit"


class SyntheticProcessDeath(BaseException):
    """Bypass normal exception reconciliation, like process death at a seam."""


def restart(runner, profile):
    """Reopen actual persisted Git and journal state, with no coordinator reuse."""
    store = GitStore(runner.store.path, runner.store.repo_url, runner.store.branch, allow_file=True)
    return SyncExecutor(store, profile, JournalStore(runner.journal.path), binding=runner.binding)


def test_actual_post_push_death_restarts_without_republishing_exact_result(
    tmp_path, git_repositories, git_run, monkeypatch
):
    runner, profile, left, rules = setup(tmp_path, git_repositories, git_run)
    inputs, reviewed, identity = prepare(runner, profile, rules)
    baseline = runner.store.baseline()
    publications, acknowledgements = [], []
    publish, acknowledge = GitStore.publish, GitStore.acknowledge
    write = runner.journal.write

    def count_publish(store, commit, *, expected_remote):
        publications.append(commit)
        return publish(store, commit, expected_remote=expected_remote)

    def die_before_published_record(record):
        if record["stage"] == "published":
            raise SyntheticProcessDeath("Synthetic death after real push before durable record")
        write(record)

    monkeypatch.setattr(GitStore, "publish", count_publish)
    monkeypatch.setattr(runner.journal, "write", die_before_published_record)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    with runner.journal.locked():
        saved = runner.journal.read()
    exact = saved["result"]
    assert exact != inputs.fetched_commit
    assert saved["stage"] == "pushing"
    assert runner.store.is_published(exact)
    assert runner.store.baseline() == baseline
    assert publications == [exact]

    # Real remote advancement retains the exact reviewed result as an ancestor.
    git_run(left, "fetch", "origin")
    git_run(left, "merge", "--ff-only", "origin/master")
    (left / "later.txt").write_bytes(b"later remote work")
    git_run(left, "add", "later.txt")
    git_run(left, "commit", "-m", "Synthetic later remote work")
    git_run(left, "push", "origin", "master")
    tip = git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
    assert tip != exact
    (profile / "SOUL.md").write_bytes(b"postcrash local edit")

    first = restart(runner, profile)

    # Recovery holds the journal lock already; inspect the record without relocking.
    def die_before_ack_unlocked(*args, **kwargs):
        assert first.journal.read()["stage"] == "published"
        raise SyntheticProcessDeath("Synthetic death before acknowledgement")

    monkeypatch.setattr(first.store, "acknowledge", die_before_ack_unlocked)
    with pytest.raises(SyntheticProcessDeath):
        first.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    with first.journal.locked():
        assert first.journal.read()["stage"] == "published"
    assert first.store.baseline() == baseline

    def count_ack(store, commit, observed_paths, *, expected_commit):
        acknowledge(store, commit, observed_paths, expected_commit=expected_commit)
        acknowledgements.append(commit)

    monkeypatch.setattr(GitStore, "acknowledge", count_ack)
    second = restart(first, profile)
    result = second.recover(
        action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
    )
    assert result.status == "completed"
    assert result.commit == exact
    assert second.store.baseline().commit == exact
    assert second.store.baseline().observed_paths == ("SOUL.md",)
    assert publications == acknowledgements == [exact]
    assert (profile / "SOUL.md").read_bytes() == b"postcrash local edit"
    assert git_run(git_repositories["remote"], "rev-parse", "refs/heads/master") == tip
    with second.journal.locked():
        assert second.journal.read() is None
    with pytest.raises(RecoveryRequired, match="No unfinished"):
        second.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert publications == acknowledgements == [exact]


def prepare_actual_merge(tmp_path, git_repositories, git_run, *, paths=("SOUL.md",)):
    """Real three-way merge; synthetic independent edits differ on both sides."""
    before = b"head\nmiddle\ntail\n"
    local = b"local head\nmiddle\ntail\n"
    remote = b"head\nmiddle\nremote tail\n"
    merged = b"local head\nmiddle\nremote tail\n"
    runner, profile, left, rules = setup(
        tmp_path, git_repositories, git_run, local=before, remote=before, paths=paths
    )
    for path in paths:
        (profile / path).write_bytes(local)
        (left / path).write_bytes(remote)
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Synthetic independent remote edit")
    git_run(left, "push", "origin", "master")
    inputs, reviewed, identity = prepare(runner, profile, rules)
    assert reviewed.status == "ready"
    assert all(item.result.data == merged for item in reviewed.outcomes)
    assert merged not in (local, remote)
    return runner, profile, rules, inputs, reviewed, identity, local, merged


@pytest.mark.parametrize("action", ["continue", "restore"])
def test_actual_durable_applied_user_revert_is_not_reapplied(
    tmp_path, git_repositories, git_run, monkeypatch, action
):
    runner, profile, rules, inputs, reviewed, identity, local, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run
    )
    baseline = runner.store.baseline()

    def die_before_publish(record):
        assert record["stage"] == "applied"
        raise SyntheticProcessDeath("Synthetic death after durable applied record")

    monkeypatch.setattr(runner, "_publish", die_before_publish)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    assert (profile / "SOUL.md").read_bytes() == merged
    with runner.journal.locked():
        saved = runner.journal.read()
    assert saved["stage"] == "applied"
    assert saved["result"] != saved["fetched"]
    assert not runner.store.is_published(saved["result"])
    (profile / "SOUL.md").write_bytes(local)
    unchanged_stat = write_state(profile / "SOUL.md")
    fresh = restart(runner, profile)
    if action == "continue":
        with pytest.raises(RecoveryRequired, match="newer edit"):
            fresh.recover(
                action=action, approved_identity=identity, approved_rules=rules, writers_paused=True
            )
        with fresh.journal.locked():
            assert fresh.journal.read() == saved
    else:
        # Explicit restore may accept the user's already-restored original, without writing.
        result = fresh.recover(
            action=action, approved_identity=identity, approved_rules=rules, writers_paused=True
        )
        assert result.status == "restored"
        with fresh.journal.locked():
            assert fresh.journal.read() is None
    assert (profile / "SOUL.md").read_bytes() == local
    assert write_state(profile / "SOUL.md") == unchanged_stat
    assert fresh.store.baseline() == baseline
    assert (
        git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
        == inputs.fetched_commit
    )


@pytest.mark.parametrize("action", ["continue", "restore"])
def test_actual_per_path_durable_progress_detects_revert_during_applying(
    tmp_path, git_repositories, git_run, monkeypatch, action
):
    paths = ("SOUL.md", "skills/x/SKILL.md")
    runner, profile, rules, inputs, reviewed, identity, local, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run, paths=paths
    )
    baseline = runner.store.baseline()
    write = runner.journal.write

    def die_after_first_saved(record):
        write(record)
        if record["stage"] == "applying" and (profile / paths[0]).read_bytes() == merged:
            raise SyntheticProcessDeath("Synthetic death after first path progress is durable")

    monkeypatch.setattr(runner.journal, "write", die_after_first_saved)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    assert (profile / paths[0]).read_bytes() == merged
    assert (profile / paths[1]).read_bytes() == local
    with runner.journal.locked():
        saved = runner.journal.read()
    assert saved["stage"] == "applying"
    (profile / paths[0]).write_bytes(local)
    unchanged_stats = [write_state(profile / path) for path in paths]
    fresh = restart(runner, profile)
    if action == "continue":
        with pytest.raises(RecoveryRequired, match="newer edit"):
            fresh.recover(
                action=action, approved_identity=identity, approved_rules=rules, writers_paused=True
            )
        with fresh.journal.locked():
            assert fresh.journal.read() == saved
    else:
        result = fresh.recover(
            action=action, approved_identity=identity, approved_rules=rules, writers_paused=True
        )
        assert result.status == "restored"
    assert all((profile / path).read_bytes() == local for path in paths)
    assert [write_state(profile / path) for path in paths] == unchanged_stats
    assert fresh.store.baseline() == baseline
    assert (
        git_run(git_repositories["remote"], "rev-parse", "refs/heads/master")
        == inputs.fetched_commit
    )


def write_state(path):
    stat = path.stat()
    return stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def test_actual_recovery_saves_each_applied_path_before_next_restart(
    tmp_path, git_repositories, git_run, monkeypatch
):
    paths = ("SOUL.md", "skills/x/SKILL.md")
    runner, profile, rules, inputs, reviewed, identity, local, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run, paths=paths
    )
    baseline = runner.store.baseline()
    write = runner.journal.write

    def die_after_applying_record(record):
        write(record)
        if record["stage"] == "applying":
            raise SyntheticProcessDeath("Synthetic death before first application")

    monkeypatch.setattr(runner.journal, "write", die_after_applying_record)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    fresh = restart(runner, profile)
    recovery_write = fresh.journal.write

    def die_after_recovery_save(record):
        recovery_write(record)
        if record["stage"] == "applying" and (profile / paths[0]).read_bytes() == merged:
            raise SyntheticProcessDeath("Synthetic recovery death after first path save")

    monkeypatch.setattr(fresh.journal, "write", die_after_recovery_save)
    with pytest.raises(SyntheticProcessDeath):
        fresh.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert (profile / paths[0]).read_bytes() == merged
    assert (profile / paths[1]).read_bytes() == local
    (profile / paths[0]).write_bytes(local)
    second = restart(fresh, profile)
    with pytest.raises(RecoveryRequired, match="newer edit"):
        second.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert all((profile / path).read_bytes() == local for path in paths)
    assert second.store.baseline() == baseline


def test_actual_inflight_apply_without_progress_does_not_guess_reverted_before_bytes(
    tmp_path, git_repositories, git_run, monkeypatch
):
    from hermes_agent_sync.safe_io import LockedProfile

    runner, profile, rules, inputs, reviewed, identity, local, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run
    )
    baseline = runner.store.baseline()
    apply = LockedProfile.apply

    def die_after_replace(locked, path, expected, desired):
        apply(locked, path, expected, desired)
        raise SyntheticProcessDeath("Synthetic death after replacement before progress record")

    monkeypatch.setattr(LockedProfile, "apply", die_after_replace)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    assert (profile / "SOUL.md").read_bytes() == merged
    monkeypatch.setattr(LockedProfile, "apply", apply)
    (profile / "SOUL.md").write_bytes(local)
    fresh = restart(runner, profile)
    with pytest.raises(RecoveryRequired, match="inspect"):
        fresh.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert (profile / "SOUL.md").read_bytes() == local
    assert fresh.store.baseline() == baseline


def test_actual_recovery_from_prepared_marks_inflight_before_first_write(
    tmp_path, git_repositories, git_run, monkeypatch
):
    from hermes_agent_sync.safe_io import LockedProfile

    runner, profile, rules, inputs, reviewed, identity, local, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run
    )
    write = runner.journal.write

    def die_after_prepared(record):
        write(record)
        raise SyntheticProcessDeath("Synthetic death after initial prepared journal")

    monkeypatch.setattr(runner.journal, "write", die_after_prepared)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    fresh = restart(runner, profile)
    apply = LockedProfile.apply

    def die_after_replace(locked, path, expected, desired):
        apply(locked, path, expected, desired)
        raise SyntheticProcessDeath("Synthetic recovery death before path completion record")

    monkeypatch.setattr(LockedProfile, "apply", die_after_replace)
    with pytest.raises(SyntheticProcessDeath):
        fresh.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert (profile / "SOUL.md").read_bytes() == merged
    monkeypatch.setattr(LockedProfile, "apply", apply)
    (profile / "SOUL.md").write_bytes(local)
    second = restart(fresh, profile)
    with pytest.raises(RecoveryRequired, match="inspect"):
        second.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert (profile / "SOUL.md").read_bytes() == local
    assert second.store.baseline().commit == inputs.baseline_commit


def test_actual_recovery_records_observed_after_before_next_file_write(
    tmp_path, git_repositories, git_run, monkeypatch
):
    from hermes_agent_sync.safe_io import LockedProfile

    paths = ("SOUL.md", "skills/x/SKILL.md")
    runner, profile, rules, inputs, reviewed, identity, local, merged = prepare_actual_merge(
        tmp_path, git_repositories, git_run, paths=paths
    )
    apply = LockedProfile.apply

    def die_after_replace(locked, path, expected, desired):
        apply(locked, path, expected, desired)
        raise SyntheticProcessDeath("Synthetic death before completion progress")

    monkeypatch.setattr(LockedProfile, "apply", die_after_replace)
    with pytest.raises(SyntheticProcessDeath):
        run(runner, inputs, reviewed, identity, rules)
    assert (profile / paths[0]).read_bytes() == merged
    assert (profile / paths[1]).read_bytes() == local
    fresh = restart(runner, profile)
    with pytest.raises(SyntheticProcessDeath):
        fresh.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert all((profile / path).read_bytes() == merged for path in paths)
    monkeypatch.setattr(LockedProfile, "apply", apply)
    (profile / paths[0]).write_bytes(local)
    second = restart(fresh, profile)
    with pytest.raises(RecoveryRequired, match="newer edit"):
        second.recover(
            action="continue", approved_identity=identity, approved_rules=rules, writers_paused=True
        )
    assert (profile / paths[0]).read_bytes() == local
    assert second.store.baseline().commit == inputs.baseline_commit
