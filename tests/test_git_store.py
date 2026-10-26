"""Real Git transport and immutable object storage, using disposable repositories."""

import pytest


@pytest.fixture
def shared(git_repositories, git_run):
    left = git_repositories["left"]
    (left / "sync.yaml").write_text(
        'version: 1\nskip-symlinks: true\ninclude: ["**"]\nexclude: []\n'
    )
    (left / "SOUL.md").write_bytes(b"shared soul\n")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Shared profile")
    git_run(left, "push", "origin", "master")
    return git_repositories


def store_for(tmp_path, shared):
    from hermes_agent_sync.git_store import GitStore

    return GitStore(tmp_path / "cache.git", str(shared["remote"]), "master", allow_file=True)


def test_fetch_pins_exact_remote_commit_without_checkout(tmp_path, shared, git_run):
    store = store_for(tmp_path, shared)
    expected = git_run(shared["left"], "rev-parse", "HEAD")
    assert store.fetch() == expected
    assert git_run(store.path, "rev-parse", "refs/profile-sync/fetched") == expected
    assert git_run(store.path, "rev-parse", "--is-bare-repository") == "true"
    assert not (store.path / "SOUL.md").exists()


def test_committed_rules_and_snapshot_preserve_binary_executable_and_scope(
    tmp_path, shared, git_run
):
    from hermes_agent_sync.selection import SelectionRules

    left = shared["left"]
    (left / "payload").write_bytes(b"\x00\xffbinary\r\n")
    (left / "payload").chmod(0o755)
    (left / "notes").mkdir()
    (left / "notes" / "ok.md").write_text("nested")
    (left / "secrets.env").write_text("must not read")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Binary executable")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    assert rules == SelectionRules(("**",))
    snapshot = store.snapshot(commit, rules, approved_rules=rules)
    files = {item.path: item for item in snapshot.files}
    assert set(files) == {"SOUL.md", "payload", "notes/ok.md"}
    assert files["payload"].data == b"\x00\xffbinary\r\n"
    assert files["payload"].mode == 0o100755
    assert files["SOUL.md"].mode == 0o100644
    assert snapshot.status("sync.yaml") == "skipped"
    assert snapshot.status("secrets.env") == "skipped"
    assert snapshot.status("absent.md") == "missing"
    assert "notes" in snapshot.directories


def test_acknowledged_baseline_is_pinned_persistent_and_separate_from_fetch(
    tmp_path, shared, git_run
):
    from hermes_agent_sync.git_store import Baseline, GitStore

    store = store_for(tmp_path, shared)
    first = store.fetch()
    assert store.baseline() is None
    store.acknowledge(first, ("SOUL.md", "absent.md"), expected_commit=None)
    assert store.baseline() == Baseline(first, ("SOUL.md", "absent.md"))
    assert git_run(store.path, "rev-parse", "refs/profile-sync/base") == first
    reopened = GitStore(store.path, str(shared["remote"]), "master", allow_file=True)
    assert reopened.baseline() == store.baseline()
    (shared["left"] / "SOUL.md").write_text("new content")
    git_run(shared["left"], "commit", "-am", "Next data")
    git_run(shared["left"], "push", "origin", "master")
    second = reopened.fetch()
    assert second != first
    assert reopened.baseline() == Baseline(first, ("SOUL.md", "absent.md"))
    reopened.acknowledge(second, ("SOUL.md",), expected_commit=first)
    git_run(store.path, "gc", "--prune=now")
    assert store.baseline() == Baseline(second, ("SOUL.md",))


def test_remote_history_rewrite_requires_rebootstrap_and_preserves_baseline(
    tmp_path, shared, git_run
):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    original = store.fetch()
    store.acknowledge(original, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, original)
    pins = store._transaction_refs(store._transaction_prefix(_TX))
    left = shared["left"]
    git_run(left, "checkout", "--orphan", "replacement")
    git_run(left, "commit", "-m", "Unrelated shared history")
    git_run(left, "push", "--force", "origin", "HEAD:master")
    with pytest.raises(GitError, match="rebootstrap"):
        store.fetch()
    assert store.baseline().commit == original
    assert git_run(store.path, "rev-parse", "refs/profile-sync/fetched") == original
    assert store._transaction_refs(store._transaction_prefix(_TX)) == pins
    assert result in pins.values()


@pytest.mark.parametrize(
    "key,value",
    [
        ("url.ext::sh -c forbidden.insteadOf", "/"),
        ("core.sshCommand", "forbidden-command"),
        ("include.path", "/untrusted/config"),
    ],
)
def test_existing_cache_rejects_unexpected_local_configuration(
    tmp_path, shared, git_run, key, value
):
    from hermes_agent_sync.git_store import GitError, GitStore

    store = store_for(tmp_path, shared)
    git_run(store.path, "config", "--local", key, value)
    with pytest.raises(GitError, match="configuration"):
        GitStore(store.path, str(shared["remote"]), "master", allow_file=True)


def test_fetch_rejects_internal_config_destination_changes_after_open(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    git_run(store.path, "config", "--local", "profile-sync.url", "/different.git")
    with pytest.raises(GitError, match="destination"):
        store.fetch()


def test_broken_baseline_reference_is_not_first_use(tmp_path, shared):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    store.fetch()
    target = store.path / "refs/profile-sync/base"
    target.write_text("not-an-object\n")
    with pytest.raises(GitError):
        store.baseline()


def test_global_auth_helper_survives_without_global_url_rewrites(tmp_path, shared, git_run):
    store = store_for(tmp_path, shared)
    git_run(shared["left"], "config", "--global", "credential.helper", "test-helper")
    git_run(shared["left"], "config", "--global", "url.ext::evil.insteadOf", str(shared["remote"]))
    from hermes_agent_sync.git_store import GitStore

    reopened = GitStore(store.path, str(shared["remote"]), "master", allow_file=True)
    assert reopened._git("config", "--get-all", "credential.helper").strip() == b"test-helper"
    assert reopened.fetch()


def test_https_empty_userinfo_is_rejected_without_echoing_destination(tmp_path):
    from hermes_agent_sync.git_store import GitError, GitStore

    with pytest.raises(GitError) as caught:
        GitStore(tmp_path / "cache", "https://@example.invalid/repo", "master")
    assert "example.invalid" not in str(caught.value)


def test_inherited_global_config_redirection_is_rejected(tmp_path, monkeypatch):
    from hermes_agent_sync.git_store import GitError, GitStore

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "untrusted-config"))
    with pytest.raises(GitError, match="overrides"):
        GitStore(tmp_path / "cache", "https://example.invalid/repo", "master")


def test_duplicate_baseline_metadata_keys_fail_closed(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    store.acknowledge(commit, ("SOUL.md",), expected_commit=None)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        '{"version":0,"version":1,"commit":"' + commit + '","observed_paths":["SOUL.md"]}'
    )
    oid = git_run(store.path, "hash-object", "-w", str(metadata))
    git_run(store.path, "update-ref", "refs/profile-sync/observed", oid)
    with pytest.raises(GitError, match="metadata"):
        store.baseline()


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid/repo",
        "ext::sh -c evil",
        "file:///tmp/repo",
        "/tmp/repo",
        "https://user:secret@example.invalid/repo",
        "https://example.invalid/repo?token=secret",
        "https://example.invalid/repo#secret",
        "ssh://root@example.invalid/repo",
        "ssh://git:secret@example.invalid/repo",
        "git@-oProxyCommand=evil:repo",
        "--upload-pack=evil",
        "https://example.invalid/\nsecret",
        "",
        "git@example.invalid:",
    ],
)
def test_invalid_destinations_fail_without_leaking_input(tmp_path, url):
    from hermes_agent_sync.git_store import GitError, GitStore

    with pytest.raises(GitError) as caught:
        GitStore(tmp_path / "cache", url, "master")
    assert "secret" not in str(caught.value)
    assert "example.invalid" not in str(caught.value)
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "branch",
    ["", "-x", "HEAD", "refs/heads/master", "../x", "x:y", "a b", "x..y", "x.lock", "x@{y", "a\nb"],
)
def test_invalid_branches_are_rejected(tmp_path, branch):
    from hermes_agent_sync.git_store import GitError, GitStore

    with pytest.raises(GitError):
        GitStore(tmp_path / "cache", "https://example.invalid/repo", branch)
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "url",
    [
        "https://example.invalid/private.git",
        "ssh://git@example.invalid/team/repo.git",
        "git@example.invalid:team/repo.git",
    ],
)
def test_valid_production_destinations_construct_without_network(tmp_path, url):
    from hermes_agent_sync.git_store import GitStore

    assert GitStore(tmp_path / "cache", url, "team/main").branch == "team/main"


@pytest.mark.parametrize(
    "value",
    [
        "HEAD",
        "master",
        "refs/heads/master",
        "-x",
        "a" * 39,
        "A" * 40,
        "a" * 41,
        "a" * 40 + "^{commit}",
        "0" * 40,
    ],
)
def test_public_commit_inputs_must_be_existing_full_commit_ids(tmp_path, shared, value):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.selection import SelectionRules

    store = store_for(tmp_path, shared)
    store.fetch()
    rules = SelectionRules(("**",))
    with pytest.raises(GitError):
        store.read_rules(value)
    with pytest.raises(GitError):
        store.snapshot(value, rules, approved_rules=rules)
    with pytest.raises(GitError):
        store.acknowledge(value, (), expected_commit=None)


@pytest.mark.parametrize(
    "name",
    [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_REPLACE_REF_BASE",
        "GIT_GRAFT_FILE",
        "GIT_SHALLOW_FILE",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_CONFIG_SYSTEM",
    ],
)
def test_inherited_repository_overrides_are_rejected(tmp_path, monkeypatch, name):
    from hermes_agent_sync.git_store import GitError, GitStore

    monkeypatch.setenv(name, "untrusted")
    with pytest.raises(GitError, match="overrides"):
        GitStore(tmp_path / "cache", "https://example.invalid/repo", "master")


def test_cache_ownership_destination_and_symlink_checks(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError, GitStore

    remote = str(shared["remote"])
    store = store_for(tmp_path, shared)
    for path, url, branch in [
        (shared["left"], remote, "master"),
        (shared["remote"], remote, "master"),
        (store.path, remote, "other"),
        (store.path, str(tmp_path / "other.git"), "master"),
    ]:
        with pytest.raises(GitError):
            GitStore(path, url, branch, allow_file=True)
    linked = tmp_path / "linked"
    linked.symlink_to(store.path, target_is_directory=True)
    with pytest.raises(GitError, match="symlink"):
        GitStore(linked, remote, "master", allow_file=True)
    parent = tmp_path / "linked-parent"
    parent.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(GitError, match="symlink"):
        GitStore(parent / "new.git", remote, "master", allow_file=True)
    assert not (tmp_path / "new.git").exists()


def test_approval_must_match_exactly_even_when_selection_is_equivalent(tmp_path, shared):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.selection import SelectionRules

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    with pytest.raises(GitError, match="approval"):
        store.snapshot(commit, SelectionRules(("**",)), approved_rules=SelectionRules(("**", "**")))


def test_symlinks_are_skipped_with_descendant_semantics(tmp_path, shared, git_run):
    left = shared["left"]
    (left / "shortcut").symlink_to("/outside/private")
    git_run(left, "add", "shortcut")
    git_run(left, "commit", "-m", "Link")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    snapshot = store.snapshot(commit, rules, approved_rules=rules)
    assert snapshot.status("shortcut") == "skipped"
    assert snapshot.status("shortcut/nested") == "skipped"
    assert any(item.path == "shortcut" and item.reason == "symlink" for item in snapshot.skipped)


def test_selected_gitlinks_fail_but_excluded_gitlinks_are_skipped(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.selection import SelectionRules

    left = shared["left"]
    commit = git_run(left, "rev-parse", "HEAD")
    git_run(left, "update-index", "--add", "--cacheinfo", "160000," + commit + ",linked")
    git_run(left, "commit", "-m", "Gitlink without submodule execution")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    with pytest.raises(GitError, match="submodules"):
        store.snapshot(commit, rules, approved_rules=rules)
    restricted = SelectionRules(("**",), ("linked/**",))
    snapshot = store.snapshot(commit, restricted, approved_rules=restricted)
    assert snapshot.status("linked/nested") == "skipped"


def test_excluded_and_safety_blobs_are_never_read(tmp_path, shared, git_run, monkeypatch):
    from hermes_agent_sync.selection import SelectionRules

    left = shared["left"]
    (left / "private").mkdir()
    (left / "private" / "hidden").write_bytes(b"excluded blob")
    (left / ".env").write_bytes(b"safety blob")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Excluded values")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    commit = store.fetch()
    forbidden = {
        git_run(store.path, "rev-parse", commit + ":" + name) for name in ("private/hidden", ".env")
    }
    original = store._blob

    def guarded(oid, limit):
        assert oid not in forbidden, "Excluded secret must never be read"
        return original(oid, limit)

    monkeypatch.setattr(store, "_blob", guarded)
    rules = SelectionRules(("**",), ("private/**",))
    snapshot = store.snapshot(commit, rules, approved_rules=rules)
    assert [item.path for item in snapshot.files] == ["SOUL.md"]
    assert snapshot.status("private/hidden") == "skipped"
    assert snapshot.status("private/other") == "skipped"
    assert snapshot.status(".env") == "skipped"


@pytest.mark.parametrize("control", [None, b"version: 1\ninclude: []\n", b"[]", b"\xff"])
def test_missing_or_invalid_rules_block_reads(tmp_path, git_repositories, git_run, control):
    from hermes_agent_sync.git_store import GitError

    left = git_repositories["left"]
    if control is not None:
        (left / "sync.yaml").write_bytes(control)
        git_run(left, "add", ".")
        git_run(left, "commit", "-m", "Bad control")
        git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, git_repositories)
    commit = store.fetch()
    with pytest.raises(GitError):
        store.read_rules(commit)


def test_symlink_control_rules_cannot_be_followed(tmp_path, git_repositories, git_run):
    from hermes_agent_sync.git_store import GitError

    left = git_repositories["left"]
    (left / "sync.yaml").symlink_to("/outside/rules")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Symlink rules")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, git_repositories)
    with pytest.raises(GitError, match="regular"):
        store.read_rules(store.fetch())


@pytest.mark.parametrize(
    "paths",
    [
        ("../bad",),
        ("/absolute",),
        ("a//b",),
        ("a\\b",),
        (".env",),
        ("sync.yaml",),
        ("SOUL.md", "SOUL.md"),
        ("SOUL.md/child",),
        ("profiles/work/SOUL.md",),
        (3,),
        ["SOUL.md"],
    ],
)
def test_ack_rejects_invalid_unobserved_or_unsafe_paths(tmp_path, shared, paths):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    with pytest.raises(GitError):
        store.acknowledge(commit, paths, expected_commit=None)
    assert store.baseline() is None


def test_expected_commit_prevents_lost_updates(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError, GitStore

    first = store_for(tmp_path, shared)
    commit = first.fetch()
    second = GitStore(first.path, str(shared["remote"]), "master", allow_file=True)
    second.acknowledge(commit, ("SOUL.md",), expected_commit=None)
    metadata = git_run(first.path, "rev-parse", "refs/profile-sync/observed")
    with pytest.raises(GitError, match="changed"):
        first.acknowledge(commit, (), expected_commit=None)
    assert git_run(first.path, "rev-parse", "refs/profile-sync/observed") == metadata
    assert first.baseline().observed_paths == ("SOUL.md",)


@pytest.mark.parametrize(
    "mutation", ["missing-metadata", "missing-base", "invalid-json", "mismatch"]
)
def test_corrupt_or_mismatched_baseline_fails_closed(tmp_path, shared, git_run, mutation):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    store.acknowledge(commit, ("SOUL.md",), expected_commit=None)
    if mutation.startswith("missing"):
        ref = "base" if mutation == "missing-base" else "observed"
        git_run(store.path, "update-ref", "-d", "refs/profile-sync/" + ref)
    else:
        metadata = tmp_path / "bad-metadata"
        metadata.write_text(
            "garbage"
            if mutation == "invalid-json"
            else '{"version":1,"commit":"' + "0" * 40 + '","observed_paths":[]}'
        )
        oid = git_run(store.path, "hash-object", "-w", str(metadata))
        git_run(store.path, "update-ref", "refs/profile-sync/observed", oid)
    with pytest.raises(GitError):
        store.baseline()
    with pytest.raises(GitError):
        store.fetch()


def test_independent_profile_caches_and_branches(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitStore

    left = shared["left"]
    master = git_run(left, "rev-parse", "HEAD")
    git_run(left, "checkout", "-b", "work")
    (left / "SOUL.md").write_text("work")
    git_run(left, "commit", "-am", "Work branch")
    git_run(left, "push", "origin", "work")
    personal = store_for(tmp_path, shared)
    work = GitStore(tmp_path / "work.git", str(shared["remote"]), "work", allow_file=True)
    assert personal.fetch() == master
    work_commit = work.fetch()
    assert work_commit != master
    work.acknowledge(work_commit, ("SOUL.md",), expected_commit=None)
    assert personal.baseline() is None
    assert work.baseline().commit == work_commit


def test_git_tree_depth_is_bounded(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    left = shared["left"]
    target = left.joinpath(*(["d"] * 65), "note.md")
    target.parent.mkdir(parents=True)
    target.write_text("too deep")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Excessive tree depth")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    with pytest.raises(GitError, match="depth"):
        store.snapshot(commit, rules, approved_rules=rules)


@pytest.mark.parametrize(
    "limit,value", [("_MAX_BLOB", 2), ("_MAX_TOTAL", 2), ("_MAX_ENTRIES", 1), ("_MAX_TREE", 4)]
)
def test_snapshot_resource_limits_fail_closed(tmp_path, shared, monkeypatch, limit, value):
    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    monkeypatch.setattr(storage, limit, value)
    with pytest.raises(storage.GitError):
        store.snapshot(commit, rules, approved_rules=rules)


def test_default_blob_limit_is_enforced_with_real_oversized_git_object(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    left = shared["left"]
    with (left / "oversized").open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    git_run(left, "add", "oversized")
    git_run(left, "commit", "-m", "Oversized blob")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    with pytest.raises(GitError, match="size limit"):
        store.snapshot(commit, rules, approved_rules=rules)


def test_selected_unreadable_blob_is_not_absence(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    oid = git_run(store.path, "rev-parse", commit + ":SOUL.md")
    # Preserve the commit and trees as loose objects, then remove the pack.
    objects = git_run(store.path, "rev-list", "--objects", commit).splitlines()
    preserved = []
    for line in objects:
        object_id = line.split(" ", 1)[0]
        if object_id != oid:
            kind = store._git("cat-file", "-t", object_id).decode().strip()
            preserved.append((kind, store._git("cat-file", kind, object_id)))
    for pack in (store.path / "objects/pack").iterdir():
        pack.unlink()
    for kind, data in preserved:
        store._git("hash-object", "-w", "-t", kind, "--stdin", data=data)
    corrupt = store.path / "objects" / oid[:2] / oid[2:]
    corrupt.parent.mkdir(exist_ok=True)
    corrupt.write_bytes(b"corrupt selected loose object")
    with pytest.raises(GitError):
        store.snapshot(commit, rules, approved_rules=rules)


def test_unresolvable_baseline_reference_fails_closed(tmp_path, shared):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    store.acknowledge(commit, ("SOUL.md",), expected_commit=None)
    (store.path / "refs/profile-sync/base").write_text("1" * 40 + "\n")
    with pytest.raises(GitError):
        store.baseline()


def test_atomic_transaction_compares_metadata_even_for_same_commit(tmp_path, shared, monkeypatch):
    from hermes_agent_sync.git_store import GitError, GitStore

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    store.acknowledge(commit, ("SOUL.md",), expected_commit=None)
    other = GitStore(store.path, str(shared["remote"]), "master", allow_file=True)
    original = store._git
    raced = False

    def intercept(*args, **kwargs):
        nonlocal raced
        if args[:2] == ("update-ref", "--stdin") and not raced:
            raced = True
            other.acknowledge(commit, ("absent.md",), expected_commit=commit)
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", intercept)
    with pytest.raises(GitError):
        store.acknowledge(commit, (), expected_commit=commit)
    assert raced
    assert store.baseline().observed_paths == ("absent.md",)


def test_ack_rejects_unfetched_or_unrelated_commits(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    git_run(store.path, "update-ref", "-d", "refs/profile-sync/fetched")
    with pytest.raises(GitError, match="Fetch"):
        store.acknowledge(commit, (), expected_commit=None)
    assert store.baseline() is None


def test_output_timeout_and_git_failures_are_bounded_and_sanitized(tmp_path, shared, monkeypatch):
    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    with pytest.raises(storage.GitError, match="size limit"):
        store._git("ls-tree", store.fetch(), limit=4)
    with pytest.raises(storage.GitError) as caught:
        store._git("cat-file", "blob", "https://user:secret@example.invalid/not-an-object")
    assert "secret" not in str(caught.value)
    assert "example.invalid" not in str(caught.value)
    monkeypatch.setattr(storage, "_TIMEOUT", 0)
    with pytest.raises(storage.GitError, match="timed out"):
        store._git("rev-parse", "--is-bare-repository")


def test_valid_zlib_with_wrong_object_hash_is_rejected(tmp_path, shared, git_run):
    import zlib

    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    rules = store.read_rules(commit)
    oid = git_run(store.path, "rev-parse", commit + ":SOUL.md")
    objects = git_run(store.path, "rev-list", "--objects", commit).splitlines()
    preserved = []
    for line in objects:
        object_id = line.split(" ", 1)[0]
        kind = store._git("cat-file", "-t", object_id).decode().strip()
        preserved.append((kind, store._git("cat-file", kind, object_id)))
    for pack in (store.path / "objects/pack").iterdir():
        pack.unlink()
    for kind, data in preserved:
        store._git("hash-object", "-w", "-t", kind, "--stdin", data=data)
    corrupt = store.path / "objects" / oid[:2] / oid[2:]
    corrupt.chmod(0o600)
    payload = b"wrong contents!"
    corrupt.write_bytes(zlib.compress(b"blob " + str(len(payload)).encode() + b"\0" + payload))
    with pytest.raises(GitError, match="integrity"):
        store.snapshot(commit, rules, approved_rules=rules)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.invalid/repo?",
        "https://example.invalid/repo#",
        "ssh://git:@example.invalid/repo",
    ],
)
def test_empty_url_userinfo_and_delimiters_are_rejected(tmp_path, url):
    from hermes_agent_sync.git_store import GitError, GitStore

    with pytest.raises(GitError):
        GitStore(tmp_path / "cache", url, "master")


def test_baseline_symbolic_reference_is_rejected(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    store.acknowledge(commit, ("SOUL.md",), expected_commit=None)
    git_run(store.path, "symbolic-ref", "refs/profile-sync/base", "refs/profile-sync/fetched")
    with pytest.raises(GitError):
        store.baseline()


def test_corrupt_root_tree_hash_fails_closed(tmp_path, shared, git_run):
    import zlib

    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    commit = store.fetch()
    oid = git_run(store.path, "rev-parse", commit + "^{tree}")
    objects = git_run(store.path, "rev-list", "--objects", commit).splitlines()
    preserved = []
    for line in objects:
        object_id = line.split(" ", 1)[0]
        kind = store._git("cat-file", "-t", object_id).decode().strip()
        preserved.append((kind, store._git("cat-file", kind, object_id)))
    for pack in (store.path / "objects/pack").iterdir():
        pack.unlink()
    for kind, data in preserved:
        store._git("hash-object", "-w", "-t", kind, "--stdin", data=data)
    target = store.path / "objects" / oid[:2] / oid[2:]
    target.chmod(0o600)
    target.write_bytes(zlib.compress(b"tree 0\0"))
    with pytest.raises(GitError):
        store.read_rules(commit)


@pytest.mark.parametrize("behavior", ["exec", "timeout", "stderr-limit", "exited"])
def test_failed_operation_kills_transport_descendants(tmp_path, monkeypatch, behavior):
    import json
    import os
    import signal
    import sys
    import time
    from pathlib import Path

    import hermes_agent_sync.git_store as storage

    pids_file = tmp_path / "transport-pids.json"
    helper = tmp_path / "ssh-helper"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"behavior = {behavior!r}\n"
        "pids = [os.getppid(), os.getpid()]\n"
        "if behavior != 'exec':\n"
        "    child = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(20)'], "
        "stdout=subprocess.DEVNULL)\n"
        "    pids.append(child.pid)\n"
        f"Path({str(pids_file)!r}).write_text(json.dumps(pids))\n"
        "if behavior == 'exec':\n"
        "    os.execlp('sleep', 'sleep', '20')\n"
        "if behavior == 'exited':\n"
        "    # Close the transport stdout so Git exits, but the child retains stderr.\n"
        "    sys.exit(0)\n"
        "if behavior.endswith('-limit'):\n"
        "    os.write(2, b'x' * 65537)\n"
        "time.sleep(20)\n"
    )
    helper.chmod(0o700)
    env = storage._environment()
    env.update(GIT_ALLOW_PROTOCOL="ssh", GIT_SSH=str(helper), GIT_SSH_VARIANT="ssh")
    monkeypatch.setattr(storage, "_TIMEOUT", 1)

    def running(pid):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return False
        return state not in {"Z", "X"}

    started = time.monotonic()
    pids = []
    try:
        error = "size limit" if behavior.endswith("-limit") else "timed out"
        with pytest.raises(storage.GitError, match=error):
            storage._command(["ls-remote", "git@example.invalid:repo"], env, limit=4)
        assert time.monotonic() - started < 4
        pids = json.loads(pids_file.read_text())
        if behavior == "exited":
            assert not running(pids[0]), "Git should exit while the child retains stderr"
        deadline = time.monotonic() + 1
        while any(running(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not [pid for pid in pids if running(pid)], "Transport descendants survived failure"
    finally:
        # Also clean the real test processes when reproducing the unfixed defect.
        if pids_file.exists():
            pids = json.loads(pids_file.read_text())
        for pid in reversed(pids):
            if running(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.parametrize("present", ["neither", "home", "xdg", "both"])
@pytest.mark.parametrize("xdg_setting", ["custom", "unset", "empty"])
def test_standard_global_auth_sources_preserve_git_order(
    isolated_home, monkeypatch, present, xdg_setting
):
    from hermes_agent_sync.git_store import _command, _environment

    monkeypatch.delenv("GIT_CONFIG_GLOBAL")
    if xdg_setting == "custom":
        xdg = isolated_home / "custom-config"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    else:
        xdg = isolated_home / ".config"
        if xdg_setting == "unset":
            monkeypatch.delenv("XDG_CONFIG_HOME")
        else:
            monkeypatch.setenv("XDG_CONFIG_HOME", "")
    (xdg / "git").mkdir(parents=True)
    included = isolated_home / "included-config"
    included.write_text("[credential]\nhelper = forbidden-included-helper\n")
    unsafe = (
        f"[include]\npath = {included}\n"
        '[url "ext::forbidden"]\ninsteadOf = https://example.invalid/\n'
        "[credential]\nusername = not-imported\n"
    )
    if present in {"xdg", "both"}:
        (xdg / "git/config").write_text(
            "[credential]\nhelper = xdg-helper\nuseHttpPath = false\n" + unsafe
        )
    if present in {"home", "both"}:
        (isolated_home / ".gitconfig").write_text(
            "[credential]\nhelper = \nhelper = home-helper\nuseHttpPath = true\n"
            '[credential "https://example.invalid"]\nhelper = scoped-helper\n' + unsafe
        )
    env = _environment()
    entries = [
        (env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"])
        for i in range(int(env["GIT_CONFIG_COUNT"]))
    ]
    expected = []
    if present in {"xdg", "both"}:
        expected += [("credential.helper", "xdg-helper"), ("credential.usehttppath", "false")]
    if present in {"home", "both"}:
        expected += [
            ("credential.helper", ""),
            ("credential.helper", "home-helper"),
            ("credential.usehttppath", "true"),
            ("credential.https://example.invalid.helper", "scoped-helper"),
        ]
    assert entries == expected
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    if present != "neither":
        expected_value = b"true" if present in {"home", "both"} else b"false"
        actual = _command(["config", "--get", "credential.usehttppath"], env).strip()
        assert actual == expected_value


@pytest.mark.parametrize("override", ["home", "disabled"])
def test_explicit_global_auth_source_override_stays_isolated(isolated_home, monkeypatch, override):
    import os

    from hermes_agent_sync.git_store import _environment

    xdg = isolated_home / ".config/git"
    xdg.mkdir()
    (xdg / "config").write_text("[credential]\nhelper = xdg-helper\n")
    home_config = isolated_home / ".gitconfig"
    home_config.write_text("[credential]\nhelper = home-helper\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home_config) if override == "home" else os.devnull)
    env = _environment()
    values = [env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"]))]
    assert values == (["home-helper"] if override == "home" else [])


_TX = "1" * 32


def test_prepare_overlays_complete_parent_preserving_unselected_objects(tmp_path, shared, git_run):
    from hermes_agent_sync.snapshot import FileSnapshot

    left = shared["left"]
    (left / "notes").mkdir()
    (left / "notes/keep.md").write_bytes(b"not part of reviewed delta")
    (left / "outside").mkdir()
    (left / "outside/raw").write_bytes(b"unselected\x00\xff")
    (left / "shortcut").symlink_to("outside/raw")
    (left / "sync.yaml").write_text(
        'version: 1\nskip-symlinks: true\ninclude: ["SOUL.md", "notes/**"]\n'
    )
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Mixed tree")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = store.prepare_commit(
        parent,
        (
            FileSnapshot("SOUL.md", b"reviewed\x00\xff\r\n", 0o100755),
            FileSnapshot("notes/new.md", b"new", 0o100644),
        ),
        transaction_id=_TX,
    )
    assert result != parent
    assert git_run(store.path, "rev-parse", result + "^") == parent
    for path in ("sync.yaml", "notes/keep.md", "outside", "shortcut"):
        assert git_run(store.path, "rev-parse", result + ":" + path) == git_run(
            store.path, "rev-parse", parent + ":" + path
        )
    rules = store.read_rules(result)
    entries = {f.path: f for f in store.snapshot(result, rules, approved_rules=rules).files}
    assert entries["SOUL.md"] == FileSnapshot("SOUL.md", b"reviewed\x00\xff\r\n", 0o100755)
    assert entries["notes/new.md"].data == b"new"
    assert git_run(store.path, "show", "-s", "--format=%B", result) == (
        "Synchronize reviewed profile files"
    )
    assert git_run(store.path, "show", "-s", "--format=%an <%ae>|%cn <%ce>", result) == (
        "Profile Sync <profile-sync@example.invalid>|Profile Sync <profile-sync@example.invalid>"
    )
    pinned = git_run(
        store.path,
        "for-each-ref",
        "--format=%(objectname)",
        "refs/profile-sync/transactions/" + _TX,
    ).splitlines()
    assert parent in pinned and result in pinned
    assert store.baseline() is None
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == parent
    assert not (store.path / "index").exists()


def test_prepare_deletions_prune_only_emptied_reviewed_directories(tmp_path, shared, git_run):
    left = shared["left"]
    (left / "notes/deep").mkdir(parents=True)
    (left / "notes/deep/gone.md").write_bytes(b"delete reviewed blob")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Deletion fixture")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = store.prepare_commit(parent, (), ("notes/deep/gone.md",), transaction_id=_TX)
    assert store._entries(result, root=True) == [
        entry for entry in store._entries(parent, root=True) if entry[3] != "notes"
    ]
    assert git_run(store.path, "rev-parse", result + "^") == parent


def test_prepare_identical_overlay_or_absent_deletion_returns_pinned_parent(
    tmp_path, shared, git_run
):
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    before = git_run(store.path, "count-objects", "-v")
    assert (
        store.prepare_commit(
            parent,
            (FileSnapshot("SOUL.md", b"shared soul\n", 0o100644),),
            ("absent.md",),
            transaction_id=_TX,
        )
        == parent
    )
    assert store.prepare_commit(parent, (), transaction_id=_TX) == parent
    assert (
        git_run(
            store.path,
            "for-each-ref",
            "--format=%(objectname)",
            "refs/profile-sync/transactions/" + _TX,
        )
        == parent
    )
    # No extra commit is reachable; the original graph is unchanged.
    assert git_run(store.path, "rev-list", "--all") == git_run(store.path, "rev-list", parent)
    assert before


@pytest.mark.parametrize(
    "path",
    [
        "../bad",
        "/absolute",
        "a//b",
        "a\\b",
        "bad\nname",
        "",
        "sync.yaml",
        ".env",
        "profiles/work/SOUL.md",
        3,
    ],
)
@pytest.mark.parametrize("delete", [False, True])
def test_prepare_rejects_noncanonical_control_and_safety_paths(tmp_path, shared, path, delete):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    with pytest.raises(GitError):
        store.prepare_commit(
            parent,
            () if delete else (FileSnapshot(path, b"x", 0o100644),),
            (path,) if delete else (),
            transaction_id=_TX,
        )
    assert store.baseline() is None


@pytest.mark.parametrize("kind", ["unselected", "symlink", "directory", "ancestor", "gitlink"])
@pytest.mark.parametrize("delete", [False, True])
def test_prepare_rejects_remote_ineligible_destinations(tmp_path, shared, git_run, kind, delete):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.snapshot import FileSnapshot

    left = shared["left"]
    (left / "notes").mkdir()
    (left / "notes/keep").write_text("preserve")
    (left / "shortcut").symlink_to("notes")
    (left / "outside").write_text("unselected")
    (left / "sync.yaml").write_text(
        'version: 1\nskip-symlinks: true\ninclude: ["**"]\nexclude: ["outside"]\n'
    )
    git_run(left, "add", ".")
    if kind == "gitlink":
        git_run(
            left,
            "update-index",
            "--add",
            "--cacheinfo",
            "160000," + git_run(left, "rev-parse", "HEAD") + ",linked",
        )
    git_run(left, "commit", "-m", "Unsafe overlay destinations")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    path = {
        "unselected": "outside",
        "symlink": "shortcut",
        "directory": "notes",
        "ancestor": "SOUL.md/child",
        "gitlink": "linked",
    }[kind]
    with pytest.raises(GitError):
        store.prepare_commit(
            parent,
            () if delete else (FileSnapshot(path, b"x", 0o100644),),
            (path,) if delete else (),
            transaction_id=_TX,
        )


@pytest.mark.parametrize(
    "case",
    [
        "mode",
        "bool-mode",
        "data",
        "files-list",
        "delete-list",
        "not-snapshot",
        "duplicate-files",
        "duplicate-deletions",
        "both",
        "file-ancestor",
        "delete-ancestor",
        "depth",
    ],
)
def test_prepare_rejects_invalid_delta_shape_before_writing_objects(
    tmp_path, shared, case, monkeypatch
):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    item = FileSnapshot("new", b"x", 0o100644)
    files, deletions = (item,), ()
    if case == "mode":
        files = (FileSnapshot("new", b"x", 0o120000),)
    elif case == "bool-mode":
        files = (FileSnapshot("new", b"x", True),)
    elif case == "data":
        files = (FileSnapshot("new", "text not bytes", 0o100644),)
    elif case == "files-list":
        files = [item]
    elif case == "delete-list":
        deletions = ["gone"]
    elif case == "not-snapshot":
        files = (object(),)
    elif case == "duplicate-files":
        files = (item, item)
    elif case == "duplicate-deletions":
        deletions = ("gone", "gone")
    elif case == "both":
        deletions = ("new",)
    elif case == "file-ancestor":
        files = (item, FileSnapshot("new/child", b"x", 0o100644))
    elif case == "delete-ancestor":
        deletions = ("new/child",)
    elif case == "depth":
        files = (FileSnapshot("/".join(["d"] * 65) + "/x", b"x", 0o100644),)
    original = store._git

    def no_writes(*args, **kwargs):
        assert not (
            args[0] in {"mktree", "commit-tree", "update-ref"}
            or (args[0] == "hash-object" and "-w" in args)
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", no_writes)
    with pytest.raises(GitError):
        store.prepare_commit(parent, files, deletions, transaction_id=_TX)


@pytest.mark.parametrize("limit,value", [("_MAX_BLOB", 2), ("_MAX_TOTAL", 20), ("_MAX_ENTRIES", 3)])
def test_prepare_enforces_delta_limits(tmp_path, shared, monkeypatch, limit, value):
    import hermes_agent_sync.git_store as storage
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    monkeypatch.setattr(storage, limit, value)
    with pytest.raises(storage.GitError, match="limit"):
        store.prepare_commit(
            parent,
            tuple(FileSnapshot("new" + str(i), b"new bytes", 0o100644) for i in range(4)),
            transaction_id=_TX,
        )


@pytest.mark.parametrize(
    "transaction_id", ["", "a" * 31, "a" * 33, "A" * 32, "g" * 32, "../base", None, 3]
)
def test_transaction_ids_are_strict_before_object_or_ref_writes(
    tmp_path, shared, transaction_id, monkeypatch
):
    from hermes_agent_sync.git_store import GitError
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    original = store._git

    def no_writes(*args, **kwargs):
        assert not (
            args[0] in {"mktree", "commit-tree", "update-ref"}
            or (args[0] == "hash-object" and "-w" in args)
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", no_writes)
    with pytest.raises(GitError):
        store.prepare_commit(
            parent, (FileSnapshot("new", b"x", 0o100644),), transaction_id=transaction_id
        )
    with pytest.raises(GitError):
        store.pin(transaction_id, (parent,))
    with pytest.raises(GitError):
        store.unpin(transaction_id)


@pytest.mark.parametrize("case", ["empty", "list", "duplicate", "ref", "missing"])
def test_pin_rejects_invalid_commit_sets(tmp_path, shared, case):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    commits = {
        "empty": (),
        "list": [parent],
        "duplicate": (parent, parent),
        "ref": ("HEAD",),
        "missing": ("0" * 40,),
    }[case]
    with pytest.raises(GitError):
        store.pin(_TX, commits)
    assert not store._git("for-each-ref", "refs/profile-sync/transactions/")


def test_transaction_pins_survive_restart_gc_and_unpin_only_exact_namespace(
    tmp_path, shared, git_run
):
    from hermes_agent_sync.git_store import GitStore
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = store.prepare_commit(
        parent, (FileSnapshot("SOUL.md", b"first", 0o100644),), transaction_id=_TX
    )
    second = store.prepare_commit(
        parent, (FileSnapshot("SOUL.md", b"second", 0o100644),), transaction_id=_TX
    )
    store.pin("2" * 32, (parent,))
    git_run(store.path, "gc", "--prune=now")
    reopened = GitStore(store.path, str(shared["remote"]), "master", allow_file=True)
    assert reopened._commit(result) == result
    assert reopened._commit(second) == second
    assert set(
        git_run(
            store.path,
            "for-each-ref",
            "--format=%(objectname)",
            "refs/profile-sync/transactions/" + _TX,
        ).splitlines()
    ) == {parent, result, second}
    reopened.unpin(_TX)
    reopened.unpin(_TX)
    assert not reopened._git("for-each-ref", "refs/profile-sync/transactions/" + _TX + "/")
    assert (
        git_run(store.path, "rev-parse", "refs/profile-sync/transactions/" + "2" * 32 + "/0")
        == parent
    )
    assert reopened.fetch() == parent
    assert reopened.baseline() is None


@pytest.mark.parametrize("method", ["pin", "unpin"])
def test_transaction_refs_never_follow_symbolic_refs(tmp_path, shared, git_run, method):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    git_run(
        store.path,
        "symbolic-ref",
        "refs/profile-sync/transactions/" + _TX + "/0",
        "refs/profile-sync/fetched",
    )
    with pytest.raises(GitError):
        if method == "pin":
            store.pin(_TX, (parent,))
        else:
            store.unpin(_TX)
    assert store.fetch() == parent


def prepared_change(store, parent, data=b"reviewed"):
    from hermes_agent_sync.snapshot import FileSnapshot

    return store.prepare_commit(
        parent, (FileSnapshot("SOUL.md", data, 0o100644),), transaction_id=_TX
    )


def test_publish_normal_push_requires_exact_destination_tip_and_no_baseline_ack(
    tmp_path, shared, git_run, monkeypatch
):
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    store.acknowledge(parent, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, parent)
    original = store._git
    pushes = []

    def guarded(*args, **kwargs):
        assert not {"checkout", "read-tree", "update-index", "add", "commit", "submodule"} & set(
            args
        )
        if "push" in args:
            pushes.append(args)
            assert "--force" not in args and not any(arg.startswith("+") for arg in args)
            assert args[-2:] == (str(shared["remote"]), result + ":refs/heads/master")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", guarded)
    store.publish(result, expected_remote=parent)
    assert len(pushes) == 1
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == result
    assert store.baseline().commit == parent
    assert store.is_published(result) is True
    store.acknowledge(result, ("SOUL.md",), expected_commit=parent)
    assert store.baseline().commit == result


@pytest.mark.parametrize("method", ["publish", "is_published"])
def test_publication_remote_rewrites_without_baseline_are_errors(tmp_path, shared, git_run, method):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = prepared_change(store, parent)
    previous = git_run(shared["left"], "rev-parse", parent + "^")
    git_run(shared["left"], "push", "--force", "origin", previous + ":master")
    with pytest.raises(GitError, match="rebootstrap"):
        if method == "publish":
            store.publish(result, expected_remote=parent)
        else:
            store.is_published(result)
    assert store.baseline() is None


def test_publish_mismatch_refuses_before_push(tmp_path, shared, git_run, monkeypatch):
    from hermes_agent_sync.git_store import PublishRejected

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = prepared_change(store, parent)
    left = shared["left"]
    (left / "SOUL.md").write_text("concurrent")
    git_run(left, "commit", "-am", "Remote advanced")
    git_run(left, "push", "origin", "master")
    tip = git_run(left, "rev-parse", "HEAD")
    original = store._git

    def no_push(*args, **kwargs):
        assert "push" not in args
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", no_push)
    with pytest.raises(PublishRejected, match="changed"):
        store.publish(result, expected_remote=parent)
    assert store.is_published(result) is False
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == tip
    assert store.baseline() is None


def test_publish_concurrent_normal_push_rejects_without_forcing(
    tmp_path, shared, git_run, monkeypatch
):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    store.acknowledge(parent, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, parent)
    left = shared["left"]
    (left / "SOUL.md").write_text("race")
    git_run(left, "commit", "-am", "Racing remote commit")
    raced = git_run(left, "rev-parse", "HEAD")
    original = store._git
    sent = False

    def race(*args, **kwargs):
        nonlocal sent
        if "push" in args:
            assert not sent
            sent = True
            git_run(left, "push", "origin", "master")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", race)
    with pytest.raises(GitError):
        store.publish(result, expected_remote=parent)
    assert sent
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == raced
    assert store.is_published(result) is False
    assert store.baseline().commit == parent


def test_publish_lost_response_reconciles_exact_result_after_branch_advances(
    tmp_path, shared, git_run, monkeypatch
):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    store.acknowledge(parent, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, parent)
    original = store._git

    def lost(*args, **kwargs):
        response = original(*args, **kwargs)
        if "push" in args:
            raise GitError("Simulated lost transport response")
        return response

    monkeypatch.setattr(store, "_git", lost)
    with pytest.raises(GitError, match="lost"):
        store.publish(result, expected_remote=parent)
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == result
    assert store.is_published(result) is True
    left = shared["left"]
    git_run(left, "pull", "--ff-only", "origin", "master")
    (left / "next.md").write_text("another machine")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Later unrelated path")
    git_run(left, "push", "origin", "master")
    assert store.is_published(result) is True
    store.acknowledge(result, ("SOUL.md",), expected_commit=parent)
    assert store.baseline().commit == result
    assert store.baseline().commit != store.fetch()


@pytest.mark.parametrize("method", ["publish", "is_published"])
def test_publication_unavailable_never_guesses_false_or_acknowledges(tmp_path, shared, method):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    store.acknowledge(parent, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, parent)
    shared["remote"].rename(tmp_path / "offline.git")
    with pytest.raises(GitError):
        if method == "publish":
            store.publish(result, expected_remote=parent)
        else:
            store.is_published(result)
    assert store.baseline().commit == parent


def test_publish_rejects_non_descendant_even_if_destination_matches(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    first = git_run(store.path, "rev-parse", parent + "^")
    with pytest.raises(GitError):
        store.publish(first, expected_remote=parent)
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == parent


def test_prepare_preserves_excluded_gitlinks_and_empty_trees_without_reading_safety_blobs(
    tmp_path, shared, git_run, monkeypatch
):
    left = shared["left"]
    (left / ".env").write_bytes(b"must not read secret")
    (left / "sync.yaml").write_text('version: 1\nskip-symlinks: true\ninclude: ["SOUL.md"]\n')
    git_run(left, "add", ".")
    git_run(
        left,
        "update-index",
        "--add",
        "--cacheinfo",
        "160000," + git_run(left, "rev-parse", "HEAD") + ",linked",
    )
    git_run(left, "commit", "-m", "Preserve opaque objects")
    git_run(left, "push", "origin", "master")
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    secret = git_run(store.path, "rev-parse", parent + ":.env")
    original = store._blob

    def no_secret(oid, limit):
        assert oid != secret
        return original(oid, limit)

    monkeypatch.setattr(store, "_blob", no_secret)
    result = prepared_change(store, parent)
    for path in ("linked", ".env", "sync.yaml"):
        assert git_run(store.path, "ls-tree", result, path) == git_run(
            store.path, "ls-tree", parent, path
        )


def test_prepare_deletion_of_absent_nested_path_does_not_create_or_prune_tree(tmp_path, shared):
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    assert store.prepare_commit(parent, (), ("not/here.md",), transaction_id=_TX) == parent


@pytest.mark.parametrize("method", ["pin", "unpin"])
def test_corrupt_transaction_refs_fail_closed(tmp_path, shared, method):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    target = store.path / "refs/profile-sync/transactions" / _TX / "0"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"not a valid object\n")
    with pytest.raises(GitError):
        if method == "pin":
            store.pin(_TX, (parent,))
        else:
            store.unpin(_TX)


def test_publication_failure_after_push_is_not_publish_rejected(tmp_path, shared, monkeypatch):
    from hermes_agent_sync.git_store import GitError, PublishRejected

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = prepared_change(store, parent)
    original = store._git

    def failed(*args, **kwargs):
        if "push" in args:
            raise GitError("Uncertain transport failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "_git", failed)
    with pytest.raises(GitError) as caught:
        store.publish(result, expected_remote=parent)
    assert not isinstance(caught.value, PublishRejected)


def test_prepare_tree_serialization_limit_applies_to_new_entries(tmp_path, shared, monkeypatch):
    import hermes_agent_sync.git_store as storage
    from hermes_agent_sync.snapshot import FileSnapshot

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    monkeypatch.setattr(storage, "_MAX_TREE", 200)
    with pytest.raises(storage.GitError, match="limit"):
        store.prepare_commit(parent, (FileSnapshot("n" * 180, b"x", 0o100644),), transaction_id=_TX)


def test_publication_stays_on_bound_branch_when_remote_default_changes(tmp_path, shared, git_run):
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = prepared_change(store, parent)
    git_run(shared["left"], "push", "origin", "HEAD:other")
    git_run(shared["remote"], "symbolic-ref", "HEAD", "refs/heads/other")
    assert store.is_published(result) is False
    store.publish(result, expected_remote=parent)
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == result
    assert git_run(shared["remote"], "rev-parse", "refs/heads/other") == parent


def test_publication_internal_destination_change_is_rejected(tmp_path, shared, git_run):
    from hermes_agent_sync.git_store import GitError

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    result = prepared_change(store, parent)
    git_run(store.path, "config", "--local", "profile-sync.branch", "other")
    with pytest.raises(GitError, match="destination"):
        store.publish(result, expected_remote=parent)
    assert git_run(shared["remote"], "rev-parse", "refs/heads/master") == parent


def test_prepare_uses_raw_bytes_without_user_identity_filters_attributes_or_hooks(
    tmp_path, shared, git_run, monkeypatch
):
    left = shared["left"]
    marker = tmp_path / "executed"
    config = tmp_path / "home/.gitconfig"
    config.write_text(
        "[user]\nname = Sensitive Name\nemail = sensitive@example.invalid\n"
        f'[filter "evil"]\nclean = touch {marker}\nrequired = true\n'
        f"[core]\nhooksPath = {tmp_path / 'evil-hooks'}\n"
    )
    hooks = tmp_path / "evil-hooks"
    hooks.mkdir()
    for name in ("pre-commit", "commit-msg", "post-commit", "pre-push"):
        hook = hooks / name
        hook.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
        hook.chmod(0o700)
    (left / ".gitattributes").write_text("SOUL.md filter=evil text eol=crlf\n")
    # Fixture Git intentionally disables user hooks; do not add SOUL.md through its filter.
    git_run(left, "add", ".gitattributes")
    git_run(left, "commit", "-m", "Inert attributes")
    git_run(left, "push", "origin", "master")
    # Fixture commit may refresh tracked-file stat data and run its configured
    # clean filter. Arm the execution sentinel only for GitStore operations.
    marker.unlink(missing_ok=True)
    store = store_for(tmp_path, shared)
    parent = store.fetch()
    payload = b"raw\x00\xff\r\n"
    result = prepared_change(store, parent, payload)
    store.publish(result, expected_remote=parent)
    oid = git_run(store.path, "rev-parse", result + ":SOUL.md")
    assert store._blob(oid, 100) == payload
    assert "Sensitive" not in git_run(store.path, "show", "-s", "--format=raw", result)
    assert not marker.exists()


def test_is_published_definite_unrelated_commit_is_false_not_transport_failure(
    tmp_path, shared, git_run
):
    store = store_for(tmp_path, shared)
    store.fetch()
    left = shared["left"]
    git_run(left, "checkout", "--orphan", "unrelated")
    git_run(left, "commit", "-m", "Unrelated local candidate")
    candidate = git_run(left, "rev-parse", "HEAD")
    git_run(store.path, "fetch", "--no-tags", "--no-write-fetch-head", str(left), candidate)
    assert store.is_published(candidate) is False


@pytest.mark.parametrize("marker", ["info/grafts", "shallow", "objects/info/alternates"])
def test_graph_override_marker_rejected_before_commit_git(tmp_path, shared, monkeypatch, marker):
    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    target = store.path / marker
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()  # Presence only: no substituted ancestry or alternate object data.
    before = target.lstat()
    original = storage._command

    def no_cache_git(args, *rest, **kwargs):
        assert not any(arg.startswith("--git-dir=") for arg in args), (
            "Cache Git ran before graph override rejection"
        )
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(storage, "_command", no_cache_git)
    with pytest.raises(storage.GitError, match="Unsupported cache graph") as caught:
        store._commit(parent)
    assert str(tmp_path) not in str(caught.value)
    assert target.lstat() == before
    assert target.read_bytes() == b""


@pytest.mark.parametrize("marker", ["info/grafts", "shallow", "objects/info/alternates"])
@pytest.mark.parametrize("kind", ["directory", "symlink", "dangling", "hardlink", "fifo"])
@pytest.mark.parametrize("operation", ["reopen", "fetch"])
def test_graph_override_marker_variants_fail_closed(
    tmp_path, shared, monkeypatch, marker, kind, operation
):
    import os

    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    store.fetch()
    target = store.path / marker
    target.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "private-marker-target"
    outside.touch()
    if kind == "directory":
        target.mkdir()
    elif kind in {"symlink", "dangling"}:
        target.symlink_to(outside if kind == "symlink" else tmp_path / "missing-target")
    elif kind == "hardlink":
        os.link(outside, target)
    else:
        os.mkfifo(target)
    before = target.lstat()
    original = storage._command

    def no_cache_git(args, *rest, **kwargs):
        assert not any(arg.startswith("--git-dir=") for arg in args)
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(storage, "_command", no_cache_git)
    with pytest.raises(storage.GitError, match="Unsupported cache graph") as caught:
        if operation == "reopen":
            store_for(tmp_path, shared)
        else:
            store.fetch()
    assert str(tmp_path) not in str(caught.value)
    assert "private-marker-target" not in str(caught.value)
    assert target.lstat() == before
    assert outside.read_bytes() == b""


@pytest.mark.parametrize("marker", ["info/grafts", "shallow", "objects/info/alternates"])
@pytest.mark.parametrize(
    "operation",
    [
        "reopen",
        "fetch",
        "prepare",
        "pin",
        "unpin",
        "publish",
        "is_published",
        "ack",
        "baseline",
        "rules",
        "snapshot",
        "blob",
        "git",
    ],
)
def test_graph_override_rejected_for_cached_object_operations(
    tmp_path, shared, git_run, monkeypatch, marker, operation
):
    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    store.acknowledge(parent, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, parent)
    rules = store.read_rules(parent)
    blob = git_run(store.path, "rev-parse", parent + ":SOUL.md")
    refs = {
        p.relative_to(store.path): p.read_bytes()
        for p in (store.path / "refs").rglob("*")
        if p.is_file()
    }
    target = store.path / marker
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()
    before = target.lstat()
    original = storage._command

    def no_cache_git(args, *rest, **kwargs):
        assert not any(arg.startswith("--git-dir=") for arg in args), (
            "Cache Git ran before graph override rejection"
        )
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(storage, "_command", no_cache_git)
    calls = {
        "reopen": lambda: store_for(tmp_path, shared),
        "fetch": store.fetch,
        "prepare": lambda: prepared_change(store, parent),
        "pin": lambda: store.pin(_TX, (parent, result)),
        "unpin": lambda: store.unpin(_TX),
        "publish": lambda: store.publish(result, expected_remote=parent),
        "is_published": lambda: store.is_published(result),
        "ack": lambda: store.acknowledge(parent, (), expected_commit=parent),
        "baseline": store.baseline,
        "rules": lambda: store.read_rules(parent),
        "snapshot": lambda: store.snapshot(parent, rules, approved_rules=rules),
        "blob": lambda: store._blob(blob, 100),
        "git": lambda: store._git("rev-list", "--count", parent),
    }
    with pytest.raises(storage.GitError, match="Unsupported cache graph") as caught:
        calls[operation]()
    assert str(tmp_path) not in str(caught.value)
    assert target.lstat() == before
    assert target.read_bytes() == b""
    assert {
        p.relative_to(store.path): p.read_bytes()
        for p in (store.path / "refs").rglob("*")
        if p.is_file()
    } == refs


@pytest.mark.parametrize("directory", ["info", "objects", "objects/info"])
@pytest.mark.parametrize("kind", ["symlink", "dangling", "file"])
def test_graph_override_parent_paths_must_be_real_directories(
    tmp_path, shared, monkeypatch, directory, kind
):
    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    target = store.path / directory
    outside = tmp_path / "saved-cache-directory"
    target.mkdir(parents=True, exist_ok=True)
    target.rename(outside)
    if kind == "file":
        target.touch()
    else:
        target.symlink_to(
            outside if kind == "symlink" else tmp_path / "missing-directory",
            target_is_directory=True,
        )
    before = target.lstat()
    original = storage._command

    def no_cache_git(args, *rest, **kwargs):
        assert not any(arg.startswith("--git-dir=") for arg in args)
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(storage, "_command", no_cache_git)
    with pytest.raises(storage.GitError, match="non-symlink directories"):
        store._commit(parent)
    assert target.lstat() == before
    assert outside.is_dir()


@pytest.mark.parametrize("marker", ["info/grafts", "shallow", "objects/info/alternates"])
def test_graph_override_metadata_errors_are_sanitized(tmp_path, shared, monkeypatch, marker):
    from pathlib import Path

    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    original = Path.lstat

    def denied(path, *args, **kwargs):
        if path == store.path / marker:
            raise PermissionError("private path or credentials must not be exposed")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", denied)
    with pytest.raises(storage.GitError, match="graph metadata") as caught:
        store._commit(parent)
    assert str(caught.value) == "Cache graph metadata could not be validated"


def test_graph_override_check_does_not_depend_on_config_existence(tmp_path, shared, monkeypatch):
    import hermes_agent_sync.git_store as storage

    store = store_for(tmp_path, shared)
    parent = store.fetch()
    (store.path / "config").rename(store.path / "saved-config")
    (store.path / "shallow").touch()

    def no_command(*args, **kwargs):
        pytest.fail("Git ran before graph validation without config")

    monkeypatch.setattr(storage, "_command", no_command)
    with pytest.raises(storage.GitError, match="Unsupported cache graph"):
        store._commit(parent)


@pytest.mark.parametrize("object_format,oid_length", [("sha1", 40), ("sha256", 64)])
def test_original_graph_cache_supports_both_object_formats(
    tmp_path, git_run, object_format, oid_length
):
    from hermes_agent_sync.git_store import GitStore

    left, remote, cache = (tmp_path / name for name in ("left", "remote.git", "cache.git"))
    git_run(
        tmp_path, "init", "--initial-branch=master", "--object-format=" + object_format, str(left)
    )
    git_run(tmp_path, "init", "--bare", "--object-format=" + object_format, str(remote))
    (left / "sync.yaml").write_text('version: 1\nskip-symlinks: true\ninclude: ["**"]\n')
    (left / "SOUL.md").write_bytes(b"original graph")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Original data history")
    git_run(left, "push", str(remote), "master")
    git_run(tmp_path, "init", "--bare", "--object-format=" + object_format, str(cache))
    git_run(cache, "config", "profile-sync.url", str(remote))
    git_run(cache, "config", "profile-sync.branch", "master")
    store = GitStore(cache, str(remote), "master", allow_file=True)
    parent = store.fetch()
    assert len(parent) == oid_length
    store.acknowledge(parent, ("SOUL.md",), expected_commit=None)
    result = prepared_change(store, parent)
    assert len(result) == oid_length
    assert git_run(cache, "rev-parse", result + "^") == parent
    assert not store.is_published(result)
    store.publish(result, expected_remote=parent)
    assert store.is_published(result)
    reopened = GitStore(cache, str(remote), "master", allow_file=True)
    assert reopened.baseline().commit == parent
    reopened.acknowledge(result, ("SOUL.md",), expected_commit=parent)
    assert reopened.baseline().commit == result
