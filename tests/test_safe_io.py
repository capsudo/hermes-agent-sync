"""Durable journal and compare-and-apply checks on disposable POSIX trees."""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest


def test_journal_survives_restart_and_clears(tmp_path: Path) -> None:
    from hermes_agent_sync import safe_io

    assert hasattr(safe_io, "JournalStore"), "durable journal API is missing"
    directory = tmp_path / "journal"
    store = safe_io.JournalStore(directory)
    assert store.read() is None
    with store.locked():
        store.write({"version": 1, "before": "", "after": "00ff"})
        assert store.read() == {"version": 1, "before": "", "after": "00ff"}
    assert safe_io.JournalStore(directory).read() == store.read()
    assert not list(directory.glob(".sync-*"))
    assert directory.stat().st_mode & 0o777 == 0o700
    assert (directory / "journal.json").stat().st_mode & 0o777 == 0o600
    with store.locked():
        store.clear()
    assert store.read() is None


@pytest.mark.parametrize(
    "payload",
    [
        b'{"a":1,"a":2}',
        b'{"a":{"b":1,"b":2}}',
        b'{"n":NaN}',
        b'{"n":Infinity}',
        b"[]",
        b"null",
        b"not-json",
        b"\xff",
        b'{"n":1e999}',
    ],
)
def test_journal_rejects_corrupt_or_non_strict_json(tmp_path, payload):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    store = JournalStore(tmp_path / "journal")
    with store.locked():
        (store.path / "journal.json").write_bytes(payload)
        with pytest.raises(IoError):
            store.read()


@pytest.mark.parametrize("record", [{1: "value"}, {"v": (1, 2)}, {"v": float("nan")}])
def test_journal_requires_strict_json_values(tmp_path, record):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    store = JournalStore(tmp_path / "journal")
    with store.locked(), pytest.raises(IoError):
        store.write(record)


def test_profile_exact_compare_create_modify_delete(tmp_path):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    assert hasattr(safe_io, "SafeProfile"), "safe apply API is missing"
    profile = safe_io.SafeProfile(tmp_path)
    path = "skills/new/assets/data"
    empty = FileSnapshot(path, b"", 0o100644)
    binary = FileSnapshot(path, b"\x00\xff\r\n", 0o100755)
    with profile.locked((path,)) as locked:
        assert locked.read(path) is None
        locked.apply(path, None, empty)
        assert locked.read(path) == empty
        locked.apply(path, empty, binary)
        assert locked.read(path) == binary
        assert (tmp_path / path).stat().st_mode & 0o777 == 0o755
        locked.apply(path, binary, None)
        assert locked.read(path) is None
    assert (tmp_path / (path + ".lock")).exists()
    assert not list(tmp_path.rglob(".sync-*"))


@pytest.mark.parametrize("operation", ["write", "clear"])
def test_corrupt_journal_cannot_be_overwritten_or_cleared(tmp_path, operation):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    store = JournalStore(tmp_path / "journal")
    with store.locked():
        path = store.path / "journal.json"
        path.write_bytes(b'{"secret_fixture":')
        with pytest.raises(IoError):
            if operation == "write":
                store.write({"safe": True})
            else:
                store.clear()
        assert path.read_bytes() == b'{"secret_fixture":'


def test_journal_rejects_lock_binding_swapped_while_held(tmp_path):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    store = JournalStore(tmp_path / "journal")
    with pytest.raises(IoError), store.locked():
        (store.path / "journal.lock").rename(store.path / "old.lock")
        (store.path / "journal.lock").write_bytes(b"")
        store.write({"unexpected": True})
    assert not (store.path / "journal.json").exists()


@pytest.mark.parametrize("operation", ["write", "clear"])
def test_missing_journal_lock_is_sanitized(tmp_path, operation):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    store = JournalStore(tmp_path / "private-secret-fixture")
    with pytest.raises(IoError), store.locked():
        (store.path / "journal.lock").unlink()
        with pytest.raises(Exception) as captured:
            if operation == "write":
                store.write({"secret-fixture": True})
            else:
                store.clear()
        assert isinstance(captured.value, IoError)
        assert "secret-fixture" not in str(captured.value)
        with pytest.raises(IoError):
            store.read()


@pytest.mark.parametrize("kind", ["bytes", "mode", "created", "removed"])
def test_compare_rejects_modification_after_review(tmp_path, kind):
    from hermes_agent_sync.safe_io import ConcurrentEdit, SafeProfile
    from hermes_agent_sync.snapshot import FileSnapshot

    path = "SOUL.md"
    file = tmp_path / path
    if kind != "created":
        file.write_bytes(b"reviewed")
    with SafeProfile(tmp_path).locked((path,)) as locked:
        expected = locked.read(path)
        if kind == "mode":
            file.chmod(0o755)
        elif kind == "removed":
            file.unlink()
        else:
            file.write_bytes(b"external edit")
        state = file.read_bytes() if file.exists() else None
        with pytest.raises(ConcurrentEdit):
            locked.apply(path, expected, FileSnapshot(path, b"approved", 0o100644))
        assert (file.read_bytes() if file.exists() else None) == state


@pytest.mark.parametrize("path", ["memories/USER.md", "memories/MEMORY.md"])
def test_memory_writes_exact_0600_without_exec(tmp_path, path):
    from hermes_agent_sync.safe_io import IoError, SafeProfile
    from hermes_agent_sync.snapshot import FileSnapshot

    with SafeProfile(tmp_path).locked((path,)) as locked:
        with pytest.raises(IoError):
            locked.apply(path, None, FileSnapshot(path, b"unexecuted", 0o100755))
        locked.apply(path, None, FileSnapshot(path, b"fixture", 0o100644))
        assert (tmp_path / path).stat().st_mode & 0o777 == 0o600
        assert locked.read(path).mode == 0o100644


@pytest.mark.parametrize(
    "paths",
    [
        ("SOUL.md", "SOUL.md"),
        ("skills/a", "skills/a/b"),
        ("../outside",),
        ("/absolute",),
        ("skills//a",),
        ("skills/./a",),
        ("skills/a\\b",),
        ("sync.yaml",),
        ("skills/x/sync.yaml",),
        (".git/config",),
        ("config.yaml",),
        ("profiles/work/SOUL.md",),
        ("memories/USER.md.lock",),
        ("skills/a.key",),
        ("SOUL.md\n",),
        ("skills/a.lock/b",),
        ("SOUL.md", "SOUL.md.lock/x"),
    ],
)
def test_invalid_or_unsafe_lock_paths_do_not_mutate(tmp_path, paths):
    from hermes_agent_sync.safe_io import IoError, SafeProfile

    before = sorted(tmp_path.iterdir())
    with pytest.raises(IoError), SafeProfile(tmp_path).locked(paths):
        pytest.fail("Unsafe lock scope was accepted")
    assert sorted(tmp_path.iterdir()) == before


def test_locked_profile_cannot_escape_scope_or_lifetime(tmp_path):
    from hermes_agent_sync.safe_io import IoError, SafeProfile

    with SafeProfile(tmp_path).locked(("SOUL.md",)) as locked:
        with pytest.raises(IoError):
            locked.read("USER.md")
        with pytest.raises(IoError):
            locked.apply("USER.md", None, None)
    with pytest.raises(IoError):
        locked.read("SOUL.md")


@pytest.mark.parametrize(
    "kind",
    [
        "file-link",
        "dir-link",
        "root-link",
        "ancestor-link",
        "hardlink",
        "fifo",
        "directory",
        "file-parent",
        "lock-link",
        "lock-hardlink",
        "lock-fifo",
        "lock-directory",
    ],
)
def test_unsafe_profile_and_support_objects_are_rejected(tmp_path, kind):
    from hermes_agent_sync.safe_io import IoError, SafeProfile

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret"
    secret.write_bytes(b"private-fixture")
    root = tmp_path / "profile"
    root.mkdir()
    path = "SOUL.md"
    if kind == "file-link":
        (root / path).symlink_to(secret)
    elif kind == "dir-link":
        (root / "skills").symlink_to(outside, target_is_directory=True)
        path = "skills/new"
    elif kind == "root-link":
        root.rmdir()
        root.symlink_to(outside, target_is_directory=True)
    elif kind == "ancestor-link":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        root = alias / "profile"
    elif kind == "hardlink":
        os.link(secret, root / path)
    elif kind == "fifo":
        os.mkfifo(root / path)
    elif kind == "directory":
        (root / path).mkdir()
    elif kind == "file-parent":
        (root / "skills").write_bytes(b"not a directory")
        path = "skills/new"
    elif kind == "lock-link":
        (root / (path + ".lock")).symlink_to(secret)
    elif kind == "lock-hardlink":
        os.link(secret, root / (path + ".lock"))
    elif kind == "lock-fifo":
        os.mkfifo(root / (path + ".lock"))
    else:
        (root / (path + ".lock")).mkdir()
    with pytest.raises(IoError), SafeProfile(root).locked((path,)):
        pytest.fail("Unsafe object was accepted")
    assert secret.read_bytes() == b"private-fixture"
    assert sorted(p.name for p in outside.iterdir()) == ["secret"]


@pytest.mark.parametrize("kind", ["root", "ancestor", "directory", "file", "lock"])
def test_late_binding_swaps_block_apply_without_writing_elsewhere(tmp_path, kind):
    from hermes_agent_sync.safe_io import IoError, SafeProfile
    from hermes_agent_sync.snapshot import FileSnapshot

    top = tmp_path / "top"
    root = top / "profile"
    target = root / "skills/a/SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"reviewed")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_bytes(b"outside")
    with pytest.raises(IoError), SafeProfile(root).locked(("skills/a/SKILL.md",)) as locked:
        before = locked.read("skills/a/SKILL.md")
        if kind in {"root", "ancestor", "directory"}:
            binding = {"root": root, "ancestor": top, "directory": target.parent}[kind]
            binding.rename(binding.with_name(binding.name + "-moved"))
            binding.symlink_to(outside, target_is_directory=True)
        elif kind == "file":
            target.unlink()
            target.symlink_to(outside / "SKILL.md")
        else:
            lock = target.with_name(target.name + ".lock")
            lock.rename(lock.with_name("old.lock"))
            lock.write_bytes(b"")
        locked.apply(
            "skills/a/SKILL.md", before, FileSnapshot("skills/a/SKILL.md", b"approved", 0o100644)
        )
    assert (outside / "SKILL.md").read_bytes() == b"outside"


@pytest.mark.parametrize("path", ["USER.md", "memories/USER.md", "skills/x/SKILL.md"])
def test_native_subprocess_flock_contends_and_release_preserves_lock(tmp_path, path):
    from hermes_agent_sync.safe_io import BusyError, SafeProfile

    lock = tmp_path / (path + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import fcntl,sys; "
        "f=open(sys.argv[1], 'a+b'); fcntl.flock(f, fcntl.LOCK_EX); "
        "print('held',flush=True); sys.stdin.readline()"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "held"
        with pytest.raises(BusyError), SafeProfile(tmp_path).locked((path,)):
            pytest.fail("Native lock was ignored")
    finally:
        process.communicate("release\n", timeout=5)
    assert process.returncode == 0
    inode = lock.stat().st_ino
    with SafeProfile(tmp_path).locked((path,)) as locked:
        assert locked.read(path) is None
    assert lock.stat().st_ino == inode


def test_profile_locks_block_subprocess_and_release_every_handle_on_error(tmp_path):
    from hermes_agent_sync.safe_io import BusyError, SafeProfile

    code = (
        "import fcntl,sys; f=open(sys.argv[1], 'a+b'); fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)"
    )
    profile = SafeProfile(tmp_path)
    with profile.locked(("Z.md",)):
        with pytest.raises(BusyError), profile.locked(("A.md", "Z.md")):
            pytest.fail("Nested lock was accepted")
        # Failed batch released the earlier A lock, but not the outer Z lock.
        for name, success in [("A.md", True), ("Z.md", False)]:
            result = subprocess.run(
                [sys.executable, "-c", code, str(tmp_path / (name + ".lock"))],
                capture_output=True,
                timeout=5,
            )
            assert (result.returncode == 0) == success
    with profile.locked(("A.md", "Z.md")):
        pass


def test_journal_subprocess_contention_and_mutation_requires_lock(tmp_path):
    from hermes_agent_sync.safe_io import BusyError, IoError, JournalStore

    store = JournalStore(tmp_path / "journal")
    with pytest.raises(IoError):
        store.write({})
    with pytest.raises(IoError):
        store.clear()
    code = (
        "from pathlib import Path; import sys; "
        "from hermes_agent_sync.safe_io import JournalStore; "
        "s=JournalStore(Path(sys.argv[1])); "
        "ctx=s.locked(); ctx.__enter__(); "
        "print('held',flush=True); sys.stdin.readline(); ctx.__exit__(None,None,None)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(store.path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "held"
        with pytest.raises(BusyError), store.locked():
            pytest.fail("Cross-process journal lock ignored")
    finally:
        process.communicate("release\n", timeout=5)
    with store.locked():
        with pytest.raises(BusyError), store.locked():
            pytest.fail("Reentrant journal lock was accepted")
        store.write({"durable": True})


@pytest.mark.parametrize(
    "kind",
    [
        "root-link",
        "ancestor-link",
        "file-link",
        "hardlink",
        "fifo",
        "directory",
        "unreadable",
        "lock-link",
        "lock-hardlink",
        "lock-fifo",
        "lock-directory",
    ],
)
def test_journal_rejects_unsafe_objects_without_touching_target(tmp_path, kind):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret"
    secret.write_bytes(b'{"private-fixture":true}')
    directory = tmp_path / "journal"
    directory.mkdir()
    name = "journal.json"
    if kind == "root-link":
        directory.rmdir()
        directory.symlink_to(outside, target_is_directory=True)
    elif kind == "ancestor-link":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        directory = alias / "journal"
    elif kind.endswith("link") or kind.startswith("lock-"):
        name = "journal.lock" if kind.startswith("lock-") else "journal.json"
        if "hardlink" in kind:
            os.link(secret, directory / name)
        elif "fifo" in kind:
            os.mkfifo(directory / name)
        elif "directory" in kind:
            (directory / name).mkdir()
        else:
            (directory / name).symlink_to(secret)
    elif kind == "fifo":
        os.mkfifo(directory / name)
    elif kind == "directory":
        (directory / name).mkdir()
    elif kind == "unreadable":
        (directory / name).write_bytes(b"{}")
        (directory / name).chmod(0)
    store = JournalStore(directory)
    with pytest.raises(IoError), store.locked():
        store.write({"new": True})
    assert secret.read_bytes() == b'{"private-fixture":true}'
    assert sorted(p.name for p in outside.iterdir()) == ["secret"]


@pytest.mark.parametrize("target", ["journal", "profile"])
@pytest.mark.parametrize("fault", ["replace", "file-fsync", "dir-fsync"])
def test_atomic_write_failure_has_no_partial_bytes(tmp_path, monkeypatch, target, fault):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    if target == "journal":
        store = safe_io.JournalStore(tmp_path / "journal")
        context = store.locked()
    else:
        (tmp_path / "SOUL.md").write_bytes(b"before")
        context = safe_io.SafeProfile(tmp_path).locked(("SOUL.md",))
    with context as locked:
        if target == "journal":
            store.write({"value": "before"})
            path = store.path / "journal.json"
            before = path.read_bytes()
            after = b'{"value":"after"}'

            def action():
                store.write({"value": "after"})
        else:
            path = tmp_path / "SOUL.md"
            before, after = b"before", b"after"
            expected = locked.read("SOUL.md")

            def action():
                locked.apply("SOUL.md", expected, FileSnapshot("SOUL.md", after, 0o100644))

        original = os.fsync

        def fail_fsync(fd):
            directory = stat.S_ISDIR(os.fstat(fd).st_mode)
            if directory == (fault == "dir-fsync"):
                raise OSError("private secret raw error")
            return original(fd)

        def fail_replace(*args, **kwargs):
            assert path.read_bytes() == before
            raise OSError("private secret raw error")

        with monkeypatch.context() as patch:
            if fault == "replace":
                patch.setattr(os, "replace", fail_replace)
            else:
                patch.setattr(os, "fsync", fail_fsync)
            with pytest.raises(safe_io.IoError) as captured:
                action()
            assert "secret" not in str(captured.value)
        assert path.read_bytes() == (after if fault == "dir-fsync" else before)
        assert not list(path.parent.glob(".sync-*"))


def test_apply_rechecks_after_temp_fsync_and_preserves_concurrent_bytes(tmp_path, monkeypatch):
    from hermes_agent_sync.safe_io import ConcurrentEdit, SafeProfile
    from hermes_agent_sync.snapshot import FileSnapshot

    file = tmp_path / "SOUL.md"
    file.write_bytes(b"reviewed")
    with SafeProfile(tmp_path).locked(("SOUL.md",)) as locked:
        expected = locked.read("SOUL.md")
        original = os.fsync
        changed = False

        def edit(fd):
            nonlocal changed
            if not changed and stat.S_ISREG(os.fstat(fd).st_mode):
                file.write_bytes(b"uncooperative edit")
                changed = True
            return original(fd)

        monkeypatch.setattr(os, "fsync", edit)
        with pytest.raises(ConcurrentEdit):
            locked.apply("SOUL.md", expected, FileSnapshot("SOUL.md", b"approved", 0o100644))
        assert file.read_bytes() == b"uncooperative edit"
        assert not list(tmp_path.glob(".sync-*"))


def test_fsynced_temp_replacement_with_symlink_is_not_installed(tmp_path, monkeypatch):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    file = tmp_path / "SOUL.md"
    file.write_bytes(b"reviewed")
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    with safe_io.SafeProfile(tmp_path).locked(("SOUL.md",)) as locked:
        expected = locked.read("SOUL.md")
        original = os.fsync
        changed = False

        def swap_temp(fd):
            nonlocal changed
            result = original(fd)
            if not changed and stat.S_ISREG(os.fstat(fd).st_mode):
                temporary = next(tmp_path.glob(".sync-*"))
                temporary.unlink()
                temporary.symlink_to(outside)
                changed = True
            return result

        monkeypatch.setattr(os, "fsync", swap_temp)
        with pytest.raises(safe_io.IoError):
            locked.apply("SOUL.md", expected, FileSnapshot("SOUL.md", b"approved", 0o100644))
        assert not file.is_symlink()
        assert file.read_bytes() == b"reviewed"
        assert outside.read_bytes() == b"outside"


def test_journal_size_limit_stops_streaming_encode_early(tmp_path, monkeypatch):
    from hermes_agent_sync import safe_io

    monkeypatch.setattr(safe_io, "MAX_JOURNAL_BYTES", 32)
    store = safe_io.JournalStore(tmp_path / "journal")
    with store.locked():
        with pytest.raises(safe_io.IoError, match="limit"):
            store.write({"payload": "a" * 1000})
        assert store.read() is None


@pytest.mark.parametrize("target", ["profile", "journal"])
def test_zero_mode_lock_is_rejected_even_by_privileged_process(tmp_path, target):
    from hermes_agent_sync.safe_io import IoError, JournalStore, SafeProfile

    if target == "journal":
        root = tmp_path / "journal"
        root.mkdir()
        lock = root / "journal.lock"
        context = JournalStore(root).locked()
    else:
        lock = tmp_path / "SOUL.md.lock"
        context = SafeProfile(tmp_path).locked(("SOUL.md",))
    lock.write_bytes(b"")
    lock.chmod(0)
    with pytest.raises(IoError), context:
        pytest.fail("Unreadable lock was accepted")


@pytest.mark.parametrize("kind", ["hardlink", "fifo", "directory", "unreadable"])
def test_late_unsafe_selected_file_is_not_absence(tmp_path, kind):
    from hermes_agent_sync.safe_io import IoError, SafeProfile

    path = tmp_path / "SOUL.md"
    with SafeProfile(tmp_path).locked(("SOUL.md",)) as locked:
        if kind == "hardlink":
            other = tmp_path / "other"
            other.write_bytes(b"outside")
            os.link(other, path)
        elif kind == "fifo":
            os.mkfifo(path)
        elif kind == "directory":
            path.mkdir()
        else:
            path.write_bytes(b"unreadable")
            path.chmod(0)
        with pytest.raises(IoError):
            locked.read("SOUL.md")
        with pytest.raises(IoError):
            locked.apply("SOUL.md", None, None)


def test_file_size_limits_bound_both_reads_and_writes(tmp_path, monkeypatch):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    assert safe_io.MAX_FILE_BYTES == 16 * 1024 * 1024
    monkeypatch.setattr(safe_io, "MAX_FILE_BYTES", 8)
    with safe_io.SafeProfile(tmp_path).locked(("SOUL.md",)) as locked:
        with pytest.raises(safe_io.IoError):
            locked.apply("SOUL.md", None, FileSnapshot("SOUL.md", b"012345678", 0o100644))
        assert locked.read("SOUL.md") is None
        (tmp_path / "SOUL.md").write_bytes(b"012345678")
        with pytest.raises(safe_io.IoError):
            locked.read("SOUL.md")
        assert (tmp_path / "SOUL.md").read_bytes() == b"012345678"


def test_journal_read_size_limit_does_not_parse_truncated_data(tmp_path, monkeypatch):
    from hermes_agent_sync import safe_io

    assert safe_io.MAX_JOURNAL_BYTES == 200 * 1024 * 1024
    store = safe_io.JournalStore(tmp_path / "journal")
    with store.locked():
        store.write({"fixture": "large"})
    monkeypatch.setattr(safe_io, "MAX_JOURNAL_BYTES", 8)
    with pytest.raises(safe_io.IoError):
        safe_io.JournalStore(store.path).read()


def test_missing_profile_root_is_never_created(tmp_path):
    from hermes_agent_sync.safe_io import IoError, SafeProfile

    missing = tmp_path / "missing"
    with pytest.raises(IoError), SafeProfile(missing).locked(("SOUL.md",)):
        pytest.fail("Missing root was accepted")
    assert not missing.exists()


@pytest.mark.parametrize("path", ["SOUL.md", "skills/example/run.sh"])
def test_normal_file_permissions_and_no_execution(tmp_path, path):
    from hermes_agent_sync.safe_io import SafeProfile
    from hermes_agent_sync.snapshot import FileSnapshot

    marker = tmp_path / "executed"
    payload = ("#!/bin/sh\ntouch " + str(marker) + "\n").encode()
    with SafeProfile(tmp_path).locked((path,)) as locked:
        desired = FileSnapshot(path, payload, 0o100644)
        locked.apply(path, None, desired)
        assert (tmp_path / path).stat().st_mode & 0o777 == 0o644
        executable = FileSnapshot(path, payload, 0o100755)
        locked.apply(path, desired, executable)
        assert (tmp_path / path).stat().st_mode & 0o777 == 0o755
    assert not marker.exists()


def test_sorted_locks_and_durable_directory_creation(tmp_path, monkeypatch):
    from hermes_agent_sync import safe_io

    names = []
    synced_directories = []
    original_lock = safe_io._lock
    original_sync = os.fsync

    def observe_lock(parent, name):
        names.append(name)
        return original_lock(parent, name)

    def observe_sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            synced_directories.append(os.fstat(fd).st_ino)
        return original_sync(fd)

    monkeypatch.setattr(safe_io, "_lock", observe_lock)
    monkeypatch.setattr(os, "fsync", observe_sync)
    with safe_io.SafeProfile(tmp_path).locked(("skills/z/x", "SOUL.md", "skills/a/x")):
        assert names == ["SOUL.md.lock", "x.lock", "x.lock"]
    for directory in (tmp_path, tmp_path / "skills", tmp_path / "skills/a", tmp_path / "skills/z"):
        assert directory.stat().st_ino in synced_directories


@pytest.mark.parametrize("kind", ["root", "ancestor"])
def test_journal_late_directory_swap_blocks_mutation(tmp_path, kind):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    top = tmp_path / "top"
    directory = top / "journal"
    outside = tmp_path / "outside"
    outside.mkdir()
    store = JournalStore(directory)
    with pytest.raises(IoError), store.locked():
        store.write({"reviewed": True})
        binding = directory if kind == "root" else top
        binding.rename(binding.with_name(binding.name + "-moved"))
        binding.symlink_to(outside, target_is_directory=True)
        store.write({"approved": True})
    assert not list(outside.iterdir())


@pytest.mark.parametrize("target", ["journal", "profile"])
def test_atomic_readers_observe_only_complete_versions(tmp_path, target):
    import threading

    from hermes_agent_sync.safe_io import JournalStore, SafeProfile
    from hermes_agent_sync.snapshot import FileSnapshot

    one, two = b"a" * 100_000, b"b" * 130_000
    if target == "profile":
        path = tmp_path / "SOUL.md"
        path.write_bytes(one)
        context = SafeProfile(tmp_path).locked(("SOUL.md",))
        versions = {one, two}
    else:
        store = JournalStore(tmp_path / "journal")
        with store.locked():
            store.write({"value": one.decode()})
        path = store.path / "journal.json"
        versions = {path.read_bytes(), b'{"value":"' + two + b'"}'}
        context = store.locked()
    stop = threading.Event()
    failures = []
    observed = threading.Event()

    def reader():
        while not stop.is_set():
            value = path.read_bytes()
            if value not in versions:
                failures.append(len(value))
            observed.set()

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        assert observed.wait(5)
        with context as locked:
            for data in (two, one, two):
                if target == "profile":
                    locked.apply(
                        "SOUL.md", locked.read("SOUL.md"), FileSnapshot("SOUL.md", data, 0o100644)
                    )
                else:
                    store.write({"value": data.decode()})
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert not failures


@pytest.mark.parametrize("target", ["journal", "profile"])
def test_post_delete_verification_rejects_silent_unlink_failure(tmp_path, monkeypatch, target):
    from hermes_agent_sync.safe_io import IoError, JournalStore, SafeProfile

    if target == "profile":
        (tmp_path / "SOUL.md").write_bytes(b"before")
        context = SafeProfile(tmp_path).locked(("SOUL.md",))
    else:
        store = JournalStore(tmp_path / "journal")
        context = store.locked()
    with context as locked:
        if target == "journal":
            store.write({"before": True})
        original = os.unlink

        def silent(path, *args, **kwargs):
            if path in {"journal.json", "SOUL.md"}:
                return None
            return original(path, *args, **kwargs)

        monkeypatch.setattr(os, "unlink", silent)
        with pytest.raises(IoError):
            if target == "journal":
                store.clear()
            else:
                locked.apply("SOUL.md", locked.read("SOUL.md"), None)


def test_journal_rejects_non_utf8_encoding(tmp_path):
    from hermes_agent_sync.safe_io import IoError, JournalStore

    store = JournalStore(tmp_path / "journal")
    with store.locked():
        (store.path / "journal.json").write_bytes('{"fixture":true}'.encode("utf-16"))
        with pytest.raises(IoError):
            store.read()


@pytest.mark.parametrize("target", ["journal", "profile"])
def test_missing_descriptor_capability_fails_closed(tmp_path, monkeypatch, target):
    from hermes_agent_sync.safe_io import IoError, JournalStore, SafeProfile

    monkeypatch.setattr(os, "supports_dir_fd", set())
    context = (
        JournalStore(tmp_path / "journal").locked()
        if target == "journal"
        else SafeProfile(tmp_path).locked(("SOUL.md",))
    )
    with pytest.raises(IoError), context:
        pytest.fail("Unsupported descriptor IO was accepted")


def test_restart_after_abrupt_process_exit_reads_fsynced_journal(tmp_path):
    from hermes_agent_sync.safe_io import JournalStore

    directory = tmp_path / "journal"
    code = (
        "from pathlib import Path; import os,sys; "
        "from hermes_agent_sync.safe_io import JournalStore; "
        "s=JournalStore(Path(sys.argv[1])); ctx=s.locked(); ctx.__enter__(); "
        "s.write({'pending':['SOUL.md'],'version':1}); os._exit(0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(directory)], capture_output=True, timeout=5
    )
    assert result.returncode == 0, result.stderr
    store = JournalStore(directory)
    assert store.read() == {"pending": ["SOUL.md"], "version": 1}
    with store.locked():
        store.clear()
    assert store.read() is None


@pytest.mark.parametrize("target", ["journal", "profile"])
def test_failed_lock_fsync_releases_handle(tmp_path, monkeypatch, target):
    from hermes_agent_sync.safe_io import IoError, JournalStore, SafeProfile

    store = JournalStore(tmp_path / "journal") if target == "journal" else SafeProfile(tmp_path)

    def context():
        return store.locked() if target == "journal" else store.locked(("SOUL.md",))

    original = os.fsync
    count = 0

    def fail(fd):
        nonlocal count
        if stat.S_ISREG(os.fstat(fd).st_mode):
            count += 1
            raise OSError("private-fixture")
        return original(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail)
        with pytest.raises(IoError), context():
            pytest.fail("Failed lock durability ignored")
    assert count == 1
    with context():
        pass


@pytest.mark.parametrize("target", ["profile", "journal"])
def test_atomic_temp_collision_preserves_unrelated_bytes_and_mode(tmp_path, monkeypatch, target):
    from types import SimpleNamespace

    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    if target == "journal":
        store = safe_io.JournalStore(tmp_path / "journal")
        context = store.locked()
    else:
        (tmp_path / "SOUL.md").write_bytes(b"reviewed")
        context = safe_io.SafeProfile(tmp_path).locked(("SOUL.md",))
    with context as locked:
        if target == "journal":
            store.write({"unfinished": True})
            directory = store.path
            destination = directory / "journal.json"

            def action():
                store.write({"unexpected": True})
        else:
            directory = tmp_path
            destination = directory / "SOUL.md"
            before = locked.read("SOUL.md")

            def action():
                locked.apply("SOUL.md", before, FileSnapshot("SOUL.md", b"approved", 0o100644))

        destination_bytes = destination.read_bytes()
        temporary = directory / (".sync-" + "0" * 32)
        payload = b"unrelated preexisting\x00\xff\r\n"
        temporary.write_bytes(payload)
        temporary.chmod(0o751)
        inode = temporary.stat().st_ino
        monkeypatch.setattr(safe_io.uuid, "uuid4", lambda: SimpleNamespace(hex="0" * 32))
        with pytest.raises(safe_io.IoError):
            action()
        assert temporary.exists(), "collision cleanup deleted an unowned temporary"
        assert temporary.read_bytes() == payload
        assert stat.S_IMODE(temporary.stat().st_mode) == 0o751
        assert temporary.stat().st_ino == inode
        assert destination.read_bytes() == destination_bytes


@pytest.mark.parametrize("target", ["profile", "journal"])
@pytest.mark.parametrize("replacement", ["regular", "symlink", "hardlink"])
def test_atomic_temp_cleanup_preserves_late_swapped_entry(
    tmp_path, monkeypatch, target, replacement
):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    if target == "journal":
        store = safe_io.JournalStore(tmp_path / "journal")
        context = store.locked()
    else:
        (tmp_path / "SOUL.md").write_bytes(b"reviewed")
        context = safe_io.SafeProfile(tmp_path).locked(("SOUL.md",))
    with context as locked:
        if target == "journal":
            store.write({"unfinished": True})
            directory = store.path
            destination = directory / "journal.json"

            def action():
                store.write({"unexpected": True})
        else:
            directory = tmp_path
            destination = directory / "SOUL.md"
            before = locked.read("SOUL.md")

            def action():
                locked.apply("SOUL.md", before, FileSnapshot("SOUL.md", b"approved", 0o100644))

        before_bytes = destination.read_bytes()
        unrelated = tmp_path / "unrelated"
        unrelated.write_bytes(b"unrelated data\x00\xff")
        unrelated.chmod(0o751)
        original_sync = os.fsync
        swapped = []

        def swap_after_sync(fd):
            result = original_sync(fd)
            if not swapped and stat.S_ISREG(os.fstat(fd).st_mode):
                temporary = next(directory.glob(".sync-*"))
                temporary.unlink()
                if replacement == "symlink":
                    temporary.symlink_to(unrelated)
                elif replacement == "hardlink":
                    os.link(unrelated, temporary)
                else:
                    temporary.write_bytes(unrelated.read_bytes())
                    temporary.chmod(0o751)
                swapped.append((temporary, temporary.lstat()))
            return result

        monkeypatch.setattr(os, "fsync", swap_after_sync)
        with pytest.raises(safe_io.ConcurrentEdit):
            action()
        assert swapped
        temporary, info = swapped[0]
        assert os.path.lexists(temporary), "cleanup deleted a swapped, unowned entry"
        assert temporary.lstat().st_ino == info.st_ino
        assert stat.S_IMODE(temporary.lstat().st_mode) == stat.S_IMODE(info.st_mode)
        assert temporary.read_bytes() == b"unrelated data\x00\xff"
        assert unrelated.read_bytes() == b"unrelated data\x00\xff"
        assert stat.S_IMODE(unrelated.stat().st_mode) == 0o751
        assert destination.read_bytes() == before_bytes


@pytest.mark.parametrize("persistent", [False, True])
def test_failed_journal_clear_keeps_exact_recoverable_record(tmp_path, monkeypatch, persistent):
    from hermes_agent_sync import safe_io

    store = safe_io.JournalStore(tmp_path / "journal")
    raw = b'{ "unfinished": ["SOUL.md"], "version": 1 }\n'
    with store.locked():
        path = store.path / "journal.json"
        path.write_bytes(raw)
        path.chmod(0o600)
        original_sync = os.fsync
        failed = False

        def fail_directory(fd):
            nonlocal failed
            if stat.S_ISDIR(os.fstat(fd).st_mode) and (persistent or not failed):
                failed = True
                raise OSError("private clear failure")
            return original_sync(fd)

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail_directory)
            with pytest.raises(safe_io.IoError) as captured:
                store.clear()
            assert "private" not in str(captured.value)
        assert failed
        assert safe_io.JournalStore(store.path).read() == {
            "unfinished": ["SOUL.md"],
            "version": 1,
        }, "failed clear discarded the recovery journal"
        assert path.read_bytes() == raw
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert not list(store.path.glob(".sync-*"))
        assert store._lock_fd is not None
        with pytest.raises(safe_io.BusyError), safe_io.JournalStore(store.path).locked():
            pytest.fail("failed clear released the journal lock")
        store.clear()
    assert safe_io.JournalStore(store.path).read() is None


@pytest.mark.parametrize("new_kind", ["regular", "symlink"])
def test_failed_clear_recovery_never_overwrites_new_journal(tmp_path, monkeypatch, new_kind):
    from hermes_agent_sync import safe_io

    store = safe_io.JournalStore(tmp_path / "journal")
    with store.locked():
        store.write({"unfinished": "old"})
        path = store.path / "journal.json"
        other = tmp_path / "other"
        other.write_bytes(b'{"new":"unrelated"}')
        other.chmod(0o751)
        original_sync = os.fsync
        replaced = []

        def fail_after_unlink(fd):
            if not replaced and stat.S_ISDIR(os.fstat(fd).st_mode):
                assert not path.exists()
                if new_kind == "symlink":
                    path.symlink_to(other)
                else:
                    path.write_bytes(other.read_bytes())
                    path.chmod(0o751)
                replaced.append(path.lstat().st_ino)
                raise OSError("private clear failure")
            return original_sync(fd)

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail_after_unlink)
            with pytest.raises(safe_io.IoError):
                store.clear()
        assert path.lstat().st_ino == replaced[0]
        assert path.read_bytes() == b'{"new":"unrelated"}'
        assert other.read_bytes() == b'{"new":"unrelated"}'
        if new_kind == "symlink":
            assert path.is_symlink()
            with pytest.raises(safe_io.IoError):
                store.read()
        else:
            assert stat.S_IMODE(path.stat().st_mode) == 0o751
            assert safe_io.JournalStore(store.path).read() == {"new": "unrelated"}


def test_restart_after_failed_clear_and_abrupt_exit_recovers_journal(tmp_path):
    from hermes_agent_sync.safe_io import JournalStore

    directory = tmp_path / "journal"
    code = """
import os
import stat
import sys
from pathlib import Path
from hermes_agent_sync.safe_io import IoError, JournalStore
store = JournalStore(Path(sys.argv[1]))
with store.locked():
    store.write({"unfinished": ["SOUL.md"], "version": 1})
    original = os.fsync
    def fail(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("injected directory fsync failure")
        return original(fd)
    os.fsync = fail
    try:
        store.clear()
    except IoError:
        os._exit(0)
    os._exit(9)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(directory)], capture_output=True, timeout=5
    )
    assert result.returncode == 0, result.stderr
    store = JournalStore(directory)
    assert store.read() == {"unfinished": ["SOUL.md"], "version": 1}
    with store.locked():
        store.clear()
    assert store.read() is None


def test_failed_clear_recovery_cleanup_preserves_swap_after_publication(tmp_path, monkeypatch):
    from hermes_agent_sync import safe_io

    store = safe_io.JournalStore(tmp_path / "journal")
    with store.locked():
        store.write({"unfinished": True})
        original_sync, original_link = os.fsync, os.link
        swapped = []
        failed = False

        def fail_once(fd):
            nonlocal failed
            if not failed and stat.S_ISDIR(os.fstat(fd).st_mode):
                failed = True
                raise OSError("injected clear failure")
            return original_sync(fd)

        def swap_after_link(source, target, *args, **kwargs):
            result = original_link(source, target, *args, **kwargs)
            temporary = store.path / source
            temporary.unlink()
            temporary.write_bytes(b"unrelated recovery swap")
            temporary.chmod(0o751)
            swapped.append(temporary)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail_once)
            patch.setattr(os, "link", swap_after_link)
            with pytest.raises(safe_io.IoError):
                store.clear()
        assert swapped
        assert swapped[0].exists(), "recovery cleanup deleted an unrelated replacement"
        assert swapped[0].read_bytes() == b"unrelated recovery swap"
        assert stat.S_IMODE(swapped[0].stat().st_mode) == 0o751
        assert safe_io.JournalStore(store.path).read() == {"unfinished": True}


def test_failed_clear_restore_publication_does_not_clobber_last_moment_journal(
    tmp_path, monkeypatch
):
    from hermes_agent_sync import safe_io

    store = safe_io.JournalStore(tmp_path / "journal")
    with store.locked():
        store.write({"unfinished": "old"})
        path = store.path / "journal.json"
        original_sync, original_link = os.fsync, os.link
        failed = False
        linked = False

        def fail_once(fd):
            nonlocal failed
            if not failed and stat.S_ISDIR(os.fstat(fd).st_mode):
                failed = True
                raise OSError("injected clear failure")
            return original_sync(fd)

        def create_before_link(source, target, *args, **kwargs):
            nonlocal linked
            assert target == "journal.json"
            assert not path.exists()
            path.write_bytes(b'{"unfinished":"new"}')
            path.chmod(0o640)
            linked = True
            return original_link(source, target, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail_once)
            patch.setattr(os, "link", create_before_link)
            with pytest.raises(safe_io.IoError):
                store.clear()
        assert linked
        assert path.read_bytes() == b'{"unfinished":"new"}'
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
        assert safe_io.JournalStore(store.path).read() == {"unfinished": "new"}


@pytest.mark.parametrize(
    ("target", "point"),
    [("profile", "fsync"), ("journal", "fsync"), ("restore", "fsync"), ("restore", "link")],
)
@pytest.mark.parametrize("coarse_metadata", [False, True])
def test_atomic_temp_cleanup_preserves_same_inode_content_edit(
    tmp_path, monkeypatch, target, point, coarse_metadata
):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    if target == "profile":
        (tmp_path / "SOUL.md").write_bytes(b"reviewed")
        context = safe_io.SafeProfile(tmp_path).locked(("SOUL.md",))
    else:
        store = safe_io.JournalStore(tmp_path / "journal")
        context = store.locked()
    with context as locked:
        if target == "profile":
            directory, destination = tmp_path, tmp_path / "SOUL.md"
            before = locked.read("SOUL.md")

            def action():
                locked.apply("SOUL.md", before, FileSnapshot("SOUL.md", b"approved", 0o100644))
        else:
            store.write({"unfinished": True})
            directory, destination = store.path, store.path / "journal.json"

            def action():
                if target == "restore":
                    store.clear()
                else:
                    store.write({"unexpected": True})

        before_bytes = destination.read_bytes()
        original_sync, original_link = os.fsync, os.link
        edited = []
        failed = False

        def edit(temporary):
            info = temporary.stat()
            payload = b"x" * info.st_size
            temporary.write_bytes(payload)
            assert temporary.stat().st_ino == info.st_ino
            assert temporary.stat().st_size == info.st_size
            edited.append((temporary, info, payload))

        def sync(fd):
            nonlocal failed
            if target == "restore" and not failed and stat.S_ISDIR(os.fstat(fd).st_mode):
                failed = True
                raise OSError("private clear failure")
            result = original_sync(fd)
            if point == "fsync" and not edited and stat.S_ISREG(os.fstat(fd).st_mode):
                edit(next(directory.glob(".sync-*")))
            return result

        def link(source, destination, *args, **kwargs):
            result = original_link(source, destination, *args, **kwargs)
            edit(directory / source)
            return result

        fingerprint = safe_io._fingerprint

        def coarse_fingerprint(info):
            # Model a filesystem whose timestamp resolution cannot distinguish
            # a same-size rewrite. Inode, size and every other field stay real.
            return fingerprint(info)[:7] + (0, 0)

        with monkeypatch.context() as patch:
            if coarse_metadata:
                patch.setattr(safe_io, "_fingerprint", coarse_fingerprint)
            patch.setattr(os, "fsync", sync)
            if point == "link":
                patch.setattr(os, "link", link)
            with pytest.raises(Exception) as caught:
                action()
        assert isinstance(caught.value, safe_io.IoError)
        assert edited
        temporary, info, payload = edited[0]
        assert temporary.exists(), "cleanup deleted same-inode edited bytes"
        assert temporary.stat().st_ino == info.st_ino
        assert temporary.stat().st_mode == info.st_mode
        assert temporary.read_bytes() == payload
        if target != "restore":
            assert destination.read_bytes() == before_bytes
        elif point == "fsync":
            assert not destination.exists()


@pytest.mark.parametrize("fault", ["write", "fchmod"])
def test_atomic_temp_early_failure_preserves_unestablished_ownership(tmp_path, monkeypatch, fault):
    from hermes_agent_sync import safe_io
    from hermes_agent_sync.snapshot import FileSnapshot

    (tmp_path / "SOUL.md").write_bytes(b"reviewed")
    with safe_io.SafeProfile(tmp_path).locked(("SOUL.md",)) as locked:
        before = locked.read("SOUL.md")
        original_write = os.write

        def fail(fd, value):
            if fault == "write":
                original_write(fd, value[:2])
            raise OSError("private early write failure")

        with monkeypatch.context() as patch:
            patch.setattr(os, fault, fail)
            with pytest.raises(safe_io.IoError):
                locked.apply("SOUL.md", before, FileSnapshot("SOUL.md", b"approved", 0o100644))
        temporaries = list(tmp_path.glob(".sync-*"))
        assert len(temporaries) == 1, "unestablished ownership must preserve the temporary"
        assert temporaries[0].read_bytes() == (b"ap" if fault == "write" else b"")
        assert (tmp_path / "SOUL.md").read_bytes() == b"reviewed"
