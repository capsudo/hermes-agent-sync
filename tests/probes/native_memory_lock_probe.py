#!/usr/bin/env python3
"""Isolated installed-writer probe against the actual installed MemoryStore.

Run this standalone script with
${HERMES_TEST_PYTHON} -I native_memory_lock_probe.py --runtime ${HERMES_TEST_RUNTIME}
--scratch .scratch/native-memory. Only disposable synthetic profiles are touched.
This proves cooperating MemoryStore writers, NOT hosted plugin/UI deployment.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def wait_file(path, process):
    deadline = time.monotonic() + 15
    while not path.exists():
        if process.poll() is not None:
            out, err = process.communicate()
            raise AssertionError("Native child exited: " + out + err)
        if time.monotonic() > deadline:
            raise AssertionError("Native child readiness timeout")
        time.sleep(0.01)


class ConcurrentEdit(RuntimeError):
    pass


class BusyError(RuntimeError):
    pass


@contextlib.contextmanager
def shared_lock(path):
    """Probe-side POSIX protocol, same USER.md.lock inode as native MemoryStore."""
    fd = os.open(str(path) + ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BusyError from None
        yield
    finally:
        os.close(fd)


def compare_apply(path, before, after):
    """Harness CAS only; no claim that this is a native/public mutation API."""
    if path.read_bytes() != before:
        raise ConcurrentEdit
    fd, temporary = tempfile.mkstemp(prefix=".probe-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(after)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        assert path.read_bytes() == after
    finally:
        Path(temporary).unlink(missing_ok=True)


def imports(runtime):
    sys.path.insert(0, str(runtime))
    from tools.memory_tool import MemoryStore

    return MemoryStore


def child(args):
    home = Path(os.environ["HERMES_HOME"])
    assert home.is_relative_to(args.scratch)
    assert home.name == "profile" and home.parent.name.startswith("memory-guard-probe-")
    MemoryStore = imports(args.runtime)
    store = MemoryStore()
    # Deliberately cache OLD entries. _mutate MUST re-read after the lock.
    store.load_from_disk()
    original = MemoryStore._file_lock

    @contextlib.contextmanager
    def observed_lock(path):
        with original(path):
            Path(args.entered).write_text("native lock acquired")
            yield

    MemoryStore._file_lock = staticmethod(observed_lock)
    Path(args.ready).write_text("native writer ready with stale cached view")
    result = store.add("user", args.content)
    assert result.get("success") is True, result
    print(json.dumps(result, sort_keys=True))


def isolated(args):
    MemoryStore = imports(args.runtime)
    home = Path(os.environ["HERMES_HOME"])
    assert home.is_relative_to(args.scratch)
    assert home.name == "profile" and home.parent.name.startswith("memory-guard-probe-")
    memory_dir = home / "memories"
    memory_dir.mkdir()
    path = memory_dir / "USER.md"
    path.write_bytes(b"Synthetic original")
    path.chmod(0o600)
    # Actual config read/backup effects remain inside the disposable profile.
    (home / "config.yaml").write_text(
        "memory:\n  memory_enabled: true\n  user_profile_enabled: true\n"
        "  memory_char_limit: 2200\n  user_char_limit: 1375\n  write_approval: false\n"
    )
    reviewed = b"Synthetic original"
    desired = b"Synthetic synchronized"
    ready, entered = home / "ready", home / "entered"
    command = [
        sys.executable,
        "-I",
        sys.argv[0],
        "--runtime",
        str(args.runtime),
        "--scratch",
        str(args.scratch),
        "--child",
        "--ready",
        str(ready),
        "--entered",
        str(entered),
        "--content",
        "Synthetic native append",
    ]
    process = None
    try:
        with shared_lock(path):
            process = subprocess.Popen(
                command,
                env=dict(os.environ),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_file(ready, process)
            # A separate OS process contends on actual native USER.md.lock.
            time.sleep(0.2)
            assert process.poll() is None
            assert not entered.exists(), "Native writer did not share probe-side flock lock"
            compare_apply(path, reviewed, desired)
            assert path.read_bytes() == desired
            assert path.stat().st_mode & 0o777 == 0o600
            reviewed_after_sync = path.read_bytes()
        out, err = process.communicate(timeout=15)
        assert process.returncode == 0, out + err
        expected = b"Synthetic synchronized\n\xc2\xa7\nSynthetic native append"
        assert path.read_bytes() == expected, path.read_bytes()
        # Review after sync happened BEFORE the real native edit. The apply-time
        # reread/compare under shared lock must reject the old review, not merge
        # by substring or overwrite that native edit.
        blocked = False
        with shared_lock(path):
            fresh = path.read_bytes()
            assert fresh != reviewed_after_sync
            try:
                compare_apply(path, reviewed_after_sync, b"Synthetic later sync")
            except ConcurrentEdit:
                blocked = True
            assert path.read_bytes() == fresh
        assert blocked
        assert path.read_bytes() == expected
        # Actual native-held lock also rejects probe-side flock's nonblocking lock.
        with MemoryStore._file_lock(path):
            try:
                with shared_lock(path):
                    raise AssertionError("probe-side flock ignored actual native-held lock")
            except BusyError:
                pass
        result = {
            "probe": "installed-MemoryStore-lock-and-reread",
            "isolated": True,
            "boundary": "POSIX protocol harness, not full SafeProfile or host plugin",
            "native_lock_name": "memories/USER.md.lock",
            "native_blocked_while_sync_lock_held": True,
            "native_reloaded_saved_sync_result": True,
            "stale_review_rejected_after_native_write": blocked,
            "probe_lock_rejected_native_held_lock": True,
            "final_bytes": path.read_text(),
            "disk_mode": oct(path.stat().st_mode & 0o777),
            "runtime_source_sha256": hashlib.sha256(
                (args.runtime / "tools/memory_tool_store.py").read_bytes()
            ).hexdigest(),
            "native_writer_result": json.loads(out),
        }
        print(json.dumps(result, sort_keys=True))
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--ready")
    parser.add_argument("--entered")
    parser.add_argument("--content")
    args = parser.parse_args()
    if args.child:
        child(args)
    elif args.isolated:
        isolated(args)
    else:
        args.scratch = args.scratch.resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="memory-guard-probe-", dir=args.scratch) as root:
            home = Path(root) / "profile"
            home.mkdir(mode=0o700)
            env = {
                "PATH": "/usr/bin:/bin",
                "LANG": "C.UTF-8",
                "HOME": str(home),
                "HERMES_HOME": str(home),
                "TMPDIR": str(args.scratch),
                "HERMES_MANAGED_SYSTEM": "none",
            }
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    sys.argv[0],
                    "--runtime",
                    str(args.runtime),
                    "--scratch",
                    str(args.scratch),
                    "--isolated",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode:
                raise SystemExit(result.stdout + result.stderr)
            print(result.stdout.strip())


if __name__ == "__main__":
    main()
