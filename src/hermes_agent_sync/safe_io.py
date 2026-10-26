"""POSIX-only durable journals and short-lived, advisory compare-and-apply IO.

Advisory locks do not stop uncooperative writers. The caller must pause those
writers; no portable POSIX primitive atomically compares bytes and renames.
Errors intentionally omit paths, bytes and raw operating-system messages.
"""

import fcntl
import json
import math
import os
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path

from hermes_agent_sync.selection import InvalidRules, should_skip
from hermes_agent_sync.snapshot import FileSnapshot, SnapshotError, _read_file

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_JOURNAL_BYTES = 200 * 1024 * 1024


class IoError(RuntimeError):
    """Filesystem safety or durability could not be established."""


class BusyError(IoError):
    """An advisory lock is already held; retry without waiting."""


class ConcurrentEdit(IoError):
    """A reviewed file or pinned directory changed before application."""


def _identity(info):
    return info.st_dev, info.st_ino, info.st_mode


class _Tree:
    """Pin and repeatedly validate every directory binding, including ancestors."""

    def __init__(self, path, *, create=False):
        self.fds = []
        self.bindings = []
        try:
            if os.name != "posix" or not all(
                hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")
            ):
                raise IoError("Safe POSIX filesystem operations are unavailable")
            required = (os.open, os.stat, os.mkdir, os.unlink, os.rename)
            if not all(operation in os.supports_dir_fd for operation in required):
                raise IoError("Descriptor-relative filesystem operations are unavailable")
            if os.stat not in os.supports_follow_symlinks:
                raise IoError("No-follow metadata operations are unavailable")
            path = Path(path)
            if ".." in path.parts:
                raise IoError("Parent traversal is forbidden")
            absolute = path.absolute()
            fd = os.open(absolute.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            self.fds.append(fd)
            for name in absolute.parts[1:]:
                fd = self.child(fd, name, create=create)
            self.root = fd
            self.check()
        except BaseException:
            self.close()
            raise

    def child(self, parent, name, *, create=False):
        try:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        except FileNotFoundError:
            if not create:
                raise
            try:
                os.mkdir(name, 0o700, dir_fd=parent)
                os.fsync(parent)
            except FileExistsError:
                pass
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        self.fds.append(fd)
        self.bindings.append((parent, name, fd))
        self.check()
        return fd

    def check(self):
        for parent, name, child in self.bindings:
            if _identity(os.stat(name, dir_fd=parent, follow_symlinks=False)) != _identity(
                os.fstat(child)
            ):
                raise ConcurrentEdit("Directory binding changed")

    def close(self):
        for fd in reversed(self.fds):
            os.close(fd)
        self.fds.clear()


def _read(parent, name, limit):
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_mode & 0o444:
        raise IoError("A regular readable standalone file is required")
    try:
        return _read_file(parent, name, name, info, limit)
    except SnapshotError:
        raise IoError("Cannot safely read bounded file") from None


def _lock(parent, name):
    fd = None
    try:
        flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            fd = os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            os.fsync(fd)
            os.fsync(parent)
        except FileExistsError:
            fd = os.open(name, flags, dir_fd=parent)
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or not info.st_mode & 0o444
            or not info.st_mode & 0o222
            or info.st_nlink != 1
            or _identity(info) != _identity(os.stat(name, dir_fd=parent, follow_symlinks=False))
        ):
            raise IoError("Unsafe lock file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BusyError("Another writer holds the lock") from None
        return fd
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise


def _fingerprint(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_gid,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _unlink_owned(parent, name, fd, owned, data):
    """Remove only our still-bound temporary with its exact verified bytes.

    As with replacement, the check/unlink pair requires paused uncooperative
    writers: portable POSIX has no inode-conditional unlink primitive.
    Metadata alone is insufficient on filesystems with coarse timestamps.
    """
    if owned is None:
        return
    try:
        current = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if _fingerprint(current) != owned or _fingerprint(os.fstat(fd)) != owned:
            return
        offset = 0
        while offset < len(data):
            chunk = os.pread(fd, min(65536, len(data) - offset), offset)
            if not chunk or chunk != data[offset : offset + len(chunk)]:
                return
            offset += len(chunk)
        if os.pread(fd, 1, offset):
            return
        # Check bindings/metadata again after reading without reopening a path.
        if (
            _fingerprint(os.stat(name, dir_fd=parent, follow_symlinks=False)) == owned
            and _fingerprint(os.fstat(fd)) == owned
        ):
            os.unlink(name, dir_fd=parent)
    except FileNotFoundError:
        pass


def _replace(tree, parent, name, data, mode, validate, *, exclusive=False):
    temporary = ".sync-" + uuid.uuid4().hex
    fd = owned = None
    try:
        fd = os.open(
            temporary,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
        created = _fingerprint(os.fstat(fd))
        os.fchmod(fd, mode)
        view = memoryview(data)
        while view:
            count = os.write(fd, view)
            if count <= 0:
                raise IoError("Cannot complete atomic write")
            view = view[count:]
        written = _fingerprint(os.fstat(fd))
        # Establish ownership only after our writes/mode change are verified.
        # An early failure leaves an uncertain temporary for manual inspection.
        checked = _read(parent, temporary, len(data))
        if (
            checked is None
            or checked.data != data
            or written != _fingerprint(os.fstat(fd))
            or written[:5] != created[:2] + (stat.S_IFREG | mode,) + created[3:5]
            or written[5] != 1
            or written[6] != len(data)
        ):
            raise ConcurrentEdit("Atomic write temporary changed")
        owned = written
        os.fsync(fd)
        tree.check()
        validate()
        tree.check()
        current = os.stat(temporary, dir_fd=parent, follow_symlinks=False)
        if _fingerprint(current) != written or _fingerprint(os.fstat(fd)) != written:
            raise ConcurrentEdit("Atomic write temporary changed")
        checked = _read(parent, temporary, len(data))
        if checked is None or checked.data != data:
            raise ConcurrentEdit("Atomic write temporary bytes changed")
        tree.check()
        if exclusive:
            # Publish complete recovery bytes only if the journal is still absent.
            os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            linked = os.fstat(fd)
            # link changes only nlink/ctime. Never refresh the other evidence.
            expected = owned[:5] + (2,) + owned[6:8] + (linked.st_ctime_ns,)
            if _fingerprint(linked) != expected:
                raise ConcurrentEdit("Atomic write temporary changed during publication")
            owned = expected
            _unlink_owned(parent, temporary, fd, owned, data)
        else:
            os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
        tree.check()
    finally:
        if fd is not None:
            try:
                _unlink_owned(parent, temporary, fd, owned, data)
            finally:
                os.close(fd)


def _strict_json(value, depth=0):
    if depth > 128:
        raise IoError("Journal nesting limit exceeded")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _strict_json(item, depth + 1)
        return
    if type(value) is list:
        for item in value:
            _strict_json(item, depth + 1)
        return
    raise IoError("Journal requires strict JSON values")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise IoError("Duplicate journal key")
        result[key] = value
    return result


def _constant(value):
    raise IoError("Invalid journal number")


class JournalStore:
    """A private directory containing journal.json and a persistent journal.lock.

    The caller must locate this directory outside the selected profile. Mutations
    require this instance's lock; read is also available for restart inspection.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._tree = None
        self._lock_fd = None

    @contextmanager
    def locked(self):
        if self._tree is not None:
            raise BusyError("Journal lock is already held by this instance")
        tree = None
        fd = None
        try:
            tree = _Tree(self.path, create=True)
            os.fchmod(tree.root, 0o700)
            os.fsync(tree.root)
            fd = _lock(tree.root, "journal.lock")
            tree.check()
            self._tree, self._lock_fd = tree, fd
            yield self
            self._require_lock()
        except OSError:
            raise IoError("Cannot safely access durable journal") from None
        finally:
            self._tree = self._lock_fd = None
            if fd is not None:
                os.close(fd)
            if tree is not None:
                tree.close()

    @contextmanager
    def _access(self):
        if self._tree is not None:
            self._require_lock()
            yield self._tree
            self._require_lock()
            return
        tree = None
        try:
            try:
                tree = _Tree(self.path)
            except FileNotFoundError:
                yield None
                return
            yield tree
            tree.check()
        finally:
            if tree is not None:
                tree.close()

    def read(self) -> dict | None:
        try:
            with self._access() as tree:
                if tree is None:
                    return None
                item = _read(tree.root, "journal.json", MAX_JOURNAL_BYTES)
                if item is None:
                    return None
                record = json.loads(
                    item.data.decode("utf-8", errors="strict"),
                    object_pairs_hook=_object,
                    parse_constant=_constant,
                )
                _strict_json(record)
                if not isinstance(record, dict):
                    raise IoError("Invalid durable journal")
                return record
        except (OSError, ValueError, UnicodeError, RecursionError):
            raise IoError("Cannot read durable journal") from None

    def _require_lock(self):
        if self._tree is None:
            raise IoError("Journal mutation requires its lock")
        try:
            self._tree.check()
            current = os.stat("journal.lock", dir_fd=self._tree.root, follow_symlinks=False)
            if current.st_nlink != 1 or _identity(current) != _identity(os.fstat(self._lock_fd)):
                raise ConcurrentEdit("Journal lock binding changed")
            return self._tree
        except OSError:
            raise IoError("Cannot verify durable journal lock") from None

    def write(self, record: dict) -> None:
        tree = self._require_lock()
        try:
            if not isinstance(record, dict):
                raise IoError("Journal record must be an object")
            _strict_json(record)
            chunks = []
            size = 0
            encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
            for chunk in encoder.iterencode(record):
                encoded = chunk.encode("utf-8")
                size += len(encoded)
                if size > MAX_JOURNAL_BYTES:
                    raise IoError("Journal size limit exceeded")
                chunks.append(encoded)
            data = b"".join(chunks)
            before = self.read()

            def compare():
                self._require_lock()
                if self.read() != before:
                    raise ConcurrentEdit("Durable journal changed")

            _replace(tree, tree.root, "journal.json", data, 0o600, compare)
            if self.read() != record:
                raise IoError("Journal verification failed")
        except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
            raise IoError("Cannot persist durable journal") from None

    def clear(self) -> None:
        """Remove the journal; on failure restore complete bytes without clobbering.

        A failed directory fsync cannot establish power-loss durability. Recovery
        is best effort and runs before reporting failure; callers must retain
        their recovery pins and must not treat an exception as completion.
        """
        tree = self._require_lock()
        previous = None
        removed = False
        try:
            current = self.read()
            previous = _read(tree.root, "journal.json", MAX_JOURNAL_BYTES)
            self._require_lock()
            if current is not None:
                os.unlink("journal.json", dir_fd=tree.root)
                removed = True
            os.fsync(tree.root)
            self._require_lock()
            if self.read() is not None:
                raise IoError("Journal clear verification failed")
        except (OSError, IoError):
            if removed and previous is not None:
                try:
                    _replace(
                        tree,
                        tree.root,
                        "journal.json",
                        previous.data,
                        0o600,
                        self._require_lock,
                        exclusive=True,
                    )
                except (OSError, IoError):
                    # An existing journal wins. If fsync fails again after
                    # publication the complete recovery bytes remain visible.
                    pass
            raise IoError("Cannot clear durable journal") from None


def _safe_path(path):
    try:
        blocked = should_skip(path)
    except (InvalidRules, TypeError):
        raise IoError("Noncanonical profile path") from None
    if blocked or any(part.casefold() == "sync.yaml" for part in path.split("/")):
        raise IoError("Profile control or safety path is forbidden")
    if len(path.encode("utf-8")) > 4096 or len(path.split("/")) > 64:
        raise IoError("Profile path limit exceeded")
    return path


def _memory(path):
    return path in {"memories/USER.md", "memories/MEMORY.md"}


class SafeProfile:
    """An existing profile root. Hold locks only for recovery checks and apply.

    Never hold this context across inference or approval. All cooperating native
    writers must use the exact name + '.lock' convention; others must be paused.
    """

    def __init__(self, root: Path):
        self.root = Path(root)

    @contextmanager
    def locked(self, paths: tuple[str, ...]):
        if not isinstance(paths, tuple):
            raise IoError("Locked paths must be an explicit tuple")
        validated = tuple(sorted(_safe_path(path) for path in paths))
        if len(set(validated)) != len(validated) or any(
            second.startswith(first + "/")
            for index, first in enumerate(validated)
            for second in validated[index + 1 :]
        ):
            raise IoError("Duplicate or overlapping profile paths")
        tree = None
        handles = []
        locked = None
        try:
            tree = _Tree(self.root)
            parents = {}
            for path in validated:
                parent = tree.root
                for name in path.split("/")[:-1]:
                    parent = tree.child(parent, name, create=True)
                name = path.split("/")[-1]
                # Reject file/directory collisions before creating a support lock.
                _read(parent, name, MAX_FILE_BYTES)
                handle = _lock(parent, name + ".lock")
                handles.append((parent, name + ".lock", handle))
                parents[path] = parent
            locked = LockedProfile(tree, parents, handles)
            locked._check()
            yield locked
            locked._check()
        except OSError:
            raise IoError("Cannot safely lock profile files") from None
        finally:
            if locked is not None:
                locked._active = False
            for _, _, fd in reversed(handles):
                os.close(fd)
            if tree is not None:
                tree.close()


class LockedProfile:
    """Descriptor-pinned byte operations, valid only during SafeProfile.locked."""

    def __init__(self, tree, parents, handles):
        self._tree = tree
        self._parents = parents
        self._handles = handles
        self._active = True

    def _check(self):
        if not self._active:
            raise IoError("Profile locks are no longer held")
        self._tree.check()
        for parent, name, fd in self._handles:
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            pinned = os.fstat(fd)
            if current.st_nlink != 1 or _identity(current) != _identity(pinned):
                raise ConcurrentEdit("Advisory lock binding changed")

    def _parent(self, path):
        self._check()
        if path not in self._parents:
            raise IoError("Path is not locked")
        return self._parents[path]

    def read(self, path: str) -> FileSnapshot | None:
        try:
            parent = self._parent(path)
            item = _read(parent, path.split("/")[-1], MAX_FILE_BYTES)
            self._check()
            if item is None:
                return None
            if _memory(path) and item.mode != 0o100644:
                raise IoError("Memory executable mode is forbidden")
            return FileSnapshot(path, item.data, item.mode)
        except OSError:
            raise IoError("Cannot safely read locked profile file") from None

    def apply(self, path: str, expected: FileSnapshot | None, desired: FileSnapshot | None) -> None:
        try:
            parent = self._parent(path)
            for item in (expected, desired):
                if item is not None and (
                    not isinstance(item, FileSnapshot)
                    or item.path != path
                    or type(item.data) is not bytes
                    or item.mode not in (0o100644, 0o100755)
                    or len(item.data) > MAX_FILE_BYTES
                    or (_memory(path) and item.mode != 0o100644)
                ):
                    raise IoError("Invalid bounded file snapshot")

            def compare():
                if self.read(path) != expected:
                    raise ConcurrentEdit("Reviewed profile file changed")

            compare()
            name = path.split("/")[-1]
            if desired is None:
                self._check()
                if expected is not None:
                    os.unlink(name, dir_fd=parent)
                os.fsync(parent)
            else:
                mode = 0o600 if _memory(path) else (0o755 if desired.mode == 0o100755 else 0o644)
                _replace(self._tree, parent, name, desired.data, mode, compare)
            self._check()
            if self.read(path) != desired:
                raise ConcurrentEdit("Applied file verification failed")
        except OSError:
            raise IoError("Cannot durably apply profile file") from None
