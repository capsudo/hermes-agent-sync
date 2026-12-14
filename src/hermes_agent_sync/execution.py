"""Explicitly consented, journaled execution. No inference, chat, or scheduling.

Results of review are proposals, not permission. Callers must bind consent to the
exact execution identity and pause editors/writers that ignore advisory locks.
"""

import base64
import hashlib
import json
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from .comparison import PreparedComparison, compare_snapshots
from .merging import MergeError, build_merge_plan, validate_resolution
from .review import ReviewResult, build_review_request
from .selection import InvalidRules, SelectionRules, should_skip
from .snapshot import FileSnapshot


class ExecutionError(RuntimeError):
    """Execution is blocked; original data and recovery state must be retained."""


class RecoveryRequired(ExecutionError):
    """An unfinished transaction needs reconciliation, not blind retry/rollback."""


def _profile(root: Path):
    from .safe_io import SafeProfile

    return SafeProfile(root)


@dataclass(frozen=True)
class ExecutionResult:
    transaction_id: str
    commit: str
    status: str


class SyncExecutor:
    """Serialize one profile's apply/publication/recovery; never run a model here."""

    # before_write(path, before, after) runs at each actual apply, including
    # recovery. Raise or return False to deny; None indicates success. The
    # caller supplies trusted checks: the callback is not native approval, and
    # its check cannot be atomic with the final filesystem mutation.
    def __init__(
        self,
        store,
        profile_home: Path,
        journal,
        *,
        binding: str,
        memory_guard=None,
        on_completed=None,
        before_apply=None,
        before_write=None,
        mutation_scope=None,
    ):
        self.store, self.journal, self.binding = store, journal, binding
        self.profile_home = Path(profile_home).absolute()
        self.memory_guard = memory_guard
        self.on_completed = on_completed
        self.before_apply = before_apply
        self.before_write = before_write
        if mutation_scope is not None and not callable(mutation_scope):
            raise ExecutionError("Mutation scope must be a trusted context manager factory")
        self.mutation_scope = mutation_scope
        cache, records = Path(store.path).absolute(), Path(journal.path).absolute()
        for storage in (cache, records):
            if storage.is_relative_to(self.profile_home) and storage != self.profile_home:
                relative = storage.relative_to(self.profile_home)
                if relative.parts[0] != "plugin-data":
                    raise ExecutionError("Private storage must stay outside selected content")
        if records == cache or records.is_relative_to(cache) or cache.is_relative_to(records):
            raise ExecutionError("Journal and Git cache must be separate")
        if cache == self.profile_home or self.profile_home.is_relative_to(cache):
            raise ExecutionError("Git cache cannot contain the profile")
        if records == self.profile_home or self.profile_home.is_relative_to(records):
            raise ExecutionError("Journal cannot contain the profile")

    def execute(
        self,
        prepared: PreparedComparison,
        reviewed: ReviewResult,
        *,
        approved_identity: str,
        approved_rules,
        writers_paused: bool = False,
        allow_uncooperative_writers: bool = False,
        confirmed_deletions: tuple[str, ...] = (),
        memory_approvals: dict | None = None,
    ):
        identity = execution_identity(
            prepared,
            reviewed,
            self.profile_home,
            self.store.repo_url,
            self.store.branch,
            self.binding,
            confirmed_deletions=confirmed_deletions,
        )
        if approved_identity != identity:
            raise ExecutionError("Exact execution consent is required")
        if writers_paused is not True and allow_uncooperative_writers is not True:
            raise ExecutionError("Pause writers that ignore advisory locks before execution")
        if prepared.local.rules != approved_rules or prepared.remote.rules != approved_rules:
            raise ExecutionError("Selection rules require local approval")
        with self.journal.locked():
            if self.journal.read() is not None:
                raise RecoveryRequired("Recover existing transaction before starting another")
            return self._execute(
                prepared, reviewed, identity, confirmed_deletions, memory_approvals or {}
            )

    def _execute(self, prepared, reviewed, identity, confirmed_deletions, memory_approvals):
        if self.store.fetch() != prepared.fetched_commit:
            raise ExecutionError("Fetched remote changed since review; recompute")
        previous = self.store.baseline()
        if (None if previous is None else previous.commit) != prepared.baseline_commit:
            raise ExecutionError("Previous synchronized baseline changed since review")
        targets = _targets(prepared, reviewed, self.binding, confirmed_deletions)
        paths = tuple(sorted(targets))
        original = {entry.path: entry for entry in prepared.local.files}
        remote = {entry.path: entry for entry in prepared.remote.files}
        profile = _profile(self.profile_home)
        # Recheck full selected context before preparing/pinning a result.
        from .snapshot import collect_snapshot

        if self.profile_home.exists():
            fresh = collect_snapshot(
                self.profile_home, prepared.local.rules, approved_rules=prepared.local.rules
            )
            if fresh != prepared.local:
                raise ExecutionError("Selected local inputs changed since review")
        transaction = uuid.uuid4().hex
        changes = {path: targets[path] for path in paths if original.get(path) != targets[path]}
        uploads = tuple(
            targets[path]
            for path in paths
            if targets[path] is not None and targets[path] != remote.get(path)
        )
        deletions = tuple(
            path for path in paths if targets[path] is None and remote.get(path) is not None
        )
        record = {
            "version": 1,
            "transaction_id": transaction,
            "identity": identity,
            "profile": str(self.profile_home),
            "cache": str(Path(self.store.path).absolute()),
            "destination": self.store.repo_url,
            "branch": self.store.branch,
            "binding": self.binding,
            "fetched": prepared.fetched_commit,
            "baseline": prepared.baseline_commit,
            "rules": asdict(prepared.local.rules),
            "observed": list(paths),
            "files": [
                {
                    "path": path,
                    "before": _encode(original.get(path)),
                    "after": _encode(targets[path]),
                }
                for path in paths
            ],
            "stage": "prepared",
            "applied_paths": [],
            "applying_path": None,
            "publish_started": False,
            "result": None,
        }
        # A failure before the durable journal may leave only harmless private pins.
        result = self.store.prepare_commit(
            prepared.fetched_commit, uploads, deletions, transaction_id=transaction
        )
        self.store.pin(
            transaction,
            tuple(
                dict.fromkeys(
                    commit
                    for commit in (prepared.baseline_commit, prepared.fetched_commit, result)
                    if commit
                )
            ),
        )
        record["result"] = result
        self._save(record)
        try:
            with profile.locked(paths) as locked:
                # Compare every reviewed file while holding compatible native locks.
                for path in paths:
                    if locked.read(path) != original.get(path):
                        raise ExecutionError("Reviewed local file changed before apply")
                if self.store.fetch() != prepared.fetched_commit:
                    raise ExecutionError("Reviewed remote changed before apply")
                if self.before_apply is not None:
                    self.before_apply()
                for path in changes:
                    self._memory(path, original.get(path), targets[path], memory_approvals)
                record["stage"] = "applying"
                self._save(record)
                for path in sorted(changes):
                    record["applying_path"] = path
                    self._save(record)
                    self._apply_file(
                        locked, record, path, original.get(path), targets[path], memory_approvals
                    )
                    record["applied_paths"].append(path)
                    record["applying_path"] = None
                    self._save(record)
                record["stage"] = "applied"
                self._save(record)
            return self._publish(record)
        except ExecutionError:
            raise
        except Exception:
            raise RecoveryRequired(
                "Sync interrupted; inspect saved transaction before retrying"
            ) from None

    def _mutation(self, kind, details):
        # This scope only coordinates the caller's stop/generation lock with
        # the exact typed effect. It never replaces consent or native policy.
        if self.mutation_scope is None:
            return nullcontext()
        return self.mutation_scope(kind, details)

    def _apply_file(self, locked, record, path, before, after, approvals):
        started = False
        try:
            with self._mutation("file", {"path": path, "before": before, "after": after}):
                # Acquiring admission may wait; policy must be fresh afterward.
                self._check_inflight_policy(record, path, before, after, approvals)
                started = True
                locked.apply(path, before, after)
        except Exception:
            if not started and record.get("applying_path") == path:
                record["applying_path"] = None
                self._save(record)
            raise

    def _check_inflight_policy(self, record, path, before, after, approvals):
        # A policy rejection happens before apply; durably clear that intent so
        # recovery does not mistake this known non-write for an ambiguous crash.
        try:
            self._before_write(path, before, after, approvals)
        except Exception:
            record["applying_path"] = None
            self._save(record)
            raise

    def _before_write(self, path, before, after, approvals):
        # Hooks revalidate current policy; neither one is native approval by itself.
        # Keep the all-file memory preflight and also revalidate immediately per write.
        if self.before_apply is not None:
            self.before_apply()
        self._memory(path, before, after, approvals)
        if self.before_write is not None:
            try:
                if self.before_write(path, before, after) is False:
                    raise ValueError
            except Exception:
                raise ExecutionError("Current write policy blocked this result") from None

    def _memory(self, path, before, after, approvals):
        if path in {"memories/USER.md", "memories/MEMORY.md"} and before != after:
            if self.memory_guard is None:
                raise ExecutionError("Memory write requires a verified host memory guard")
            try:
                self.memory_guard.validate(path, before, after, approval=approvals.get(path))
            except Exception:
                raise ExecutionError(
                    "Memory write policy or exact approval blocked this result"
                ) from None

    def _save(self, record):
        # Persist only JSON-native values (dataclass tuples become arrays).
        record.update(json.loads(json.dumps(record)))
        body = dict(record)
        body.pop("checksum", None)
        record["checksum"] = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        try:
            self.journal.write(record)
        except Exception:
            raise RecoveryRequired(
                "Could not persist transaction; retain originals and pins"
            ) from None

    def _publish(self, record):
        result, fetched = record["result"], record["fetched"]
        if result != fetched and record["stage"] not in {"published", "acknowledged"}:
            # Publication is a separate authority boundary from local writes.
            # This is a point-in-time check, not atomic host fencing.
            if self.before_apply is not None:
                self.before_apply()
            record["publish_started"] = True
            record["stage"] = "pushing"
            self._save(record)
            # The durable save can block while authority changes. Recheck before
            # invoking push; a known denial must not be recorded as a push.
            try:
                if self.before_apply is not None:
                    self.before_apply()
            except Exception:
                record["publish_started"] = False
                record["stage"] = "applied"
                self._save(record)
                raise
            push_started = False
            try:
                with self._mutation("push", {"commit": result, "expected_remote": fetched}):
                    if self.before_apply is not None:
                        self.before_apply()
                    options = (
                        {} if self.before_apply is None else {"before_push": self.before_apply}
                    )
                    push_started = True
                    self.store.publish(result, expected_remote=fetched, **options)
            except Exception as error:
                from .git_store import PublishDenied, PublishRejected

                if not push_started or isinstance(error, PublishDenied):
                    record["publish_started"] = False
                    record["stage"] = "applied"
                    self._save(record)
                    raise ExecutionError("Current policy blocked publication before push") from None
                if isinstance(error, PublishRejected):
                    # Verified preflight mismatch: no push was attempted.
                    record["publish_started"] = False
                    record["stage"] = "rejected"
                    self._save(record)
                    raise RecoveryRequired(
                        "Remote advanced before push; reviewed result needs recomparison"
                    ) from None
                # Lost responses remain uncertain unless current authority permits reconciliation.
                if self.before_apply is not None:
                    self.before_apply()
                try:
                    published = self.store.is_published(result)
                except Exception:
                    raise RecoveryRequired(
                        "Publication outcome unknown; destructive recovery blocked"
                    ) from None
                if not published:
                    raise RecoveryRequired(
                        "Publication rejected or unfinished; reconcile before retrying"
                    ) from None
        if self.before_apply is not None:
            self.before_apply()
        try:
            if not self.store.is_published(result):
                raise RecoveryRequired("Prepared result is not published")
        except RecoveryRequired:
            raise
        except Exception:
            raise RecoveryRequired(
                "Publication outcome unknown; retain originals and pins"
            ) from None
        if self.before_apply is not None:
            self.before_apply()
        record["stage"] = "published"
        self._save(record)
        current = self.store.baseline()
        commit = None if current is None else current.commit
        if self.before_apply is not None:
            self.before_apply()
        if commit == record["baseline"]:
            self.store.acknowledge(result, tuple(record["observed"]), expected_commit=commit)
        elif (
            current is None
            or current.commit != result
            or current.observed_paths != tuple(record["observed"])
        ):
            raise RecoveryRequired("Baseline changed outside this transaction")
        record["stage"] = "acknowledged"
        self._save(record)
        if self.before_apply is not None:
            self.before_apply()
        return self._complete(record, result, "completed")

    def _complete(self, record, commit, status):
        result = ExecutionResult(record["transaction_id"], commit, status)
        # The native workflow must durably acknowledge completion before evidence
        # is removed. A failed callback retains the exact recoverable journal.
        if self.on_completed is not None:
            self.on_completed(result)
        self.journal.clear()
        self.store.unpin(record["transaction_id"])
        return result

    def _load(self, approved_identity, approved_rules):
        record = self.journal.read()
        if record is None:
            raise RecoveryRequired("No unfinished transaction exists")
        try:
            body = dict(record)
            checksum = body.pop("checksum")
            actual = hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if checksum != actual or record["version"] != 1:
                raise ValueError
            if (
                record["identity"] != approved_identity
                or record["profile"] != str(self.profile_home)
                or record["cache"] != str(Path(self.store.path).absolute())
                or record["destination"] != self.store.repo_url
                or record["branch"] != self.store.branch
                or record["binding"] != self.binding
                or SelectionRules(**record["rules"]) != approved_rules
            ):
                raise ValueError
            if (
                len(record["transaction_id"]) != 32
                or any(c not in "0123456789abcdef" for c in record["transaction_id"])
                or record["stage"]
                not in {
                    "prepared",
                    "applying",
                    "applied",
                    "pushing",
                    "published",
                    "acknowledged",
                    "rejected",
                }
                or type(record["publish_started"]) is not bool
            ):
                raise ValueError
            seen = set()
            for item in record["files"]:
                path = item["path"]
                if (
                    should_skip(path)
                    or path == "sync.yaml"
                    or path in seen
                    or not approved_rules.matches(path)
                ):
                    raise ValueError
                seen.add(path)
                for state in ("before", "after"):
                    entry = _decode(item[state])
                    if entry is not None and entry.path != path:
                        raise ValueError
            if tuple(record["observed"]) != tuple(sorted(seen)):
                raise ValueError
            progress = record.get("applied_paths", [])
            inflight = record.get("applying_path")
            if (
                not isinstance(progress, list)
                or any(not isinstance(path, str) or path not in seen for path in progress)
                or len(progress) != len(set(progress))
                or (
                    inflight is not None
                    and (
                        not isinstance(inflight, str)
                        or inflight not in seen
                        or inflight in progress
                    )
                )
            ):
                raise ValueError
            return record
        except (KeyError, TypeError, ValueError, UnicodeError, InvalidRules):
            raise RecoveryRequired("Corrupt, stale, or mismatched recovery record") from None

    def recover(
        self,
        *,
        action: str,
        approved_identity: str,
        approved_rules,
        writers_paused: bool = False,
        allow_uncooperative_writers: bool = False,
        memory_approvals: dict | None = None,
    ) -> ExecutionResult:
        """Explicit continue/restore only; never overwrite post-interruption edits."""
        if action not in {"continue", "restore"} or (
            writers_paused is not True and allow_uncooperative_writers is not True
        ):
            raise ExecutionError("Choose continue/restore and pause uncooperative writers")
        with self.journal.locked():
            record = self._load(approved_identity, approved_rules)
            if self.before_apply is not None:
                self.before_apply()
            try:
                published = self.store.is_published(record["result"])
            except Exception:
                raise RecoveryRequired(
                    "Publication outcome unknown; destructive recovery blocked"
                ) from None
            if self.before_apply is not None:
                self.before_apply()
            if published and not (
                record["result"] == record["fetched"]
                and record["stage"] in {"prepared", "applying"}
                and not record["publish_started"]
            ):
                if action == "restore":
                    raise RecoveryRequired(
                        "Result already published; do not restore or reset shared history"
                    )
                if record["stage"] in {"prepared", "applying"}:
                    raise RecoveryRequired(
                        "Publication contradicts incomplete application; inspect transaction"
                    )
                # Exact ancestry confirms this result, not the current remote tip.
                # Persist confirmation before acknowledgement; never replay the push.
                record["stage"] = "published"
                try:
                    self._save(record)
                    # Applied completion preceded push. Later edits stay new work.
                    return self._publish(record)
                except ExecutionError:
                    raise
                except Exception:
                    raise RecoveryRequired(
                        "Could not finish confirmed publication; retain transaction"
                    ) from None
            if record["stage"] in {"published", "acknowledged"}:
                raise RecoveryRequired("Previously confirmed publication is no longer reachable")
            if record["publish_started"]:
                # A negative ancestry check after an uncertain push is not proof it
                # never reached a rewritten remote. Do not destructively roll back.
                raise RecoveryRequired("Uncertain or rejected publication needs reconciliation")
            if record["stage"] == "rejected":
                if action != "restore":
                    raise RecoveryRequired(
                        "Remote advanced; restore saved local changes then recompute"
                    )
            elif self.store.fetch() != record["fetched"]:
                raise RecoveryRequired("Remote changed since reviewed transaction; recompute")
            current = self.store.baseline()
            if (None if current is None else current.commit) != record["baseline"]:
                raise RecoveryRequired("Baseline changed since interrupted transaction")
            paths = tuple(item["path"] for item in record["files"])
            profile = _profile(self.profile_home)
            with profile.locked(paths) as locked:
                updates, completed = [], []
                for item in record["files"]:
                    path = item["path"]
                    before, after = _decode(item["before"]), _decode(item["after"])
                    present = locked.read(path)
                    if (present != before and present != after) or (
                        action == "continue"
                        and (
                            record["stage"] in {"applied", "rejected"}
                            or path in record.get("applied_paths", ())
                        )
                        and present != after
                    ):
                        raise RecoveryRequired(
                            "Local file changed after interruption; keep newer edit"
                        )
                    if (
                        action == "continue"
                        and record["stage"] == "applying"
                        and before != after
                        and present == before
                        and ("applying_path" not in record or record["applying_path"] == path)
                    ):
                        raise RecoveryRequired(
                            "File application outcome uncertain; inspect saved transaction"
                        )
                    if before != after and present == after:
                        completed.append(path)
                    desired = after if action == "continue" else before
                    if present != desired:
                        self._memory(path, present, desired, memory_approvals or {})
                        updates.append((path, present, desired))
                if action == "continue":
                    # An in-flight save observed at its exact result is now known
                    # complete. Persist that evidence before moving to another path.
                    progress = record.setdefault("applied_paths", [])
                    for path in completed:
                        if path not in progress:
                            progress.append(path)
                    record["applying_path"] = None
                    self._save(record)
                for path, present, desired in updates:
                    if action == "continue":
                        record["stage"] = "applying"
                        record["applying_path"] = path
                        self._save(record)
                    self._apply_file(locked, record, path, present, desired, memory_approvals or {})
                    if action == "continue":
                        progress = record.setdefault("applied_paths", [])
                        if path not in progress:
                            progress.append(path)
                        record["applying_path"] = None
                    self._save(record)
                if action == "continue":
                    record["stage"] = "applied"
                    self._save(record)
            try:
                if action == "restore":
                    return self._complete(record, record["fetched"], "restored")
                return self._publish(record)
            except ExecutionError:
                raise
            except Exception:
                raise RecoveryRequired(
                    "Could not finish recovered transaction; retain recovery state"
                ) from None


def _decode(value):
    if value is None:
        return None
    try:
        if not isinstance(value, dict) or set(value) != {"path", "mode", "data"}:
            raise ValueError
        if type(value["mode"]) is not int or value["mode"] not in (0o100644, 0o100755):
            raise ValueError
        data = base64.b64decode(value["data"], validate=True)
        if len(data) > 16 * 1024 * 1024 or should_skip(value["path"]):
            raise ValueError
        return FileSnapshot(value["path"], data, value["mode"])
    except (KeyError, TypeError, ValueError, UnicodeError):
        raise RecoveryRequired("Invalid saved file state") from None


def _encode(entry: FileSnapshot | None) -> dict | None:
    if entry is None:
        return None
    return {
        "path": entry.path,
        "mode": entry.mode,
        "data": base64.b64encode(entry.data).decode("ascii"),
    }


def _targets(
    prepared: PreparedComparison,
    reviewed: ReviewResult,
    binding: str,
    confirmed_deletions: tuple[str, ...],
) -> dict[str, FileSnapshot | None]:
    """Validate exact review coverage; confirmed deletion is a separate host decision."""
    if not isinstance(prepared, PreparedComparison) or not isinstance(reviewed, ReviewResult):
        raise ExecutionError("Invalid execution inputs")
    try:
        observed = tuple(
            change.path
            for change in prepared.comparison.changes
            if change.local_change not in {"present", "absent"}
        )
        rebuilt = compare_snapshots(
            prepared.baseline, prepared.local, prepared.remote, observed_paths=observed
        )
        if rebuilt != prepared.comparison:
            raise ExecutionError("Prepared snapshots disagree with reviewed comparison")
        plan = build_merge_plan(prepared.comparison)
        if type(confirmed_deletions) is not tuple or len(set(confirmed_deletions)) != len(
            confirmed_deletions
        ):
            raise ExecutionError("Invalid deletion confirmations")
        deletions = set(confirmed_deletions)
        expected_deletions = {
            item.change.path for item in plan.candidates if item.status == "deletion"
        }
        if not deletions <= expected_deletions:
            raise ExecutionError("Unexpected deletion confirmation")
        if not plan.candidates:
            if reviewed.status != "no-op" or reviewed.outcomes or reviewed.request_id is not None:
                raise ExecutionError("Invalid no-op review")
        elif reviewed.request_id != build_review_request(plan, binding=binding).request_id:
            raise ExecutionError("Stale or mismatched review identity")
        outcomes = {item.path: item for item in reviewed.outcomes}
        if len(outcomes) != len(reviewed.outcomes) or set(outcomes) != {
            item.change.path for item in plan.candidates
        }:
            raise ExecutionError("Incomplete review coverage")
        targets = {
            change.path: change.local
            for change in prepared.comparison.changes
            if change.local == change.remote
        }
        for candidate in plan.candidates:
            change = candidate.change
            outcome = outcomes[change.path]
            if candidate.status == "deletion" and change.path in deletions:
                if outcome.status != "pending" or outcome.result is not None:
                    raise ExecutionError("Invalid deletion review")
                targets[change.path] = None
                continue
            if (
                outcome.status != "ready"
                or outcome.question
                or outcome.result is None
                or candidate.status in {"deletion", "binary"}
            ):
                raise ExecutionError("Review has unresolved changes")
            if candidate.status == "ready" and outcome.result != candidate.result:
                raise ExecutionError("Review changed a determined candidate")
            validate_resolution(change, outcome.result)
            targets[change.path] = outcome.result
        if reviewed.status not in {"ready", "no-op", "pending"}:
            raise ExecutionError("Review has unresolved changes")
        if reviewed.status == "pending" and not deletions:
            raise ExecutionError("Review has unresolved changes")
        return targets
    except MergeError:
        raise ExecutionError("Unsafe or inconsistent reviewed result") from None


def execution_identity(
    prepared: PreparedComparison,
    reviewed: ReviewResult,
    profile_home: Path,
    repo_url: str,
    branch: str,
    binding: str,
    *,
    confirmed_deletions: tuple[str, ...] = (),
) -> str:
    """Exact consent digest; this function grants no approval on its own."""
    targets = _targets(prepared, reviewed, binding, confirmed_deletions)
    document = {
        "profile": str(Path(profile_home).absolute()),
        "destination": repo_url,
        "branch": branch,
        "binding": binding,
        "fetched": prepared.fetched_commit,
        "baseline": prepared.baseline_commit,
        "rules": asdict(prepared.local.rules),
        "review": reviewed.request_id,
        "deletions": sorted(confirmed_deletions),
        "changes": [
            {
                "path": change.path,
                "a": _encode(change.baseline),
                "b": _encode(change.local),
                "c": _encode(change.remote),
            }
            for change in prepared.comparison.changes
        ],
        "targets": [_encode(targets[path]) for path in sorted(targets)],
        "skipped": prepared.comparison.skipped_paths,
    }
    try:
        return hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    except (TypeError, ValueError, UnicodeError):
        raise ExecutionError("Invalid execution identity") from None
