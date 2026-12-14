"""One supervised no-agent script invocation; never spawn detached workers.

Operator-approved settings authorize only the frozen profile/destination/rules.
The durable generation is plugin authority, not a native cron occurrence ID or
proof of physical-human authorship. Native script cancellation kills the process
tree; host death alone has no guaranteed parent-death kill contract.
"""

import json
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from .integration import _digest
from .safe_io import JournalStore
from .scheduled_check import _scope, check, execute_ready, review


class WorkerBlocked(RuntimeError):
    """Scheduled authority is absent, revoked or uncertain."""


def _authority(service):
    return JournalStore(service.root / "scheduled-authority")


def _binding(service, resolve):
    scope = _scope(service, resolve)
    if service.context.get_config("scheduled-enabled", False) is not True:
        raise WorkerBlocked("Scheduled synchronization requires explicit opt-in")
    state = service._load()
    if state["approved_rules"] is None:
        raise WorkerBlocked("Complete manual first synchronization before scheduling")
    return {
        "scope": service.scope,
        "home": str(scope[0]),
        "url": scope[1],
        "branch": scope[2],
        "principal": scope[3],
        "memory_guard": scope[4],
        "rules": state["approved_rules"],
    }


def approve(service, *, resolve, expected_revision=None):
    """Freeze scope after an explicit native operator command; not a model tool.

    Caller owns original-input authorization. This function never enrolls a
    profile, approves scope expansion, installs a launcher or creates a job.
    """
    from .scheduled_policy import require_scheduled_plugin_enabled

    require_scheduled_plugin_enabled()
    with service.state.locked():
        if service._load()["pending"] is not None or service.journal.read() is not None:
            raise WorkerBlocked("Resolve pending work before enabling scheduled synchronization")
        binding = _binding(service, resolve)
        if service._store().baseline() is None:
            raise WorkerBlocked("Complete manual first synchronization before scheduling")
        store = _authority(service)
        with store.locked():
            old = store.read()
            if expected_revision is not None and expected_revision != _digest([binding, old]):
                raise WorkerBlocked("Scheduled enrollment revision changed")
            retired = [] if old is None else list(old.get("retired_claims", []))
            if old and old.get("claim") is not None:
                if (
                    expected_revision is None
                    or _owner_state(old["claim"].get("owner")) != "dead"
                    or len(retired) >= 256
                ):
                    raise WorkerBlocked("Inspect the previous worker before enabling")
                retired.append({"generation": old["generation"], "claim": old["claim"]})
            record = {
                "version": 1,
                "enabled": True,
                "generation": uuid.uuid4().hex,
                "binding": binding,
                "claim": None,
                "reports": [] if old is None else old.get("reports", []),
                "retired_claims": retired,
            }
            # Re-resolve after all lock waits; settings/input changes cannot
            # be approved using the earlier status display.
            if _digest(binding) != _digest(_binding(service, resolve)):
                raise WorkerBlocked("Scheduled enrollment scope changed while waiting")
            require_scheduled_plugin_enabled()
            store.write(record)
            return record["generation"]


def status(service, *, resolve):
    """Return separate exact enrollment/authority tokens; no review or writes."""
    with service.state.locked():
        store = _authority(service)
        with store.locked():
            record = store.read()
            try:
                proposed = _binding(service, resolve)
                blocked = ""
            except WorkerBlocked as error:
                proposed, blocked = None, str(error)
            except Exception:
                proposed, blocked = (
                    None,
                    "Scheduled enrollment scope is unavailable; inspect manual status",
                )
            return {
                "status": "scheduled-status",
                "enabled": bool(record and record.get("enabled") is True),
                "revision": _digest(record),
                "enrollment_revision": None if proposed is None else _digest([proposed, record]),
                "proposed_scope": proposed,
                "approved_scope": None if record is None else record.get("binding"),
                "generation": None if record is None else record.get("generation"),
                "worker": None if record is None else record.get("claim"),
                "reports": [] if record is None else record.get("reports", []),
                "blocked": blocked,
            }


def stop(service, *, expected_revision=None):
    """Revoke future admissions; an already admitted write/push may finish.

    Uses only the authority lock, never profile/state locks held by inference.
    BusyError means no stop was acknowledged: caller must retry, not claim stop.
    Keep all old worker/pending/journal evidence for explicit recovery.
    """
    store = _authority(service)
    with store.locked():
        old = store.read()
        if expected_revision is not None and expected_revision != _digest(old):
            raise WorkerBlocked("Scheduled authority revision changed")
        record = old or {"version": 1, "binding": None, "claim": None, "reports": []}
        record["enabled"] = False
        record["generation"] = uuid.uuid4().hex
        store.write(record)
        return record["generation"]


def _process_identity(pid):
    # Linux PID + boot + start ticks. Unknown process state is never permission
    # to steal ownership or repeat an uncertain operation.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        start = stat[stat.rfind(")") + 2 :].split()[19]
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return [pid, boot, start]
    except (OSError, IndexError, ValueError):
        return None


def _owner_state(owner):
    """Return dead only from boot/start mismatch or confirmed absent OS PID.

    Permission/read/format failures are unknown, never a takeover license.
    A surviving orphan with the same start identity remains live.
    """
    if (
        type(owner) is not list
        or len(owner) != 3
        or type(owner[0]) is not int
        or owner[0] <= 0
        or any(type(item) is not str for item in owner[1:])
    ):
        return "unknown"
    try:
        if (
            str(uuid.UUID(owner[1])) != owner[1]
            or not owner[2].isascii()
            or not owner[2].isdigit()
            or int(owner[2]) <= 0
        ):
            return "unknown"
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        if not boot or str(uuid.UUID(boot)) != boot:
            return "unknown"
        if boot != owner[1]:
            return "dead"
        try:
            stat = Path(f"/proc/{owner[0]}/stat").read_text()
        except FileNotFoundError:
            # Verify procfs is still readable, not an absent/unmounted /proc.
            Path("/proc/self/stat").read_text()
            return "dead"
        fields = stat[stat.rfind(")") + 2 :].split()
        if fields[19] != owner[2] or fields[0] == "Z":
            return "dead"
        return "live"
    except (OSError, IndexError, ValueError):
        return "unknown"


class Claim:
    """Per-launch UUID plus durable generation and exact OS process identity."""

    def __init__(self, service, resolve):
        self.service, self.resolve = service, resolve
        self.id = uuid.uuid4().hex
        self.owner = _process_identity(os.getpid())
        self.generation = None
        self.thread = threading.get_ident()
        self.denied = False
        self._admission_store = None
        self.effect_binding = None
        self.effects = {}
        self.consent = None
        self.pending_id = None
        self.used_effects = []

    def start(self):
        from .scheduled_policy import require_scheduled_plugin_enabled

        require_scheduled_plugin_enabled()
        if self.generation is not None or self.denied:
            raise WorkerBlocked("A launch claim is single-use")
        if self.owner is None:
            raise WorkerBlocked("Cannot establish worker process identity")
        store = _authority(self.service)
        with store.locked():
            record = store.read()
            if not record or record.get("enabled") is not True:
                raise WorkerBlocked("Scheduled synchronization is not approved")
            if _digest(record.get("binding")) != _digest(_binding(self.service, self.resolve)):
                raise WorkerBlocked("Approved scheduled scope changed")
            if record.get("claim") is not None:
                raise WorkerBlocked("Previous worker is live or uncertain; inspect saved state")
            reports = record.get("reports", [])
            if type(reports) is not list or len(reports) >= 256:
                raise WorkerBlocked("Inspect retained reports before continuing")
            generation = record.get("generation")
            if (
                type(record.get("version")) is not int
                or record["version"] != 1
                or type(generation) is not str
                or len(generation) != 32
                or any(char not in "0123456789abcdef" for char in generation)
            ):
                raise WorkerBlocked("Scheduled authority record is invalid")
            self.generation = generation
            record["claim"] = {
                "id": self.id,
                "owner": self.owner,
                "phase": "running",
                "effects": [],
            }
            store.write(record)

    def _validate(self, record):
        from .scheduled_policy import require_scheduled_plugin_enabled

        require_scheduled_plugin_enabled()
        if (
            self.denied
            or self.thread != threading.get_ident()
            or not record
            or record.get("enabled") is not True
            or record.get("generation") != self.generation
            or record.get("claim")
            != {
                "id": self.id,
                "owner": self.owner,
                "phase": "running",
                "effects": self.used_effects,
            }
            or _process_identity(os.getpid()) != self.owner
            or _digest(record.get("binding")) != _digest(_binding(self.service, self.resolve))
        ):
            raise WorkerBlocked("Scheduled worker authority changed")

    def validate(self):
        try:
            if self._admission_store is not None:
                self._validate(self._admission_store.read())
                return
            store = _authority(self.service)
            with store.locked():
                self._validate(store.read())
        except BaseException:
            self.denied = True
            raise

    @contextmanager
    def admit(self, kind=None, details=None):
        """Hold the same lock as stop through exactly one actual mutation."""
        store = _authority(self.service)
        try:
            with store.locked():
                record = store.read()
                self._validate(record)
                token = self._effect(kind, details)
                if token in self.used_effects:
                    raise WorkerBlocked("This exact mutation was already admitted")
                self.used_effects.append(token)
                record["claim"]["effects"] = list(self.used_effects)
                store.write(record)
                self._admission_store = store
                try:
                    yield
                finally:
                    self._admission_store = None
        except BaseException:
            self.denied = True
            raise

    def bind_effects(self, pending_id):
        """Bind typed effects to this launch's exact question-free review."""
        from .execution import execution_identity
        from .integration import _unprepared, _unreview

        self.validate()
        with self.service.state.locked():
            pending = self.service._pending(
                self.service._load(), self.service._identity(), pending_id
            )
            if (
                pending.get("scheduled_worker") != self.id
                or pending.get("status") != "ready"
                or pending.get("answers")
                or pending.get("deletions")
                or "scheduled_settings" not in pending
            ):
                raise WorkerBlocked("Only this launch's question-free result may auto-apply")
            prepared = _unprepared(pending["prepared"])
            reviewed = _unreview(pending["review"])
            if reviewed.status != "ready":
                raise WorkerBlocked("Reviewed changes still need manual input")
            self.effect_binding = self._candidate(pending)
            self.pending_id = pending_id
            self.consent = execution_identity(
                prepared,
                reviewed,
                self.service.home,
                self.service.repo_url,
                self.service.branch,
                pending["binding"],
            )
            originals = {item.path: item for item in prepared.local.files}
            self.effects = {
                outcome.path: (originals.get(outcome.path), outcome.result)
                for outcome in reviewed.outcomes
                if originals.get(outcome.path) != outcome.result
            }
            if any(before is not None and after is None for before, after in self.effects.values()):
                raise WorkerBlocked("Whole-file deletion requires manual confirmation")

    @staticmethod
    def _candidate(pending):
        return _digest(
            [
                pending.get(key)
                for key in (
                    "id",
                    "prepared",
                    "review",
                    "binding",
                    "answers",
                    "deletions",
                    "rules",
                    "scheduled_worker",
                )
            ]
        )

    def _effect(self, kind, details):
        if self.effect_binding is None or type(details) is not dict:
            raise WorkerBlocked("No exact reviewed effect is bound")
        pending = self.service._load()["pending"]
        if (
            not pending
            or pending.get("id") != self.pending_id
            or self._candidate(pending) != self.effect_binding
            or pending.get("execution_identity") != self.consent
        ):
            raise WorkerBlocked("Exact reviewed candidate changed")
        record = self.service.journal.read()
        if not record or record.get("identity") != self.consent:
            raise WorkerBlocked("Execution journal does not match the reviewed result")
        if kind == "file" and set(details) == {"path", "before", "after"}:
            pair = self.effects.get(details["path"])
            if pair is not None and pair == (details["before"], details["after"]):
                from .integration import _file

                return _digest([kind, details["path"], _file(pair[0]), _file(pair[1])])
        if kind == "push" and set(details) == {"commit", "expected_remote"}:
            if details["commit"] == record.get("result") and details[
                "expected_remote"
            ] == record.get("fetched"):
                return _digest([kind, details["commit"], details["expected_remote"]])
        raise WorkerBlocked("Mutation is not the exact typed reviewed effect")

    def finish(self):
        store = _authority(self.service)
        with store.locked():
            record = store.read()
            self._validate(record)
            record["claim"] = None
            store.write(record)


REPORT_PREFIX = "[PROFILE_SYNC_SCHEDULED_REPORT_V1]"


def _report(service, claim, payload):
    """Persist uncertainty before stdout can escape; never resend on a tick."""
    text = (
        REPORT_PREFIX
        + "\nScheduled report only; not approval or an original user answer.\n"
        + json.dumps(payload, ensure_ascii=True, sort_keys=True)
    )
    store = _authority(service)
    with store.locked():
        record = store.read()
        claim._validate(record)
        reports = record.setdefault("reports", [])
        if len(reports) >= 256:
            raise WorkerBlocked("Inspect retained reports before continuing")
        reports.append(
            {
                "id": uuid.uuid4().hex,
                "worker": claim.id,
                "payload_digest": _digest(text),
                "delivery": "uncertain",
            }
        )
        store.write(record)
    return text


def run(service, *, resolve):
    """Return stdout for native no_agent + deliver=bot-chat; silence unchanged.

    Only work newly prepared by this launch can auto-apply. Existing ready work
    (including answers to human questions) requires exact manual approval.
    An abandoned claim is never stolen/retried, even after its owner dies.
    """
    claim = Claim(service, resolve)
    claim.start()

    def current():
        claim.validate()
        return resolve()

    claim.validate()
    result = check(service, resolve=current, worker_id=claim.id)
    if result.get("wakeAgent") is True:
        pid = result["pending_id"]
        claim.validate()
        result = review(service, resolve=current, pending_id=pid)
        if result.get("status") == "ready" and not result.get("questions"):
            claim.validate()
            claim.bind_effects(pid)
            result = execute_ready(
                service, resolve=current, pending_id=pid, mutation_scope=claim.admit
            )
        report = _report(service, claim, result)
    elif result == {"wakeAgent": False, "completed": True}:
        report = _report(service, claim, {"status": "completed"})
    else:
        report = ""
    claim.finish()
    return report


def native_service():
    """Discover enabled/trusted native registration and use its saved context.

    No standalone PluginContext, cron AIAgent, subprocess, or provider client is
    constructed here. PluginContext.llm is resolved lazily by review only.
    """
    from hermes_cli.plugins import get_plugin_manager
    from hermes_constants import get_hermes_home

    from .integration import SyncService
    from .native_host import scheduled_bot_identity
    from .plugin import get_scheduled_context

    home = Path(get_hermes_home())
    manager = get_plugin_manager()
    manager.discover_and_load()
    context = get_scheduled_context(home)
    identity = scheduled_bot_identity()
    if identity.profile_home != home:
        raise WorkerBlocked("Scheduled Bot Chat belongs to another profile")
    url = context.get_config("data-repo-url", "")
    branch = context.get_config("data-repo-branch", "")
    if type(url) is not str or not url or type(branch) is not str or not branch:
        raise WorkerBlocked("Configure the scheduled destination explicitly")
    service = SyncService(context, home, url, branch, identity_provider=scheduled_bot_identity)

    def resolve():
        fresh = scheduled_bot_identity()
        # Validate the original native registration remains enabled/trusted.
        if get_scheduled_context(home) is not context:
            raise WorkerBlocked("Native plugin registration changed")
        return (
            fresh.profile_home,
            context.get_config("data-repo-url", ""),
            context.get_config("data-repo-branch", ""),
            fresh.principal,
            context.get_config("memory-guard-enabled", False),
        )

    return service, resolve


def main(argv=None):
    """Approved profile-local launcher for a native no_agent/bot-chat job."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print("Profile Sync scheduled check takes no arguments.", file=sys.stderr)
        return 2
    try:
        from .scheduled_policy import scheduled_opt_in_enabled

        if not scheduled_opt_in_enabled():
            return 0
        service, resolve = native_service()
        report = run(service, resolve=resolve)
        if report:
            print(report)
        return 0
    except WorkerBlocked:
        # Never turn every disabled/revoked/uncertain tick into another Bot Chat
        # turn. Operator-visible authority/pending/journal state is retained.
        return 0
    except Exception:
        print("Profile Sync scheduled check blocked; inspect profile sync status.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
