"""Read-only verification of a native cron occurrence, not write authority.

The pre-run script is a subprocess and cannot read ctx.current_cron_execution().
Its identifier-only stdout is model-visible and is not a trusted association
between that occurrence and pending work. Do not use this check alone to run or
apply a pending review.

Integration requirements (not implemented in this isolated module):
* Add and explicitly configure ``scheduled-cron-job-id`` in the profile plugin
  manifest/settings only after the user approves a specific job and destination.
* Adapt the agent-backed pre-run script/gate without creating live schedules.
  No-change must return success with last stdout line ``{"wakeAgent": false}``.
  Retain normal Bot Chat reporting, not a different conversation workflow.
* At a verified in-process scheduler boundary, the host must issue a revocable
  capability for its exact execution, profile, fire-claim owner and cancellation
  state. Timeout, cancellation, ownership loss and finalization must revoke the
  same shared capability before abandoned workers can proceed. Copied ContextVars
  and the job store's currently visible owner do not prove ownership.
* The trusted adapter must create fresh pending work under that capability,
  durably bind it to that exact occurrence and reject pre-existing work, replay,
  duplicates and uncertain claims. The subprocess precheck only says wake or
  do not wake; pending IDs from prompts, output, environment and delivery text
  are not authority. Reconcile interrupted work without repeating uncertain
  review, application, publication or delivery.
* Host fencing must cover final side effects, not just sample status before them.
  Do not hold profile or scheduler locks over inference; revalidate shared
  revocation and exact occurrence after inference. The current host does not
  expose this lifetime/ownership capability to plugins.
* In the trusted adapter, recheck this occurrence, exact profile fingerprint,
  destination, selection approval and native policy before and after every model
  call and immediately before applying. Reject any mismatch, stale inputs,
  unknown ledger state, required native approval or absent capability. Coordinate
  with scheduled_check.review/execute_ready and the actual executor's lock-time
  rechecks; do not hold profile locks through inference. Reconcile crash and
  delivery outcomes durably, without automatically replaying uncertain work.
* Report/log to normal Bot Chat, with authenticated delivery receipts and
  durable uncertainty handling. Human-required decisions can be answered in
  a normal chat of the profile; human-origin proof is not yet established.
  Never treat Bot Chat, model arguments or a scheduler report as human consent;
  preserve explicit deletion confirmations and defer until verified.

This requires changes outside the permitted files and host integration research;
it is intentionally not registered as an execution or consent path.
"""

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class NativeCronOccurrence:
    job_id: str
    execution_id: str
    profile: str
    profile_home: Path
    profile_fingerprint: tuple
    destination: tuple[str, str]
    memory_guard_enabled: bool
    scheduled_instant: str
    started_at: str


def _text(value):
    return (
        type(value) is str
        and 0 < len(value) <= 512
        and value == value.strip()
        and not any(ord(char) < 32 or ord(char) == 127 for char in value)
    )


def _instant(value):
    if not _text(value):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.tzinfo is not None and parsed.utcoffset() is not None
    except (ValueError, OverflowError):
        return False


def verify_native_cron(ctx):
    """Verify the configured job and running native ledger row in this profile.

    Caller-supplied names, pending IDs, environment labels and cron-looking
    messages never enter this check. A successful return is routing evidence,
    not a pending-work capability, user consent, or authorization to write.
    Reinvoke and compare the returned frozen value before using the evidence;
    even that comparison cannot make separate configuration changes atomic.
    """
    try:
        from cron.execution_identity import CronExecution
        from cron.executions import get_execution
        from cron.jobs import get_job
        from hermes_cli.plugins import PluginContext
        from hermes_cli.profiles import current_profile_name

        from .native_host import _profile
        from .scheduled_policy import require_scheduled_plugin_enabled

        if type(ctx) is not PluginContext:
            raise ValueError
        require_scheduled_plugin_enabled()
        home, fingerprint = _profile()
        current = ctx.current_cron_execution()
        if type(current) is not CronExecution:
            raise ValueError
        expected_job = ctx.get_config("scheduled-cron-job-id", "")
        url = ctx.get_config("data-repo-url", "")
        branch = ctx.get_config("data-repo-branch", "")
        guard = ctx.get_config("memory-guard-enabled", False)
        if (
            not all(
                _text(value)
                for value in (
                    expected_job,
                    url,
                    branch,
                    current.job_id,
                    current.execution_id,
                    current.profile,
                )
            )
            or current.job_id != expected_job
            or current.source != "builtin"
            or not _instant(current.scheduled_instant)
            or not _instant(current.started_at)
            or current.profile != current_profile_name("default")
            or type(guard) is not bool
        ):
            raise ValueError
        instant = datetime.fromisoformat(current.scheduled_instant.replace("Z", "+00:00"))
        started = datetime.fromisoformat(current.started_at.replace("Z", "+00:00"))
        now = datetime.now(UTC)
        # Avoid reviving an old ledger occurrence, even if its row still says
        # running. A delayed/long-running occurrence fails closed.
        if not (-60 <= (started - instant).total_seconds() <= 3600):
            raise ValueError
        if not (-60 <= (now - started).total_seconds() <= 3600):
            raise ValueError
        row = get_execution(current.execution_id)
        job = get_job(expected_job)
        if (
            type(row) is not dict
            or type(row.get("pid")) is not int
            or row["pid"] != os.getpid()
            or any(
                row.get(field) != expected
                for field, expected in (
                    ("id", current.execution_id),
                    ("job_id", current.job_id),
                    ("status", "running"),
                    ("source", current.source),
                    ("scheduled_instant", current.scheduled_instant),
                    ("started_at", current.started_at),
                )
            )
            or type(job) is not dict
            or job.get("id") != expected_job
            or job.get("enabled") is not True
            or job.get("no_agent") is not False
            or job.get("script") != "profile-sync-cron.py"
            or job.get("deliver") != "bot-chat"
        ):
            raise ValueError
        if (
            _profile() != (home, fingerprint)
            or ctx.current_cron_execution() != current
            or current_profile_name("default") != current.profile
            or ctx.get_config("scheduled-cron-job-id", "") != expected_job
            or ctx.get_config("data-repo-url", "") != url
            or ctx.get_config("data-repo-branch", "") != branch
            or ctx.get_config("memory-guard-enabled", False) is not guard
        ):
            raise ValueError
        require_scheduled_plugin_enabled()
        # This is still only a point-in-time audit check, not a lifetime lease.
        # Do not return an already-terminal/re-owned ledger snapshot if it
        # changed while resolving the job or policy.
        latest = get_execution(current.execution_id)
        if type(latest) is not dict or any(
            latest.get(field) != row.get(field)
            for field in (
                "id",
                "job_id",
                "status",
                "source",
                "scheduled_instant",
                "started_at",
                "pid",
            )
        ):
            raise ValueError
        latest_job = get_job(expected_job)
        if (
            type(latest_job) is not dict
            or any(
                latest_job.get(field) != expected
                for field, expected in (
                    ("id", expected_job),
                    ("enabled", True),
                    ("no_agent", False),
                    ("script", "profile-sync-cron.py"),
                    ("deliver", "bot-chat"),
                )
            )
            or latest_job.get("enabled") is not True
            or latest_job.get("no_agent") is not False
        ):
            raise ValueError
        return NativeCronOccurrence(
            expected_job,
            current.execution_id,
            current.profile,
            home,
            fingerprint,
            (url, branch),
            guard,
            current.scheduled_instant,
            current.started_at,
        )
    except Exception:
        raise ValueError("Cannot verify scheduled profile-sync occurrence") from None


def precheck(service, *, resolve):
    """Check approved work and acknowledge an unchanged advanced baseline.

    This subprocess-safe gate creates no pending work or authority to apply
    changes: a native fire must independently take a fresh trusted snapshot.
    """
    from .comparison import prepare_comparison
    from .integration import _digest, _rules
    from .scheduled_check import _require_pins, _scope
    from .scheduled_policy import require_scheduled_plugin_enabled

    try:
        require_scheduled_plugin_enabled()
        scope = _scope(service, resolve)
        with service.state.locked():
            _scope(service, resolve, expected=scope)
            state = service._load()
            if service.journal.read() is not None:
                raise ValueError
            if state["pending"] is not None:
                pending = state["pending"]
                if type(pending) is not dict or not _text(pending.get("principal")):
                    raise ValueError
                if pending.get("principal") == scope[3] and pending.get("status") == "completed":
                    # A crash after the completion marker still needs journal/
                    # outcome reconciliation; never suppress it as unanswered.
                    raise ValueError
                if pending.get("principal") == scope[3] and "scheduled_settings" in pending:
                    service._pending(state, service._identity(), pending["id"])
                    if pending.get("inputs") != _digest(pending["prepared"]):
                        raise ValueError
                    _require_pins(service, pending)
                    if pending.get("status") not in {"pending", "deferred"} or not pending.get(
                        "review"
                    ):
                        # Only an actual unresolved review can be quietly
                        # deduplicated. An interrupted or unstarted review
                        # requires inspection rather than a silent deadlock.
                        raise ValueError
                    # Decode and validate the retained question before suppressing
                    # it; malformed durable review must remain visible.
                    rendered = service._output(pending)
                    if rendered.get("status") not in {"pending", "deferred"}:
                        raise ValueError
                    events = state.get("scheduled_outcomes", [])
                    if type(events) is not list:
                        raise ValueError
                    for event in events:
                        if type(event) is not dict:
                            raise ValueError
                        if (
                            event.get("principal") == scope[3]
                            and event.get("pending_id") == pending["id"]
                            and event.get("kind") == "question"
                            and event.get("review_binding")
                            == _digest([pending["review"], pending["answers"]])
                            and event.get("delivery") == "failed"
                        ):
                            # A definite failure is not an answered or delivered
                            # question; surface it without resending blindly.
                            raise ValueError
                    _, same = service._fresh(service._store(), pending)
                    if not same:
                        # Never silently hide a question for inputs that no
                        # longer match the stored review.
                        raise ValueError
                _scope(service, resolve, expected=scope)
                require_scheduled_plugin_enabled()
                return {"wakeAgent": False}
            if state["approved_rules"] is None:
                raise ValueError
            rules = _rules(state["approved_rules"])
            store = service._store()
            if store.baseline() is None:
                raise ValueError
            prepared = prepare_comparison(store, service.home, approved_rules=rules)
            _scope(service, resolve, expected=scope)
            require_scheduled_plugin_enabled()
            if not prepared.comparison.has_differences:
                previous = store.baseline()
                if previous is None or previous.commit != prepared.baseline_commit:
                    raise ValueError
                if previous.commit != prepared.fetched_commit:
                    from .safe_io import SafeProfile
                    from .snapshot import collect_snapshot

                    paths = tuple(change.path for change in prepared.comparison.changes)
                    expected = {entry.path: entry for entry in prepared.local.files}
                    with SafeProfile(service.home).locked(paths) as locked:
                        for path in paths:
                            if locked.read(path) != expected.get(path):
                                raise ValueError
                        if (
                            collect_snapshot(service.home, rules, approved_rules=rules)
                            != prepared.local
                            or store.fetch() != prepared.fetched_commit
                        ):
                            raise ValueError
                        _scope(service, resolve, expected=scope)
                        require_scheduled_plugin_enabled()
                        store.acknowledge(
                            prepared.fetched_commit, paths, expected_commit=previous.commit
                        )
                return {"wakeAgent": False}
            return {"wakeAgent": True}
    except Exception:
        raise ValueError("Scheduled precheck blocked; inspect profile sync status") from None


def run_scheduled_occurrence(ctx, service, *, resolve):
    """Block scheduled review/application until host lifetime fencing exists.

    No callback, model input, pending ID, ledger snapshot or copied ContextVar
    can substitute for a host-issued revocable occurrence capability. This
    intentionally calls none of the supplied objects and performs no work.
    """
    raise ValueError("Scheduled execution blocked: host lifetime authority unavailable")
