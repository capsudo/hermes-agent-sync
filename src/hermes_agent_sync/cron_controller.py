"""Disabled scheduled controller: no native execution authority is available.

A verified occurrence or a callback is not a revocable execution capability.
A pathname-backed SQLite file cannot establish replay safety if its identity or
contents can be replaced. A ticket returned before an effect does not fence a
stop observed before that effect starts. Nor does a separately verified bytes
binding authorize an arbitrary callable. Until these boundaries are supplied by
and integrated with the host, neither run nor direct mutation can execute.

Do not register or wire this prototype. A future implementation requires a
host-issued, revocable execution/claim-owner capability, a trusted durable replay
ledger with protected identity and uncertainty handling, atomic start/stop
coordination for each effect, and exact typed operations enforced by the trusted
executor (including native policy and user consent). An already-started save or
push may finish after stop, but no later one may start once stop is observed.
"""

from dataclasses import dataclass
from pathlib import Path


class ControllerBlocked(ValueError):
    """The occurrence or its authority could not be verified."""


@dataclass(frozen=True)
class ApprovedScope:
    job_id: str
    profile_home: Path
    profile_fingerprint: tuple
    destination: tuple[str, str]
    exact_scope: bytes


class _Session:
    """Disabled even when constructed directly; callbacks confer no authority."""

    def __init__(self, controller, occurrence):
        pass

    def mutate(self, binding, operation):
        raise ControllerBlocked("Scheduled mutation blocked: host lifetime authority unavailable")

    def close(self):
        pass


class CronController:
    def __init__(self, ctx, scope, occurrence_db, *, verify_scope, verify_operation, admit):
        if (
            type(scope) is not ApprovedScope
            or type(scope.exact_scope) is not bytes
            or not scope.exact_scope
            or not callable(verify_scope)
            or not callable(verify_operation)
            or not callable(admit)
        ):
            raise ControllerBlocked("Missing trusted scheduled scope")
        self._ctx = ctx
        self._scope = scope
        self._db = Path(occurrence_db)
        self._verify_scope = verify_scope
        self._verify_operation = verify_operation
        self._admit = admit

    def _occurrence(self):
        from .cron_admission import verify_native_cron

        occ = verify_native_cron(self._ctx)
        if (
            occ.job_id != self._scope.job_id
            or occ.profile_home != self._scope.profile_home
            or occ.profile_fingerprint != self._scope.profile_fingerprint
            or occ.destination != self._scope.destination
            or self._verify_scope(self._scope.exact_scope) is not True
        ):
            raise ControllerBlocked("Scheduled scope changed")
        return occ

    def run(self, driver):
        """Deny without invoking callbacks, opening a ledger or running a driver."""
        raise ControllerBlocked("Scheduled execution blocked: host lifetime authority unavailable")
