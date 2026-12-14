"""Inspect native cron Bot Chat outcomes; never send or authorize synchronization.

The caller must arrange normal native cron delivery for its own profile and
persist the exact job/execution identity and actual delivered payload itself.
This observer does not enqueue, retry, grant authority, or verify a summary.
Bot Chat receives a tool-capable agent turn with host instructions to act, so
shipping the reporting workflow requires independently enforced execution and
consent denial for that turn. A prompt requesting reporting only is not a gate.
Unknown outcomes must not be retried blindly.
"""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class NativeReportState:
    execution: str
    delivery: str
    delivery_id: str | None = None
    summary_verified: bool = False


def observe_native_report(home, job, content, *, for_failure=False):
    """Observe the owning profile's exact execution and its native Bot Chat ticket.

    ``job`` and ``content`` must come from trusted orchestration, not model input;
    ``content`` is the actual post-composition native-delivery payload, not
    necessarily the cron agent's original response. ``turn_completed`` means
    only that the bound native live-owner turn settled. Native execution status,
    queue admission, the visible answer, and its accuracy are separate facts.
    The caller must not resend simply because observation is uncertain.
    """
    try:
        from cron import executions
        from cron.bot_chat_delivery import read_pending
        from cron.scheduler_delivery import _redact_cron_payload
        from hermes_constants import get_hermes_home
        from tools.bot_live_delivery import read_delivery_result

        home = Path(home).resolve()
        if home != get_hermes_home().resolve():
            return NativeReportState("unknown", "unknown")
        job_id, run_id = job.get("id"), job.get("execution_id")
        if (
            not isinstance(job_id, str)
            or not job_id
            or not isinstance(run_id, str)
            or not run_id
            or not isinstance(content, str)
            or not content
            or type(for_failure) is not bool
        ):
            return NativeReportState("unknown", "unknown")
    except Exception:
        return NativeReportState("unknown", "unknown")
    execution = "unknown"
    key = None
    try:
        run = executions.get_execution(run_id)
        if not run or run.get("job_id") != job_id or run.get("id") != run_id:
            return NativeReportState("unknown", "unknown")
        execution = (
            run.get("status")
            if run.get("status") in {"claimed", "running", "completed", "failed", "unknown"}
            else "unknown"
        )
        key = sha256(
            json.dumps(
                [str(home), job_id, run_id, str(home)], ensure_ascii=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        redacted = _redact_cron_payload(content, "bot-chat payload")
        name = _redact_cron_payload(job.get("name", job_id), "job name")
        # The host's fail-closed redactor replaces the entire input on error;
        # such a placeholder cannot prove the intended report reached the turn.
        if redacted == "[REDACTED - redaction failed]" or name == "[REDACTED - redaction failed]":
            return NativeReportState(execution, "unknown", key)
        receipt = read_delivery_result(home, key)
        if receipt is None:
            pending = read_pending(key)
            if pending is None:
                return NativeReportState(execution, "unknown", key)
            if (
                pending.get("id") != key
                or pending.get("home") != str(home)
                or pending.get("profile") != ""
                or pending.get("for_failure", False) is not for_failure
                or pending.get("content") != redacted
                or pending.get("job", {}).get("id") != job_id
                or pending.get("job", {}).get("execution_id") != run_id
            ):
                return NativeReportState(execution, "unknown", key)
            status = pending.get("status")
            # Deferred ``settled`` may be the CLI fallback, which has no
            # payload-bound terminal receipt. Do not infer chat completion.
            delivery = {"queued": "queued", "claimed": "claimed", "suppressed": "suppressed"}.get(
                status, "unknown"
            )
            return NativeReportState(execution, delivery, key)
        expected = (
            f'[Cronjob "{name}" output — scheduled job, not the user. '
            f"Review it, act on anything that needs action, and summarize for the chat.]\n\n"
            f"{redacted}"
        )
        if (
            receipt.get("id") != key
            or receipt.get("delivery_id") != key
            or receipt.get("message") != expected
            or receipt.get("owner", {}).get("profile_home") != str(home)
            or receipt.get("notification_category", "result")
            != ("diagnostic" if for_failure else "result")
        ):
            return NativeReportState(execution, "unknown", key)
        status = receipt.get("status")
        delivery = {
            "queued": "queued",
            "claimed": "claimed",
            "settled": "turn_completed",
            "failed": "failed",
            "cancelled": "cancelled",
            "ambiguous": "unknown",
        }.get(status, "unknown")
        return NativeReportState(execution, delivery, key)
    except Exception:
        return NativeReportState(execution, "unknown", key)


class ReportDeliveryUnavailable(RuntimeError):
    """A literal, report-only Bot Chat append is not supported here."""


def deliver_report(report: str) -> None:
    """Refuse without creating a session, scheduling a turn or writing state."""
    raise ReportDeliveryUnavailable(
        "Direct Bot Chat delivery is blocked: native delivery starts a tool-capable "
        "agent turn. Use native cron routing only after the caller enforces "
        "reporting-only execution and consent boundaries."
    )
