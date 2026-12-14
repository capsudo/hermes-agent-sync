"""Native tool-call correlation for original manual replies.

Hermes owns these hook/middleware identifiers, not the model's tool arguments.
This is session/turn correlation under the native operator trust contract, not
physical-human attestation. Code with same-user access to Hermes is trusted.
"""

import threading
from contextvars import ContextVar
from dataclasses import dataclass

_CALL = ContextVar("profile_sync_manual_reply_call", default=None)
_TURN = ContextVar("profile_sync_original_turn", default=None)
_TURNS = {}
_TURN_LOCK = threading.RLock()


@dataclass
class _Turn:
    home: str
    session_id: str
    turn_id: str
    task_id: str
    report: bool
    active: bool = True


def observe_turn(home, *, user_message, session_id, turn_id, task_id):
    """Bind host original input; recognized framing can only remove authority."""
    from pathlib import Path

    home = str(Path(home).resolve())
    report = type(user_message) is str and user_message.lstrip().startswith(
        ("[Cronjob ", "[PROFILE_SYNC_SCHEDULED_REPORT_V1]")
    )
    if any(type(value) is not str or not value for value in (session_id, turn_id, task_id)):
        if report:
            with _TURN_LOCK:
                # Without origin IDs, no executor can safely associate this
                # report with an older ordinary session. Revoke those copies
                # and retain a profile-only denial for fresh executor contexts.
                for (profile, _), previous in _TURNS.items():
                    if profile == home:
                        previous.active = False
                turn = _Turn(home, "", "", "", True, active=False)
                _TURNS[(home, "")] = turn
                _TURN.set({**(_TURN.get() or {}), home: turn})
        return
    key = (home, session_id)
    with _TURN_LOCK:
        previous = _TURNS.get(key)
        if previous and (previous.turn_id, previous.task_id) == (turn_id, task_id):
            previous.report |= report  # Repeated hook calls never unmark a report.
            turn = previous
        else:
            if previous:
                previous.active = False  # Revoke every inherited/copied context.
            turn = _Turn(key[0], session_id, turn_id, task_id, report)
            _TURNS[key] = turn
        if report:
            fallback = _TURNS.get((home, ""))
            if fallback is None or fallback.session_id:
                # A fresh model executor must not escape a known report by
                # dropping or changing its origin. Exact ordinary turns take
                # precedence; keep an unknown-origin denial stronger still.
                _TURNS[(home, "")] = turn
        _TURN.set({**(_TURN.get() or {}), home: turn})


def require_workflow_turn(home):
    """No positive permission is conferred by the absence of report framing."""
    from pathlib import Path

    home = str(Path(home).resolve())
    with _TURN_LOCK:
        turn = (_TURN.get() or {}).get(home)
        fallback = _TURNS.get((home, ""))
        if turn is None and fallback is not None and not fallback.session_id:
            # Direct native operator commands have their own trusted ingress
            # and need not follow a model turn. Only unidentifiable reports
            # require this profile-wide conservative fallback at that boundary.
            turn = fallback
    if turn is not None:
        if turn.report or not turn.active:
            raise ValueError("Scheduled report/stale turn may inspect status only")


@dataclass
class _Call:
    session_id: str
    turn_id: str
    task_id: str
    pending_id: str
    thread_id: int
    active: bool = True


def current_call():
    call = _CALL.get()
    if call is None or not call.active or call.thread_id != threading.get_ident():
        raise ValueError("Original reply requires an active native tool invocation")
    return call


def tool_execution(
    *, tool_name, args, next_call, home=None, session_id="", turn_id="", task_id="", **kwargs
):
    """Bind denial to host invocation IDs even across native executor hops."""
    from pathlib import Path

    if tool_name != "profile_sync" or home is None:
        return _reply_execution(
            tool_name=tool_name,
            args=args,
            next_call=next_call,
            session_id=session_id,
            turn_id=turn_id,
            task_id=task_id,
        )
    home = str(Path(home).resolve())
    inherited = (_TURN.get() or {}).get(home)
    with _TURN_LOCK:
        if any(type(value) is not str or not value for value in (session_id, turn_id, task_id)):
            turn = _Turn(home, "", "", "", True, active=False)
        else:
            turn = _TURNS.get((home, session_id)) or _TURNS.get((home, ""))
        if inherited is not None and (inherited.report or not inherited.active):
            turn = inherited  # A later operator turn cannot revive old report work.
        elif turn is not None and (turn.turn_id, turn.task_id) != (turn_id, task_id):
            turn = _Turn(home, session_id, turn_id, task_id, True, active=False)
    token = _TURN.set({**(_TURN.get() or {}), home: turn})
    try:
        if args.get("action", "check") != "status":
            try:
                require_workflow_turn(home)
            except ValueError:
                import json

                return json.dumps(
                    {
                        "status": "error",
                        "message": "Scheduled report/stale turn may inspect status only",
                    }
                )
        return _reply_execution(
            tool_name=tool_name,
            args=args,
            next_call=next_call,
            session_id=session_id,
            turn_id=turn_id,
            task_id=task_id,
        )
    finally:
        _TURN.reset(token)


def _reply_execution(*, tool_name, args, next_call, session_id="", turn_id="", task_id=""):
    """Correlate the real native invocation; never add or rewrite answer text."""
    if tool_name != "profile_sync" or args.get("action") != "answer":
        return next_call(args)
    values = (session_id, turn_id, task_id, args.get("pending_id"))
    if any(type(value) is not str or not value for value in values):
        return next_call(args)  # The service refuses answers without a current call.
    call = _Call(*values, thread_id=threading.get_ident())
    token = _CALL.set(call)
    try:
        return next_call(args)
    finally:
        call.active = False  # Revoke evidence in every inherited context too.
        _CALL.reset(token)
