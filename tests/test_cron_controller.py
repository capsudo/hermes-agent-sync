"""Supervised positive contracts plus unchanged disabled-prototype denials.

The approved supervised driver replaces the old arbitrary-callback controller.
Positive tests exercise its typed file/Git path; the prototype remains disabled.
All approvals, models and host identities are synthetic, with disposable Git.
"""

import importlib

import pytest
from test_integration import service as service
from test_scheduled_worker import approved, worker

from hermes_agent_sync.cron_admission import NativeCronOccurrence


def controller_module():
    try:
        return importlib.import_module("hermes_agent_sync.cron_controller")
    except ModuleNotFoundError as exc:
        if exc.name != "hermes_agent_sync.cron_controller":
            raise
        pytest.fail("scheduled occurrence controller is not implemented")


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    import hermes_agent_sync.cron_admission as admission

    home = tmp_path / "profile"
    home.mkdir()
    occurrence = NativeCronOccurrence(
        "job",
        "execution",
        "fixture",
        home,
        (str(home), 1, 2),
        ("fixture-remote", "main"),
        False,
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T00:00:01+00:00",
    )
    state = {"occurrence": occurrence, "scope": b"explicit synthetic scope", "stop": False}

    def verify(_ctx):
        if state["occurrence"] is None:
            raise ValueError("not running")
        return state["occurrence"]

    monkeypatch.setattr(admission, "verify_native_cron", verify)
    return home, occurrence, state


def test_launch_is_one_use_across_controller_instances(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, _, llm, _ = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    before = len(llm.calls)
    with pytest.raises(w.WorkerBlocked):
        w.Claim(svc, resolve).start()
    claim.finish()
    with pytest.raises(w.WorkerBlocked):
        claim.start()
    assert len(llm.calls) == before


def test_stop_after_admission_may_finish_but_blocks_next_mutation(service, monkeypatch, git_run):
    # Reuse the end-to-end two-file acceptance contract, not a callback permit.
    from test_scheduled_worker import (
        test_already_started_file_finishes_but_next_apply_and_push_are_denied,
    )

    test_already_started_file_finishes_but_next_apply_and_push_are_denied(
        service, monkeypatch, git_run
    )


@pytest.mark.parametrize("denial", ["different-candidate", "revoked-policy"])
def test_each_mutation_requires_exact_input_and_current_policy(service, monkeypatch, denial):
    from contextlib import contextmanager

    from hermes_agent_sync.git_store import GitStore
    from hermes_agent_sync.scheduled_check import ScheduledCheckError

    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, _, settings = approved(service)
    w.approve(svc, resolve=resolve)
    original_remote = svc._store().fetch()
    (home / "SOUL.md").write_bytes(b"exact reviewed update")
    admitted, pushes = [], []
    real_admit = w.Claim.admit
    real_publish = GitStore.publish

    @contextmanager
    def admit(claim, kind, details):
        if denial == "revoked-policy":
            settings["scheduled-enabled"] = False
        else:
            details = dict(details, commit="f" * 40)
        with real_admit(claim, kind, details):
            admitted.append(kind)
            yield

    def publish(store, *args, **kwargs):
        pushes.append(args)
        return real_publish(store, *args, **kwargs)

    monkeypatch.setattr(w.Claim, "admit", admit)
    monkeypatch.setattr(GitStore, "publish", publish)
    with pytest.raises(ScheduledCheckError):
        w.run(svc, resolve=resolve)
    assert admitted == pushes == []
    assert svc._store().fetch() == original_remote
    assert (home / "SOUL.md").read_bytes() == b"exact reviewed update"


def test_interruption_before_occurrence_claim_does_not_start_driver_or_ledger(fixture):
    module = controller_module()
    home, occurrence, state = fixture
    scope = module.ApprovedScope(
        occurrence.job_id,
        occurrence.profile_home,
        occurrence.profile_fingerprint,
        occurrence.destination,
        state["scope"],
    )
    db = home / "occurrences.sqlite"
    effects = []
    controller = module.CronController(
        object(),
        scope,
        db,
        verify_scope=lambda expected: state["scope"] == expected,
        verify_operation=lambda binding: True,
        admit=lambda action: False,
    )
    with pytest.raises(module.ControllerBlocked):
        controller.run(lambda session: effects.append("started"))
    assert effects == []
    assert not db.exists()


def test_observed_failed_scope_permanently_stops_even_if_policy_recovers(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, _, _, settings = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    settings["scheduled-enabled"] = False
    with pytest.raises(w.WorkerBlocked):
        claim.validate()
    settings["scheduled-enabled"] = True
    with pytest.raises(w.WorkerBlocked):
        claim.validate()
    effects = []
    with pytest.raises(w.WorkerBlocked):
        with claim.admit("push", {}):
            effects.append("late effect")
    assert effects == []


def test_denied_operation_session_cannot_be_reused(service, monkeypatch):
    w = worker()
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, _, _, _ = approved(service)
    w.approve(svc, resolve=resolve)
    claim = w.Claim(svc, resolve)
    claim.start()
    effects = []
    for details in ({"commit": "forged", "expected_remote": "forged"}, {}):
        with pytest.raises(w.WorkerBlocked):
            with claim.admit("push", details):
                effects.append(details)
    with pytest.raises(w.WorkerBlocked):
        claim.finish()
    assert effects == []
    assert svc.journal.read() is None


def test_repeated_exact_operation_is_never_run_twice(service, monkeypatch):
    # The accepted implementation validates typed pending/journal transitions
    # and runs a real local Git push, never an arbitrary approved callable.
    from test_scheduled_worker import test_exact_admitted_effect_is_not_repeatable

    test_exact_admitted_effect_is_not_repeatable(service, monkeypatch)


def test_ledger_symlink_is_never_followed_or_modified(fixture, tmp_path):
    import sqlite3
    from contextlib import closing

    module = controller_module()
    home, occurrence, state = fixture
    scope = module.ApprovedScope(
        occurrence.job_id,
        home,
        occurrence.profile_fingerprint,
        occurrence.destination,
        state["scope"],
    )
    target = tmp_path / "unrelated.sqlite"
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("CREATE TABLE existing_data (value TEXT)")
        db.execute("INSERT INTO existing_data VALUES ('preserved')")
    before = target.read_bytes()
    ledger = home / "ledger.sqlite"
    ledger.symlink_to(target)
    calls = []
    controller = module.CronController(
        object(),
        scope,
        ledger,
        verify_scope=lambda value: value == state["scope"],
        verify_operation=lambda _value: True,
        admit=lambda action: (action(), True)[1],
    )
    with pytest.raises(module.ControllerBlocked):
        controller.run(lambda session: calls.append("driver"))
    assert calls == []
    assert ledger.is_symlink() and ledger.resolve() == target
    assert target.read_bytes() == before


def regression_controller(fixture, ledger, *, admit=None, verify_operation=None):
    module = controller_module()
    home, occurrence, state = fixture
    scope = module.ApprovedScope(
        occurrence.job_id,
        home,
        occurrence.profile_fingerprint,
        occurrence.destination,
        state["scope"],
    )
    return module.CronController(
        object(),
        scope,
        ledger,
        verify_scope=lambda value: value == state["scope"],
        verify_operation=verify_operation or (lambda _value: True),
        admit=admit or (lambda action: (action(), True)[1]),
    )


def test_replaced_occurrence_ledger_cannot_replay_a_claimed_fire(fixture):
    import sqlite3
    from contextlib import closing

    module = controller_module()
    home, occurrence, _state = fixture
    ledger = home / "ledger.sqlite"
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute(
            "CREATE TABLE occurrences (profile TEXT NOT NULL, job TEXT NOT NULL, "
            "instant TEXT NOT NULL, execution TEXT NOT NULL, "
            "PRIMARY KEY(profile, job, instant))"
        )
        db.execute(
            "INSERT INTO occurrences VALUES (?, ?, ?, ?)",
            (
                occurrence.profile,
                occurrence.job_id,
                occurrence.scheduled_instant,
                occurrence.execution_id,
            ),
        )
    original = home / "original-ledger.sqlite"
    ledger.rename(original)
    before = original.read_bytes()
    effect = home / "effect.txt"
    calls = []

    def driver(session):
        calls.append("driver")
        session.mutate(b"approved", lambda: effect.write_bytes(b"replayed"))

    with pytest.raises(module.ControllerBlocked):
        regression_controller(fixture, ledger).run(driver)
    assert calls == []
    assert not effect.exists()
    assert original.read_bytes() == before
    assert not ledger.exists()


def test_verified_binding_cannot_authorize_unrelated_callable(fixture):
    module = controller_module()
    home, _occurrence, _state = fixture
    approved = b"path=allowed.txt;after=allowed"
    allowed, other = home / "allowed.txt", home / "unapproved.txt"
    calls = []

    def driver(session):
        calls.append("driver")
        session.mutate(approved, lambda: other.write_bytes(b"unapproved"))

    with pytest.raises(module.ControllerBlocked):
        regression_controller(
            fixture,
            home / "ledger.sqlite",
            verify_operation=lambda binding: binding == approved,
        ).run(driver)
    assert calls == []
    assert not allowed.exists() and not other.exists()


def test_host_observed_stop_before_callable_prevents_operation(fixture):
    import inspect
    import sys
    import threading

    module = controller_module()
    home, _occurrence, _state = fixture
    state = {"stopped": False}
    lock = threading.Lock()
    gate, done = threading.Event(), threading.Event()
    events = []
    effect = home / "after-stop.txt"

    def admit(action):
        with lock:
            if state["stopped"]:
                events.append("host_observed_stop")
                return False
            action()
            return True

    def stopper():
        if not gate.wait(2):
            return
        with lock:
            state["stopped"] = True
        assert admit(lambda: events.append("incorrectly_admitted")) is False
        done.set()

    worker = threading.Thread(target=stopper, daemon=True)
    worker.start()
    # The reviewed implementation has a gap after its ticket has returned and
    # before it calls operation. The fail-closed controller never reaches it.
    lines, first = inspect.getsourcelines(module._Session.mutate)
    call_lines = {first + i for i, line in enumerate(lines) if "return operation()" in line}

    def trace(frame, event, arg):
        if (
            event == "line"
            and frame.f_code is module._Session.mutate.__code__
            and frame.f_lineno in call_lines
        ):
            events.append("ticket_returned")
            gate.set()
            if not done.wait(5):
                raise RuntimeError("stopper failed")
            sys.settrace(None)
        return trace

    def operation():
        events.append("operation_started")
        effect.write_bytes(b"after stop")

    def driver(session):
        events.append("driver_started")
        session.mutate(b"approved", operation)

    sys.settrace(trace)
    try:
        with pytest.raises(module.ControllerBlocked):
            regression_controller(fixture, home / "ledger.sqlite", admit=admit).run(driver)
    finally:
        sys.settrace(None)
        gate.set()
        worker.join(5)
    assert not worker.is_alive()
    assert "operation_started" not in events
    assert not effect.exists()


def test_direct_mutation_session_cannot_bypass_disabled_run(fixture):
    module = controller_module()
    home, occurrence, _state = fixture
    controller = regression_controller(fixture, home / "ledger.sqlite")
    session = module._Session(controller, occurrence)
    effects = []
    with pytest.raises(module.ControllerBlocked):
        session.mutate(b"approved", lambda: effects.append("ran"))
    assert effects == []
    assert not (home / "ledger.sqlite").exists()


def test_stop_observed_before_claim_cannot_create_ledger(fixture):
    import inspect
    import sys
    import threading

    module = controller_module()
    home, _occurrence, _state = fixture
    ledger = home / "late-ledger.sqlite"
    state = {"stopped": False}
    lock = threading.Lock()
    gate, done = threading.Event(), threading.Event()
    events = []

    def admit(action):
        with lock:
            if state["stopped"]:
                events.append("host_observed_stop")
                return False
            action()
            return True

    def stopper():
        if not gate.wait(2):
            return
        with lock:
            state["stopped"] = True
        admit(lambda: events.append("incorrectly_admitted"))
        done.set()

    worker = threading.Thread(target=stopper, daemon=True)
    worker.start()
    lines, first = inspect.getsourcelines(module.CronController.run)
    claim_lines = {first + i for i, line in enumerate(lines) if "sqlite3.connect(" in line}

    def trace(frame, event, arg):
        if (
            event == "line"
            and frame.f_code is module.CronController.run.__code__
            and frame.f_lineno in claim_lines
        ):
            events.append("claim_ticket_returned")
            gate.set()
            if not done.wait(5):
                raise RuntimeError("stopper failed")
            sys.settrace(None)
        return trace

    sys.settrace(trace)
    try:
        with pytest.raises(module.ControllerBlocked):
            regression_controller(fixture, ledger, admit=admit).run(
                lambda _session: events.append("driver_started")
            )
    finally:
        sys.settrace(None)
        gate.set()
        worker.join(5)
    assert not worker.is_alive()
    assert "host_observed_stop" in events
    assert "driver_started" not in events
    assert not ledger.exists()


def test_stale_copied_context_cannot_run_after_host_revokes_worker(fixture):
    import contextvars

    module = controller_module()
    home, _occurrence, _state = fixture
    stale_routing = contextvars.ContextVar("cron-routing")
    token = stale_routing.set("same-previously-verified-occurrence")
    try:
        stale_context = contextvars.copy_context()
    finally:
        stale_routing.reset(token)
    host = {"revoked": True, "claim_owner": "new-worker"}
    calls = []
    ledger = home / "stale-ledger.sqlite"
    effect = home / "stale-effect.txt"
    controller = regression_controller(fixture, ledger)

    def stale_worker():
        assert stale_routing.get() == "same-previously-verified-occurrence"
        assert host == {"revoked": True, "claim_owner": "new-worker"}
        controller.run(
            lambda session: (
                calls.append("driver"),
                session.mutate(b"approved", lambda: effect.write_bytes(b"stale")),
            )
        )

    with pytest.raises(module.ControllerBlocked):
        stale_context.run(stale_worker)
    assert calls == []
    assert not ledger.exists() and not effect.exists()


def test_blocked_controller_does_not_consult_untrusted_callbacks(fixture):
    module = controller_module()
    home, _occurrence, _state = fixture
    calls = []
    ledger = home / "ledger.sqlite"
    controller = regression_controller(
        fixture,
        ledger,
        admit=lambda action: calls.append("admit") or True,
        verify_operation=lambda binding: calls.append("verify operation") or True,
    )
    controller._verify_scope = lambda scope: calls.append("verify scope") or True
    with pytest.raises(module.ControllerBlocked, match="host lifetime authority unavailable"):
        controller.run(lambda session: calls.append("driver"))
    assert calls == []
    assert not ledger.exists()
