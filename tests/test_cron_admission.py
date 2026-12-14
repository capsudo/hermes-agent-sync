"""Fail-closed admission checks. All profiles and jobs are disposable fixtures."""

import importlib
import json
import sys
from dataclasses import dataclass, replace
from datetime import UTC
from types import ModuleType, SimpleNamespace

import pytest
from test_integration import service as service_fixture

service = service_fixture


@dataclass(frozen=True)
class CronExecution:
    job_id: str
    execution_id: str
    source: str
    scheduled_instant: str
    started_at: str
    profile: str


def test_plugin_description_does_not_promise_unwired_auto_application():
    from test_plugin import Context

    from hermes_agent_sync.plugin import register

    ctx = Context()
    register(ctx)
    description = ctx.tools[0]["schema"]["description"].lower()
    assert "automatically apply" not in description
    assert "scheduled review is blocked" in description


@pytest.fixture
def native(monkeypatch, tmp_path):
    home = tmp_path / "profile"
    home.mkdir()
    from datetime import datetime

    now = datetime.now(UTC).isoformat()
    execution = CronExecution(
        job_id="job-123",
        execution_id="a" * 32,
        source="builtin",
        scheduled_instant=now,
        started_at=now,
        profile="p",
    )
    row = dict(
        id=execution.execution_id,
        job_id=execution.job_id,
        status="running",
        source=execution.source,
        scheduled_instant=execution.scheduled_instant,
        started_at=execution.started_at,
        pid=__import__("os").getpid(),
    )
    job = dict(
        id="job-123",
        enabled=True,
        no_agent=False,
        script="profile-sync-cron.py",
        deliver="bot-chat",
    )
    settings = {
        "scheduled-cron-job-id": "job-123",
        "data-repo-url": "fixture-url",
        "data-repo-branch": "master",
        "memory-guard-enabled": False,
    }
    state = dict(execution=execution, row=row, job=job, settings=settings, profile="p")

    class PluginContext:
        def current_cron_execution(self):
            return state["execution"]

        def get_config(self, key, default=None):
            return state["settings"].get(key, default)

    modules = {
        "hermes_cli.plugins": dict(PluginContext=PluginContext),
        "hermes_cli.profiles": dict(current_profile_name=lambda default: state["profile"]),
        "cron.execution_identity": dict(CronExecution=CronExecution),
        "cron.jobs": dict(get_job=lambda job_id: state["job"]),
        "cron.executions": dict(get_execution=lambda execution_id: state["row"]),
    }
    for name, attrs in modules.items():
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    import hermes_agent_sync.native_host as host

    monkeypatch.setattr(host, "_profile", lambda: (home, (str(home), 1, 2)))
    import hermes_agent_sync.scheduled_policy as policy

    monkeypatch.setattr(policy, "require_scheduled_plugin_enabled", lambda: None)
    return PluginContext(), state, home


def admission():
    try:
        return importlib.import_module("hermes_agent_sync.cron_admission")
    except ModuleNotFoundError as exc:
        if exc.name != "hermes_agent_sync.cron_admission":
            raise
        pytest.fail("verified native cron admission is missing")


def test_valid_bound_scheduler_execution_is_identified(native):
    ctx, state, home = native
    result = admission().verify_native_cron(ctx)
    assert result.job_id == "job-123"
    assert result.execution_id == "a" * 32
    assert result.profile_home == home
    assert result.destination == ("fixture-url", "master")


@pytest.mark.parametrize(
    "mutation",
    [
        lambda s: s.update(execution=None),
        lambda s: s.update(execution=replace(s["execution"], job_id="other")),
        lambda s: s.update(execution=replace(s["execution"], source="direct")),
        lambda s: s.update(execution=replace(s["execution"], source="webhook")),
        lambda s: s.update(execution=replace(s["execution"], scheduled_instant=None)),
        lambda s: s.update(execution=replace(s["execution"], profile="other")),
        lambda s: s.update(profile="other"),
        lambda s: s["row"].update(status="completed"),
        lambda s: s["row"].update(job_id="other"),
        lambda s: s["row"].update(source="direct"),
        lambda s: s["row"].update(scheduled_instant="stale"),
        lambda s: s["row"].update(started_at="stale"),
        lambda s: s["job"].update(enabled=False),
        lambda s: s["job"].update(no_agent=True),
        lambda s: s["job"].update(deliver="origin"),
        lambda s: s["job"].update(script="other.py"),
        lambda s: s["settings"].update({"scheduled-cron-job-id": "other"}),
        lambda s: s["settings"].update({"memory-guard-enabled": 0}),
        lambda s: s["settings"].update({"data-repo-url": ""}),
    ],
)
def test_hostile_or_stale_execution_is_rejected(native, mutation):
    ctx, state, home = native
    mutation(state)
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


def test_model_supplied_context_object_is_rejected(native):
    ctx, state, home = native
    with pytest.raises(ValueError):
        admission().verify_native_cron(
            SimpleNamespace(
                current_cron_execution=lambda: state["execution"], get_config=ctx.get_config
            )
        )


def test_plugin_policy_must_remain_enabled(native, monkeypatch):
    ctx, state, home = native
    import hermes_agent_sync.scheduled_policy as policy

    monkeypatch.setattr(
        policy,
        "require_scheduled_plugin_enabled",
        lambda: (_ for _ in ()).throw(ValueError("disabled")),
    )
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


@pytest.mark.parametrize(
    "action",
    [
        "answer id yes",
        "approve id --writers-paused",
        "setup id",
        "resume id",
        "delete id SOUL.md",
        "recover id continue --writers-paused",
    ],
)
def test_ui_transport_and_rpc_alone_cannot_authorize_privileged_command(monkeypatch, action):
    from test_plugin import Context

    from hermes_agent_sync.plugin import register

    ctx = Context()
    register(ctx)
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            calls.append("service")
            return cls()

        def command(self, *a, **kw):
            return json.dumps({"status": "dispatched"})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    monkeypatch.setitem(
        sys.modules,
        "gateway.session_context",
        SimpleNamespace(
            session_is_messaging_surface=lambda: False, get_session_env=lambda n, default="": ""
        ),
    )
    monkeypatch.setitem(
        sys.modules, "agent.session_source", SimpleNamespace(session_source_for=lambda p: "desktop")
    )
    monkeypatch.setitem(
        sys.modules, "tui_gateway.transport", SimpleNamespace(current_transport=lambda: object())
    )
    monkeypatch.setitem(
        sys.modules,
        "tui_gateway.server",
        SimpleNamespace(_current_rpc_method=SimpleNamespace(get=lambda: "command.dispatch")),
    )
    assert json.loads(ctx.commands[0]["handler"](action))["status"] == "error"
    assert calls == []


def test_verifier_fails_if_job_binding_changes_during_lookup(native, monkeypatch):
    ctx, state, home = native

    def get_job(job_id):
        state["settings"]["scheduled-cron-job-id"] = "other"
        return state["job"]

    monkeypatch.setattr(sys.modules["cron.jobs"], "get_job", get_job)
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


def test_verifier_blocks_other_owner_process(native):
    ctx, state, home = native
    state["row"]["pid"] = -1
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


def test_verifier_blocks_stale_running_ledger(native):
    ctx, state, home = native
    state["row"].update(
        status="running",
        pid=__import__("os").getpid(),
        scheduled_instant="2001-01-01T00:00:00+00:00",
    )
    state["execution"] = replace(state["execution"], scheduled_instant="2001-01-01T00:00:00+00:00")
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


def test_verifier_rechecks_execution_after_job_lookup(native, monkeypatch):
    # Native ledger reads return snapshots; a worker can finish while job/config
    # lookup is in progress, even when its original context still exists.
    ctx, state, _ = native

    def get_execution(execution_id):
        return dict(state["row"])

    def get_job(job_id):
        state["row"]["status"] = "failed"
        return dict(state["job"])

    monkeypatch.setattr(sys.modules["cron.executions"], "get_execution", get_execution)
    monkeypatch.setattr(sys.modules["cron.jobs"], "get_job", get_job)
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


def test_verifier_rechecks_job_after_ledger_lookup(native, monkeypatch):
    ctx, state, _ = native
    reads = []

    def get_execution(execution_id):
        reads.append(execution_id)
        if len(reads) == 2:
            state["job"]["enabled"] = False
        return dict(state["row"])

    monkeypatch.setattr(sys.modules["cron.executions"], "get_execution", get_execution)
    with pytest.raises(ValueError):
        admission().verify_native_cron(ctx)


def test_runner_refuses_even_matching_native_identity_without_lifetime_proof(native):
    ctx, _, _ = native
    # Point-in-time identity evidence cannot authorize the later operation.
    assert admission().verify_native_cron(ctx).job_id == "job-123"
    with pytest.raises(ValueError, match="host lifetime"):
        admission().run_scheduled_occurrence(ctx, object(), resolve=lambda: None)


def test_precheck_does_not_suppress_unresolved_question_that_was_never_delivered(
    service, monkeypatch
):
    from test_cron_workflow import _approved

    from hermes_agent_sync import cron_admission, scheduled_check

    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, home, llm, resolve = _approved(service)
    (home / "SOUL.md").write_bytes(b"changed")
    pid = scheduled_check.check(svc, resolve=resolve)["pending_id"]
    llm.ask = True
    assert scheduled_check.review(svc, resolve=resolve, pending_id=pid)["status"] == "pending"
    with svc.state.locked():
        state = svc._load()
        events = state["scheduled_outcomes"]
        assert len(events) == 1
        assert events[0]["kind"] == "question"
        events[0]["delivery"] = "failed"
        svc._save(state)
    before = len(llm.calls)
    with pytest.raises(ValueError, match="Scheduled precheck blocked"):
        cron_admission.precheck(svc, resolve=resolve)
    assert len(llm.calls) == before
    with svc.state.locked():
        assert svc._load()["scheduled_outcomes"][0]["delivery"] == "failed"
