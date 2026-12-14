"""Plugin consent boundary when native host modules are unavailable."""

import builtins
import json
import sys
from types import SimpleNamespace

import pytest
from test_integration import service as service_fixture
from test_plugin import Context

from hermes_agent_sync.plugin import register

service = service_fixture


@pytest.mark.parametrize(
    "raw",
    [
        "answer pending keep",
        "approve pending --writers-paused",
        "setup pending",
        "delete pending SOUL.md",
    ],
)
def test_mutating_command_fails_closed_when_host_context_import_fails(monkeypatch, raw):
    context = Context()
    register(context)
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            calls.append("service")
            return cls()

        def command(self, *args, **kwargs):
            calls.append("command")
            return json.dumps({"status": "unexpected"})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name in {"agent.session_source", "gateway.session_context"}:
            raise ImportError("synthetic host API unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    result = json.loads(context.commands[0]["handler"](raw))
    assert result["status"] == "error"
    assert calls == []


def test_status_may_remain_readable_when_host_authorization_api_missing(monkeypatch):
    """Safe status dispatch still delegates identity and privacy checks to the service."""
    context = Context()
    register(context)
    calls = []

    class Service:
        @classmethod
        def from_context(cls, ctx):
            return cls()

        def command(self, *args, **kwargs):
            calls.append(args)
            return json.dumps({"status": "idle"})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name in {"agent.session_source", "gateway.session_context"}:
            raise ImportError("synthetic host API unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    assert json.loads(context.commands[0]["handler"]("status"))["status"] == "idle"
    assert calls == [("status",)]


def test_verified_messaging_forwarding_preserves_original_arguments(monkeypatch):
    import asyncio

    context = Context()
    register(context)
    calls = []
    native_source = object()
    monkeypatch.setitem(
        sys.modules,
        "gateway.session_context",
        SimpleNamespace(session_is_messaging_surface=lambda: True),
    )

    async def authenticated_dispatch(raw, callback):
        calls.append(("verified ingress", raw))
        return callback()

    monkeypatch.setitem(
        sys.modules,
        "hermes_agent_sync.messaging",
        SimpleNamespace(run_command=authenticated_dispatch),
    )

    class Service:
        @classmethod
        def from_context(cls, ctx):
            return cls()

        def command(self, raw, **kwargs):
            calls.append((raw, kwargs))
            return json.dumps({"status": "pending"})

    monkeypatch.setitem(
        sys.modules, "hermes_agent_sync.integration", SimpleNamespace(SyncService=Service)
    )
    result = asyncio.run(
        context.commands[0]["handler"](
            "answer abc keep",
            session_id="s",
            session_key="k",
            platform="telegram",
            source=native_source,
        )
    )
    assert json.loads(result)["status"] == "pending"
    assert calls == [
        ("verified ingress", "answer abc keep"),
        (
            "answer abc keep",
            {
                "session_id": "s",
                "session_key": "k",
                "platform": "telegram",
                "source": native_source,
            },
        ),
    ]


def test_scheduled_question_offers_revision_bound_slash_not_original_text(service, monkeypatch):
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    from hermes_agent_sync.scheduled_check import check, review

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    llm.ask = True
    result = review(svc, resolve=scope, pending_id=pid)
    assert result["status"] == "pending"
    assert f"/profile-sync answer {pid} {result['revision']} TEXT" in result["next"]
    assert "plain-text reply continuation remains blocked" in result["next"]
    assert "does not approve file writes or deletions" in result["next"]


def test_model_cannot_supply_an_unverified_manual_answer(service):
    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    llm.ask = True
    result = json.loads(build().command("setup " + initial))
    assert result["status"] == "pending"
    svc = build()
    with svc.state.locked():
        before = svc._load()["pending"]
    calls = len(llm.calls)
    answer = json.loads(build().tool({"action": "answer", "pending_id": initial, "answer": "keep"}))
    assert answer["status"] == "error"
    assert len(llm.calls) == calls
    with svc.state.locked():
        after = svc._load()["pending"]
    assert after == before
    assert svc.journal.read() is None


def test_completed_scheduled_outcome_is_not_reported_idle(service, monkeypatch):
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    from hermes_agent_sync.scheduled_check import check, execute_ready, review

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    assert execute_ready(svc, resolve=scope, pending_id=pid)["status"] == "completed"
    result = json.loads(build().tool({"action": "status"}))
    assert result["status"] != "idle"
    assert any(
        event["pending_id"] == pid and event["delivery"] == "uncertain"
        for event in result["scheduled_outcomes"]
    )


def test_scheduled_outcome_status_is_profile_principal_scoped(service, monkeypatch):
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    from hermes_agent_sync.scheduled_check import check, execute_ready, review

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    assert execute_ready(svc, resolve=scope, pending_id=pid)["status"] == "completed"
    assert json.loads(build("other-user").tool({"action": "status"})) == {"status": "idle"}
    assert json.loads(build("other-user").command("status")) == {"status": "idle"}
    own = json.loads(build().command("status"))
    assert own["status"] == "scheduled-outcomes"
    assert own["scheduled_outcomes"][0]["pending_id"] == pid


def test_scheduled_outcome_status_reports_when_saved_policy_changed(service, monkeypatch):
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    from hermes_agent_sync.scheduled_check import check, execute_ready, review

    build, home, _, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = check(svc, resolve=scope)["pending_id"]
    assert review(svc, resolve=scope, pending_id=pid)["status"] == "ready"
    assert execute_ready(svc, resolve=scope, pending_id=pid)["status"] == "completed"
    with svc.state.locked():
        state = svc._load()
        state["scheduled_outcomes"][0]["scheduled_settings"]["memory-guard-enabled"] = 0
        svc._save(state)
    assert json.loads(build().tool({"action": "status"}))["status"] == "error"


def test_scheduled_review_tool_fails_closed_before_review_or_state_changes(service, monkeypatch):
    from hermes_agent_sync import scheduled_check

    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"scheduled change")
    svc = build()

    def scope():
        return (home, svc.repo_url, svc.branch, "fixture-user", False)

    pid = scheduled_check.check(svc, resolve=scope)["pending_id"]
    with svc.state.locked():
        before = svc._load()
    before_calls = list(llm.calls)
    review_calls = []

    def forbidden_review(*args, **kwargs):
        review_calls.append((args, kwargs))
        return {"status": "pending"}

    monkeypatch.setattr(scheduled_check, "review", forbidden_review)
    result = json.loads(svc.tool({"action": "scheduled-review", "pending_id": pid}))

    assert review_calls == []
    assert result["status"] == "error"
    assert "blocked" in result["message"].lower()
    assert llm.calls == before_calls
    with svc.state.locked():
        assert svc._load() == before
    assert (home / "SOUL.md").read_bytes() == b"scheduled change"
