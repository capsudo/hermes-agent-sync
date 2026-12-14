"""Local operator scheduling commands never accept model-written approval."""

import json
from types import SimpleNamespace

import pytest
from test_integration import service as service


@pytest.fixture
def commands(service, monkeypatch):
    from hermes_agent_sync import native_host

    build, home, _, _ = service
    svc = build()
    operator = SimpleNamespace(
        profile_home=home, principal="operator-chat", key="operator-chat", platform="desktop"
    )
    bot = SimpleNamespace(
        profile_home=home, principal="canonical-bot", key="canonical-bot", platform="bot-chat"
    )
    svc.identity_provider = lambda **kw: operator
    monkeypatch.setattr(native_host, "scheduled_bot_identity", lambda: bot)
    return svc, operator, bot


def test_schedule_status_uses_owning_bot_scope_without_enabling(commands, monkeypatch):
    from hermes_agent_sync import scheduled_worker

    svc, _, bot = commands
    calls = []

    def status(service, *, resolve):
        scope = resolve()
        calls.append((service._identity().principal, scope))
        return {"status": "schedule-status", "enabled": False, "revision": "a" * 64}

    monkeypatch.setattr(scheduled_worker, "status", status, raising=False)
    result = json.loads(svc.command("schedule-status"))
    assert result["status"] == "schedule-status", result
    assert len(calls) == 1
    principal, scope = calls[0]
    assert principal == bot.principal == scope[3]
    assert scope[:3] == (svc.home, svc.repo_url, svc.branch)
    assert svc.state.read() is None


@pytest.mark.parametrize("action", ["schedule-approve", "schedule-stop"])
def test_direct_schedule_changes_forward_only_exact_revision(commands, monkeypatch, action):
    from hermes_agent_sync import scheduled_worker

    svc, _, bot = commands
    calls = []
    revision = "b" * 64

    def approve(service, *, resolve, expected_revision):
        calls.append((action, service._identity().principal, expected_revision, resolve()[3]))
        return "new-generation"

    def stop(service, *, expected_revision):
        calls.append((action, service.home, expected_revision, bot.principal))
        return "new-generation"

    monkeypatch.setattr(scheduled_worker, "approve", approve)
    monkeypatch.setattr(scheduled_worker, "stop", stop)
    result = json.loads(svc.command(f"{action} {revision}"))
    assert result["status"] == (
        "schedule-approved" if action == "schedule-approve" else "schedule-stopped"
    )
    expected_owner = bot.principal if action == "schedule-approve" else svc.home
    assert calls == [(action, expected_owner, revision, bot.principal)]
    assert svc.state.read() is None


@pytest.mark.parametrize(
    "raw",
    ["schedule-approve", "schedule-stop", "schedule-stop bad extra", "schedule-status extra"],
)
def test_malformed_schedule_commands_never_change_authority(commands, monkeypatch, raw):
    from hermes_agent_sync import scheduled_worker

    svc, _, _ = commands
    calls = []
    monkeypatch.setattr(scheduled_worker, "approve", lambda *a, **kw: calls.append("approve"))
    monkeypatch.setattr(scheduled_worker, "stop", lambda *a, **kw: calls.append("stop"))
    assert json.loads(svc.command(raw))["status"] == "error"
    assert calls == []


def test_model_cannot_enroll_or_stop_scheduling(commands, monkeypatch):
    from hermes_agent_sync import scheduled_worker

    svc, _, _ = commands
    calls = []
    monkeypatch.setattr(scheduled_worker, "approve", lambda *a, **kw: calls.append("approve"))
    monkeypatch.setattr(scheduled_worker, "stop", lambda *a, **kw: calls.append("stop"))
    for action in ("schedule-approve", "schedule-stop"):
        assert json.loads(svc.tool({"action": action, "pending_id": "b" * 64}))["status"] == "error"
    assert calls == []


def test_stop_remains_available_if_canonical_bot_chat_was_retired(commands, monkeypatch):
    from hermes_agent_sync import native_host, scheduled_worker

    svc, _, _ = commands
    calls = []

    def unavailable():
        raise RuntimeError("Canonical Bot Chat was retired")

    def stop(service, *, expected_revision):
        calls.append(expected_revision)
        return "revoked-generation"

    monkeypatch.setattr(native_host, "scheduled_bot_identity", unavailable)
    monkeypatch.setattr(scheduled_worker, "stop", stop)
    result = json.loads(svc.command("schedule-stop " + "c" * 64))
    assert result["status"] == "schedule-stopped", result
    assert calls == ["c" * 64]


def test_status_supplies_current_stop_revision_after_chat_retirement(commands, monkeypatch):
    from hermes_agent_sync import native_host, scheduled_worker

    svc, _, _ = commands
    scheduled_worker.stop(svc)
    current = scheduled_worker._authority(svc).read()

    def unavailable():
        raise RuntimeError("Canonical Bot Chat was retired")

    monkeypatch.setattr(native_host, "scheduled_bot_identity", unavailable)
    shown = json.loads(svc.command("schedule-status"))
    assert shown["status"] == "scheduled-status", shown
    assert shown["enrollment_revision"] is None
    assert shown["blocked"]
    assert scheduled_worker._authority(svc).read() == current
    result = json.loads(svc.command("schedule-stop " + shown["revision"]))
    assert result["status"] == "schedule-stopped", result
    assert scheduled_worker._authority(svc).read()["generation"] != current["generation"]
