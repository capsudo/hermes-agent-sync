"""Scheduled questions may be clarified, but an answer is not apply approval.

Artificial inference, explicitly enabled fixture policy, disposable local Git.
The original native hook lacks a Bot Chat delivery-origin field, so model-tool
continuations deliberately remain blocked for scheduled pending questions.
"""

import json
from types import SimpleNamespace

import pytest
from test_integration import service as service

from hermes_agent_sync import manual_input, scheduled_check


@pytest.fixture
def scheduled_question(service, monkeypatch):
    build, home, llm, _ = service
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc = build()
    initial = json.loads(svc.tool({"action": "check"}))["pending_id"]
    assert json.loads(svc.command("setup " + initial))["status"] == "ready"
    assert json.loads(svc.command("approve " + initial + " --writers-paused"))["status"] == (
        "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed local instructions")

    def attended():
        fresh = build()
        identity = SimpleNamespace(
            profile_home=home,
            principal="fixture-user",
            key="fixture-user",
            platform="desktop",
            session_id="bot-chat-session",
        )
        fresh.identity_provider = lambda **kw: identity
        return fresh

    def resolve():
        current = attended()
        return home, current.repo_url, current.branch, "fixture-user", False

    pid = scheduled_check.check(attended(), resolve=resolve)["pending_id"]
    llm.ask = True
    question = scheduled_check.review(attended(), resolve=resolve, pending_id=pid)
    assert question["status"] == "pending"
    return attended, home, llm, pid, question, resolve


def test_revision_bound_scheduled_answer_only_reviews_after_restart(
    scheduled_question, monkeypatch
):
    attended, home, llm, pid, question, _ = scheduled_question
    svc = attended()  # Reopen durable state, not the instance that asked.
    head = svc._store().fetch()
    baseline = svc._store().baseline()
    writes = []

    def forbidden_automatic_execution(*args, **kwargs):
        writes.append(kwargs)
        raise RuntimeError("An answer is not automatic-execution authority")

    monkeypatch.setattr(scheduled_check, "execute_ready", forbidden_automatic_execution)
    llm.ask = False
    result = json.loads(
        svc.command(
            f"answer {pid} {question['revision']} Keep the local wording.",
            require_revision=True,
        )
    )
    # Check the independent record first: the service catches callback failures.
    assert writes == [], "Clarification reached the automatic write runner"
    assert result["status"] == "ready", result
    assert (home / "SOUL.md").read_bytes() == b"changed local instructions"
    assert svc.journal.read() is None
    assert svc._store().fetch() == head
    assert svc._store().baseline() == baseline
    assert attended().state.read()["pending"]["status"] == "ready"
    assert "user_clarifications" in llm.calls[-1]["messages"][1]["content"]


def test_scheduled_question_displays_revision_bound_manual_command(scheduled_question):
    _, _, _, pid, question, _ = scheduled_question
    assert f"/profile-sync answer {pid} {question['revision']}" in question["next"]
    assert "does not approve" in question["next"].lower()
    assert "original" in question["next"].lower()
    assert question["command_prefix"] == (f"/profile-sync {{action}} {pid} {question['revision']}")


@pytest.mark.parametrize("delivery", ["uncertain", "failed", "delivered"])
def test_native_report_cannot_become_scheduled_original_reply(scheduled_question, delivery):
    attended, home, llm, pid, _, _ = scheduled_question
    svc = attended()
    with svc.state.locked():
        state = svc._load()
        state["pending"]["delivery"] = delivery
        svc._save(state)
    before = svc.state.read()
    calls = len(llm.calls)
    # This is the actual native pre_llm_call shape: no delivery-origin flag.
    # A report and a user turn may both have platform=desktop and role=user.
    native_event = dict(
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.] Keep local.',
        session_id="bot-chat-session",
        turn_id="report-turn",
        task_id="bot-chat-session",
        platform="desktop",
        parent_session_id="",
        sender_id="",
        conversation_history=[{"role": "user", "content": "Keep local."}],
    )
    for _ in range(2):  # A duplicate/replayed report is not a fresh answer.
        assert attended().capture_reply(**native_event) is False
        result = manual_input.tool_execution(
            tool_name="profile_sync",
            args={"action": "answer", "pending_id": pid},
            session_id="bot-chat-session",
            turn_id="report-turn",
            task_id="bot-chat-session",
            next_call=attended().tool,
        )
        assert json.loads(result)["status"] == "error"
    assert attended().state.read() == before
    assert len(llm.calls) == calls
    assert (home / "SOUL.md").read_bytes() == b"changed local instructions"


def test_unmarked_plain_text_is_not_a_verified_scheduled_original_reply(scheduled_question):
    attended, _, llm, _, _, _ = scheduled_question
    calls = len(llm.calls)
    before = attended().state.read()
    assert (
        attended().capture_reply(
            user_message="Keep local.",
            session_id="bot-chat-session",
            turn_id="unmarked-turn",
            task_id="bot-chat-session",
        )
        is False
    )
    assert attended().state.read() == before
    assert len(llm.calls) == calls


def test_model_cannot_supply_scheduled_answer_even_with_copied_saved_reply(scheduled_question):
    attended, _, llm, pid, _, _ = scheduled_question
    svc = attended()
    with svc.state.locked():
        state = svc._load()
        state["pending"]["original_reply"] = {
            "text": "Keep local.",
            "session_id": "bot-chat-session",
            "turn_id": "copied-turn",
            "task_id": "bot-chat-session",
            "revision": svc._revision(state["pending"]),
        }
        svc._save(state)
    before = svc.state.read()
    calls = len(llm.calls)
    result = manual_input.tool_execution(
        tool_name="profile_sync",
        args={"action": "answer", "pending_id": pid},
        session_id="bot-chat-session",
        turn_id="copied-turn",
        task_id="bot-chat-session",
        next_call=svc.tool,
    )
    assert json.loads(result)["status"] == "error"
    assert svc.state.read() == before
    assert len(llm.calls) == calls


@pytest.mark.parametrize("change", ["old-revision", "foreign-chat", "files-changed"])
def test_stale_or_foreign_scheduled_command_does_not_review(scheduled_question, change):
    attended, home, llm, pid, question, _ = scheduled_question
    svc = attended()
    revision = question["revision"]
    if change == "old-revision":
        revision = "0" * 64
    elif change == "foreign-chat":
        svc.identity_provider = lambda **kw: SimpleNamespace(
            profile_home=home, principal="foreign-chat", key="foreign-chat", platform="desktop"
        )
    else:
        (home / "SOUL.md").write_bytes(b"newer local edits")
    calls = len(llm.calls)
    result = json.loads(svc.command(f"answer {pid} {revision} Keep local.", require_revision=True))
    assert result["status"] == ("stale" if change == "files-changed" else "error"), result
    assert len(llm.calls) == calls
    assert svc.journal.read() is None
    assert (home / "SOUL.md").read_bytes() == (
        b"newer local edits" if change == "files-changed" else b"changed local instructions"
    )


def test_second_question_rejects_replayed_revision_after_restart(scheduled_question):
    attended, home, llm, pid, question, _ = scheduled_question
    # The artificial reviewer asks another question, retaining the pending ID.
    command = f"answer {pid} {question['revision']} Keep local."
    result = json.loads(attended().command(command, require_revision=True))
    assert result["status"] == "pending", result
    assert result["revision"] != question["revision"]
    calls = len(llm.calls)
    before = attended().state.read()
    replay = json.loads(attended().command(command, require_revision=True))
    assert replay["status"] == "error", replay
    assert len(llm.calls) == calls
    assert attended().state.read() == before
    assert (home / "SOUL.md").read_bytes() == b"changed local instructions"


def test_pending_scheduled_question_suppresses_duplicate_check_after_restart(scheduled_question):
    attended, _, llm, _, _, resolve = scheduled_question
    before = attended().state.read()
    calls = len(llm.calls)
    for _ in range(2):
        assert scheduled_check.check(attended(), resolve=resolve) == {"wakeAgent": False}
    assert attended().state.read() == before
    assert len(llm.calls) == calls
    assert len(before["scheduled_outcomes"]) == 1


def test_reviewed_scheduled_answer_requires_new_exact_manual_approval(
    scheduled_question, monkeypatch
):
    attended, home, llm, pid, question, _ = scheduled_question
    automatic = []
    monkeypatch.setattr(scheduled_check, "execute_ready", lambda *args, **kw: automatic.append(kw))
    llm.ask = False
    answer = json.loads(
        attended().command(
            f"answer {pid} {question['revision']} Keep local.", require_revision=True
        )
    )
    assert automatic == []
    assert answer["status"] == "ready", answer
    calls = len(llm.calls)
    old_approval = json.loads(
        attended().command(
            f"approve {pid} {question['revision']} --writers-paused", require_revision=True
        )
    )
    assert old_approval["status"] == "error"
    assert attended().journal.read() is None
    assert attended().state.read()["pending"]["status"] == "ready"
    assert len(llm.calls) == calls
    # The ordinary manual apply boundary still works. Fixture Git is local only.
    result = json.loads(
        attended().command(
            f"approve {pid} {answer['revision']} --writers-paused", require_revision=True
        )
    )
    assert result["status"] == "completed", result
    assert automatic == []
    assert (home / "SOUL.md").read_bytes() == b"changed local instructions"
    assert attended().state.read()["pending"] is None
    assert attended()._store().fetch() == result["commit"]
