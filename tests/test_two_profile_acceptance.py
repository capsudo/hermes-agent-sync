"""Two-profile acceptance: artificial host/model, real isolated Git and filesystem.

Gateway-shaped roots do not certify deployment on two hosts or Desktop transport.
Scheduled stdout is exercised, not native Bot Chat delivery or live scheduling.
"""

import json
from types import SimpleNamespace

import pytest
from test_integration import ArtificialLLM

from hermes_agent_sync import manual_input, scheduled_check, scheduled_worker
from hermes_agent_sync.git_store import GitStore
from hermes_agent_sync.integration import SyncService
from hermes_agent_sync.safe_io import JournalStore


def tool(service, **args):
    return json.loads(service.tool(args))


def command(service, action, shown, suffix=""):
    return json.loads(
        service.command(
            f"{action} {shown['pending_id']} {shown['revision']} {suffix}".strip(),
            require_revision=True,
        )
    )


def tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(params=["gateways", "nested-host"])
def pair(request, tmp_path, git_repositories, git_run):
    left = git_repositories["left"]
    (left / "sync.yaml").write_text("version: 1\nskip-symlinks: true\ninclude: [SOUL.md]\n")
    (left / "SOUL.md").write_bytes(b"shared instructions\n")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Disposable two-profile seed")
    git_run(left, "push", "origin", "master")
    first = tmp_path / "gateway-a" / ".hermes"
    second = (
        tmp_path / "gateway-b" / ".hermes"
        if request.param == "gateways"
        else first / "profiles" / "work"
    )
    homes = [first, second]
    for i, home in enumerate(homes):
        (home / "memories").mkdir(parents=True)
        (home / "memories" / "MEMORY.md").write_text(f"machine-local {i}")
    models = [ArtificialLLM(), ArtificialLLM()]
    branches = ["master", "master"]

    def build(index, session="owner-session"):
        home, branch = homes[index], branches[index]
        url = str(git_repositories["remote"])
        settings = {
            "data-repo-url": url,
            "data-repo-branch": branch,
            "memory-guard-enabled": False,
            "scheduled-enabled": True,
        }
        context = SimpleNamespace(
            llm=models[index], get_config=lambda key, default=None: settings.get(key, default)
        )
        identity = SimpleNamespace(
            profile_home=home,
            principal="fixture:" + session,
            key="fixture:" + session,
            platform="desktop",
            session_id=session,
        )
        return SyncService(
            context,
            home,
            url,
            branch,
            identity_provider=lambda **kw: identity,
            store_factory=lambda path, url, branch: GitStore(path, url, branch, allow_file=True),
        )

    return SimpleNamespace(
        homes=homes,
        models=models,
        branches=branches,
        build=build,
        left=left,
        remote=git_repositories["remote"],
    )


def bootstrap(pair, index):
    setup = tool(pair.build(index), action="check")
    assert setup["status"] == "setup-required", setup
    ready = command(pair.build(index), "setup", setup)
    assert ready["status"] == "ready", ready
    assert not (pair.homes[index] / "SOUL.md").exists()
    result = command(pair.build(index), "approve", ready, "--writers-paused")
    assert result["status"] == "completed", result
    assert pair.build(index)._store().baseline().commit == result["commit"]
    return result["commit"]


def assert_noop_without_llm(pair, index):
    class NoLLM:
        @property
        def llm(self):
            raise AssertionError("No-op must not initialize a provider")

    svc = pair.build(index)
    context = NoLLM()
    context.get_config = svc.context.get_config
    svc.context = context
    assert tool(svc, action="check")["status"] == "no-op"


def test_shared_branch_propagates_without_sharing_private_state(pair, git_run):
    initial = bootstrap(pair, 0)
    assert pair.build(1).state.read() is None
    assert pair.build(1)._store().baseline() is None
    assert bootstrap(pair, 1) == initial
    a, b = pair.build(0), pair.build(1)
    assert a.root != b.root
    assert a.state.path != b.state.path
    assert a.journal.path != b.journal.path
    assert a._store().path != b._store().path
    untouched = tree(b.root)
    (pair.homes[0] / "SOUL.md").write_bytes(b"approved from gateway/profile A\n")
    ready = tool(pair.build(0), action="check")
    assert ready["status"] == "ready", ready
    assert ready["results"][0]["text"] == "approved from gateway/profile A\n"
    assert pair.build(0)._store().baseline().commit == initial
    assert tree(b.root) == untouched
    assert (pair.homes[1] / "SOUL.md").read_bytes() == b"shared instructions\n"
    published = command(pair.build(0), "approve", ready, "--writers-paused")
    assert published["status"] == "completed", published
    assert published["commit"] != initial
    assert git_run(pair.remote, "rev-parse", "refs/heads/master") == published["commit"]
    assert git_run(pair.remote, "show", "master:SOUL.md") == "approved from gateway/profile A"
    assert tree(b.root) == untouched
    assert pair.build(1)._store().baseline().commit == initial
    incoming = tool(pair.build(1), action="check")
    assert incoming["status"] == "ready", incoming
    assert incoming["pending_id"] != ready["pending_id"]
    result = command(pair.build(1), "approve", incoming, "--writers-paused")
    assert result["status"] == "completed", result
    assert result["commit"] == published["commit"]
    for i in range(2):
        assert (pair.homes[i] / "SOUL.md").read_bytes() == b"approved from gateway/profile A\n"
        assert (pair.homes[i] / "memories/MEMORY.md").read_text() == f"machine-local {i}"
        assert pair.build(i).state.read()["pending"] is None
        assert pair.build(i).journal.read() is None
        assert len(pair.models[i].calls) == 2
        assert_noop_without_llm(pair, i)


def test_separate_branches_never_propagate_to_the_other_profile(pair, git_run):
    git_run(pair.left, "checkout", "-b", "work")
    (pair.left / "SOUL.md").write_bytes(b"work branch instructions\n")
    git_run(pair.left, "add", "SOUL.md")
    git_run(pair.left, "commit", "-m", "Disposable independent branch")
    git_run(pair.left, "push", "origin", "work")
    pair.branches[1] = "work"
    first, second = bootstrap(pair, 0), bootstrap(pair, 1)
    assert first != second
    untouched = tree(pair.build(1).root)
    (pair.homes[0] / "SOUL.md").write_bytes(b"master-only update\n")
    ready = tool(pair.build(0), action="check")
    result = command(pair.build(0), "approve", ready, "--writers-paused")
    assert result["status"] == "completed", result
    assert git_run(pair.remote, "show", "master:SOUL.md") == "master-only update"
    assert git_run(pair.remote, "rev-parse", "refs/heads/work") == second
    assert tree(pair.build(1).root) == untouched
    assert_noop_without_llm(pair, 1)
    assert (pair.homes[1] / "SOUL.md").read_bytes() == b"work branch instructions\n"
    assert pair.build(1)._store().baseline().commit == second
    assert len(pair.models[1].calls) == 1


def answer_original(svc, pending_id, session="owner-session"):
    return json.loads(
        manual_input.tool_execution(
            tool_name="profile_sync",
            args={"action": "answer", "pending_id": pending_id},
            session_id=session,
            turn_id="answer-turn",
            task_id="answer-task",
            next_call=svc.tool,
        )
    )


def test_manual_questions_are_profile_session_and_revision_bound(pair):
    questions = []
    for i in range(2):
        setup = tool(pair.build(i), action="check")
        pair.models[i].ask = True
        question = command(pair.build(i), "setup", setup)
        assert question["status"] == "pending", question
        questions.append(question)
    assert questions[0]["pending_id"] != questions[1]["pending_id"]
    before = [tree(pair.build(i).root) for i in range(2)]
    for i in range(2):
        other = questions[1 - i]
        assert command(pair.build(i), "answer", other, "Keep remote.")["status"] == "error"
        assert tool(pair.build(i, "foreign-session"), action="status")["status"] == "error"
        assert not pair.build(i).capture_reply(
            user_message="Keep remote.",
            session_id="foreign-session",
            turn_id="foreign-turn",
            task_id="foreign-task",
        )
        assert answer_original(pair.build(i), other["pending_id"])["status"] == "error"
        assert tool(pair.build(i), action="check")["pending_id"] == questions[i]["pending_id"]
        assert len(pair.models[i].calls) == 1
        assert tree(pair.build(i).root) == before[i]
    assert pair.build(0).capture_reply(
        user_message="Keep the remote wording exactly.",
        session_id="owner-session",
        turn_id="answer-turn",
        task_id="answer-task",
    )
    captured = tree(pair.build(0).root)
    assert (
        answer_original(pair.build(0), questions[0]["pending_id"], "foreign-session")["status"]
        == "error"
    )
    assert tree(pair.build(0).root) == captured
    pair.models[0].ask = False
    ready = answer_original(pair.build(0), questions[0]["pending_id"])
    assert ready["status"] == "ready", ready
    assert len(pair.models[0].calls) == 2
    payload = json.loads(pair.models[0].calls[-1]["messages"][1]["content"])
    assert payload["user_clarifications"] == ["Keep the remote wording exactly."]
    assert not (pair.homes[0] / "SOUL.md").exists()
    assert command(pair.build(0), "approve", questions[0], "--writers-paused")["status"] == "error"
    assert (
        tool(pair.build(0), action="approve", pending_id=ready["pending_id"])["status"] == "error"
    )
    assert answer_original(pair.build(0), ready["pending_id"])["status"] == "error"
    assert command(pair.build(0), "approve", ready, "--writers-paused")["status"] == "completed"
    assert len(pair.models[0].calls) == 2
    assert tree(pair.build(1).root) == before[1]
    assert not (pair.homes[1] / "SOUL.md").exists()
    assert pair.build(1)._store().baseline() is None


def test_execution_journal_and_recovery_do_not_touch_sibling_pending(pair, monkeypatch):
    bootstrap(pair, 0)
    setup = tool(pair.build(1), action="check")
    pair.models[1].ask = True
    sibling = command(pair.build(1), "setup", setup)
    assert sibling["status"] == "pending", sibling
    before = tree(pair.build(1).root)
    (pair.homes[0] / "SOUL.md").write_bytes(b"journaled profile A upload\n")
    ready = tool(pair.build(0), action="check")
    original = JournalStore.clear
    target = pair.build(0).journal.path
    crashes = []

    def interrupt(store):
        if store.path == target:
            crashes.append(True)
            raise OSError("Disposable final-clear interruption")
        return original(store)

    with monkeypatch.context() as patch:
        patch.setattr(JournalStore, "clear", interrupt)
        assert command(pair.build(0), "approve", ready, "--writers-paused")["status"] == "error"
    assert crashes
    assert pair.build(0).journal.read() is not None
    assert pair.build(1).journal.read() is None
    assert tree(pair.build(1).root) == before
    assert tool(pair.build(0), action="check")["status"] == "recovery-required"
    status = tool(pair.build(0), action="status")
    recovered = command(pair.build(0), "recover", status, "continue --writers-paused")
    assert recovered["status"] == "completed", recovered
    assert pair.build(0).journal.read() is None
    assert pair.build(0)._store().baseline().commit == recovered["commit"]
    assert tree(pair.build(1).root) == before
    assert pair.build(1)._store().baseline() is None
    assert len(pair.models[0].calls) == 2
    assert len(pair.models[1].calls) == 1


def test_scheduled_questions_reports_and_manual_resume_are_profile_local(pair, monkeypatch):
    # Explicit fixture host policy, not evidence of native scheduler admission.
    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    for i in range(2):
        bootstrap(pair, i)

    def resolve(index):
        svc = pair.build(index)
        return svc.home, svc.repo_url, svc.branch, svc._identity().principal, False

    for i in range(2):
        svc = pair.build(i)
        shown = scheduled_worker.status(svc, resolve=lambda i=i: resolve(i))
        scheduled_worker.approve(
            svc, resolve=lambda i=i: resolve(i), expected_revision=shown["enrollment_revision"]
        )
    questions, reports = [], []
    for i in range(2):
        (pair.homes[i] / "SOUL.md").write_bytes(f"scheduled local {i}\n".encode())
        pair.models[i].ask = True
        report = scheduled_worker.run(pair.build(i), resolve=lambda i=i: resolve(i))
        assert report.startswith("[PROFILE_SYNC_SCHEDULED_REPORT_V1]")
        question = tool(pair.build(i), action="status")
        assert question["status"] == "pending", question
        assert question["pending_id"] in report
        assert "Keep this change?" in report
        assert "Bot Chat" in question["next"]
        assert "not approval" in report.lower()
        questions.append(question)
        reports.append(report)
    assert questions[0]["pending_id"] not in reports[1]
    assert questions[1]["pending_id"] not in reports[0]
    sibling = tree(pair.build(1).root)
    for i in range(2):
        before = tree(pair.build(i).root)
        assert (
            command(pair.build(i), "answer", questions[1 - i], "Keep local.")["status"] == "error"
        )
        assert not pair.build(i).capture_reply(
            user_message=reports[i],
            session_id="owner-session",
            turn_id="report-turn",
            task_id="report-task",
        )
        assert scheduled_worker.run(pair.build(i), resolve=lambda i=i: resolve(i)) == ""
        assert len(pair.models[i].calls) == 2
        assert pair.build(i).journal.read() is None
        assert tree(pair.build(i).root) == before
        outcomes = scheduled_check.outcomes(pair.build(i), resolve=lambda i=i: resolve(i))
        assert len(outcomes) == 1
        assert outcomes[0]["pending_id"] == questions[i]["pending_id"]
    # A native report turn is status-only. A fresh ordinary owner turn restores
    # command access, but still cannot supply a scheduled plain-text answer.
    pending_before = tree(pair.build(0).root)
    assert not pair.build(0).capture_reply(
        user_message="I will clarify with the exact slash command.",
        session_id="owner-session",
        turn_id="human-turn",
        task_id="human-task",
    )
    assert tree(pair.build(0).root) == pending_before
    pair.models[0].ask = False
    ready = command(pair.build(0), "answer", questions[0], "Keep local.")
    assert ready["status"] == "ready", ready
    assert scheduled_worker.run(pair.build(0), resolve=lambda: resolve(0)) == ""
    assert len(pair.models[0].calls) == 3
    assert pair.build(0).journal.read() is None
    assert pair.build(0)._store().baseline().commit == pair.build(1)._store().baseline().commit
    assert command(pair.build(0), "approve", questions[0], "--writers-paused")["status"] == "error"
    result = command(pair.build(0), "approve", ready, "--writers-paused")
    assert result["status"] == "completed", result
    assert pair.build(0)._store().fetch() == result["commit"]
    assert pair.build(1)._store().baseline().commit != result["commit"]
    assert tree(pair.build(1).root) == sibling
    assert pair.build(1).state.read()["pending"]["status"] == "pending"
    assert len(pair.models[1].calls) == 2
