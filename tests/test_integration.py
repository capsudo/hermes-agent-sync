"""Synthetic host/context and model responses, real disposable Git and profile IO."""

import json
from types import SimpleNamespace

import pytest

from hermes_agent_sync.git_store import GitStore


class ArtificialLLM:
    def __init__(self):
        self.calls = []
        self.ask = False

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        data = json.loads(kwargs["messages"][1]["content"])
        data = data.get("original_request", data)
        # The review payload itself declares request_id and changed files.
        return SimpleNamespace(
            text=json.dumps(
                {
                    "request_id": data["request_id"],
                    "decisions": [
                        {
                            "path": item["path"],
                            "action": "ask" if self.ask else "accept",
                            "text": None,
                            "mode": None,
                            "question": "Keep this change?" if self.ask else "",
                            "reason": "Synthetic fixture review.",
                        }
                        for item in data["files"]
                        if item["path"] in data["changed_paths"]
                    ],
                }
            )
        )


@pytest.fixture
def service(tmp_path, git_repositories, git_run):
    from hermes_agent_sync.integration import SyncService

    left = git_repositories["left"]
    (left / "sync.yaml").write_text("version: 1\nskip-symlinks: true\ninclude: [SOUL.md]\n")
    (left / "SOUL.md").write_bytes(b"remote")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Synthetic sync input")
    git_run(left, "push", "origin", "master")
    home = tmp_path / "profile"
    home.mkdir()
    llm = ArtificialLLM()
    ctx = SimpleNamespace(llm=llm)

    def factory(path, url, branch):
        return GitStore(path, url, branch, allow_file=True)

    def build(principal="fixture-user"):
        ident = SimpleNamespace(profile_home=home, principal=principal, key=principal)
        return SyncService(
            ctx,
            home,
            str(git_repositories["remote"]),
            "master",
            identity_provider=lambda **kw: ident,
            store_factory=factory,
        )

    return build, home, llm, left


def tool(service, **args):
    return json.loads(service.tool(args))


def test_setup_is_durable_without_model_or_profile_writes(service):
    build, home, llm, left = service
    one = tool(build(), action="check")
    assert one["status"] == "setup-required"
    assert not llm.calls
    assert not (home / "SOUL.md").exists()
    two = tool(build(), action="status")
    assert two["pending_id"] == one["pending_id"]
    assert tool(build(), action="approve", pending_id=one["pending_id"])["status"] == "error"


def test_manual_setup_review_approve_download_and_noop(service):
    build, home, llm, left = service
    pending = tool(build(), action="check")["pending_id"]
    ready = json.loads(build().command("setup " + pending))
    assert ready["status"] == "ready", ready
    assert len(llm.calls) == 1
    assert not (home / "SOUL.md").exists()
    assert json.loads(build().command("approve " + pending))["status"] == "error"
    result = json.loads(build().command("approve " + pending + " --writers-paused"))
    assert result["status"] == "completed", result
    assert (home / "SOUL.md").read_bytes() == b"remote"
    assert tool(build(), action="check")["status"] == "no-op"
    assert len(llm.calls) == 1


def test_questions_restart_answer_no_implicit_approval(service):
    build, home, llm, left = service
    pending = tool(build(), action="check")["pending_id"]
    llm.ask = True
    result = json.loads(build().command("setup " + pending))
    assert result["status"] == "pending", result
    assert tool(build(), action="check")["pending_id"] == pending
    assert len(llm.calls) == 1
    llm.ask = False
    result = json.loads(build().command("answer " + pending + " Keep remote"))
    assert result["status"] == "ready", result
    assert not (home / "SOUL.md").exists()
    assert len(llm.calls) == 2
    assert "user_clarifications" in llm.calls[-1]["messages"][1]["content"]


def test_stale_answer_blocks_model_and_apply(service):
    build, home, llm, left = service
    pending = tool(build(), action="check")["pending_id"]
    llm.ask = True
    assert json.loads(build().command("setup " + pending))["status"] == "pending"
    (home / "SOUL.md").write_bytes(b"later user edit")
    result = json.loads(build().command("answer " + pending + " Use remote"))
    assert result["status"] == "stale", result
    assert len(llm.calls) == 1
    assert (home / "SOUL.md").read_bytes() == b"later user edit"


def test_cross_principal_cannot_resume_or_inspect_pending(service):
    build, home, llm, left = service
    pending = tool(build(), action="check")["pending_id"]
    assert tool(build("intruder"), action="status")["status"] == "error"
    assert json.loads(build("intruder").command("setup " + pending))["status"] == "error"
    assert not llm.calls


def setup_ready(build):
    pending = tool(build(), action="check")["pending_id"]
    ready = json.loads(build().command("setup " + pending))
    assert ready["status"] == "ready", ready
    return pending, ready


def test_whole_file_deletion_requires_direct_command(service, git_repositories, git_run):
    build, home, llm, left = service
    pending, ready = setup_ready(build)
    assert (
        json.loads(build().command("approve " + pending + " --writers-paused"))["status"]
        == "completed"
    )
    (left / "SOUL.md").unlink()
    git_run(left, "add", "SOUL.md")
    git_run(left, "commit", "-m", "Synthetic deletion")
    git_run(left, "push", "origin", "master")
    waiting = tool(build(), action="check")
    pid = waiting["pending_id"]
    assert waiting["status"] == "pending"
    assert json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "error"
    assert json.loads(build().command("answer " + pid + " delete it"))["status"] == "pending"
    confirmed = json.loads(build().command("delete " + pid + " SOUL.md"))
    assert confirmed["status"] == "ready", confirmed
    result = json.loads(build().command("approve " + pid + " --writers-paused"))
    assert result["status"] == "completed", result
    assert not (home / "SOUL.md").exists()


def test_recovery_in_chat_continues_saved_transaction(service, monkeypatch):
    from hermes_agent_sync.safe_io import JournalStore

    build, home, llm, left = service
    pid, ready = setup_ready(build)
    original = JournalStore.clear
    failed = []

    def crash(store):
        if store.path.name == "execution" and not failed:
            failed.append(True)
            raise RuntimeError("private synthetic crash")
        return original(store)

    monkeypatch.setattr(JournalStore, "clear", crash)
    assert json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "error"
    (home / "SOUL.md").write_bytes(b"post-sync edit")
    assert tool(build(), action="check")["status"] == "recovery-required"
    result = json.loads(build().command("recover " + pid + " continue --writers-paused"))
    assert result["status"] == "completed", result
    assert (home / "SOUL.md").read_bytes() == b"post-sync edit"
    assert tool(build(), action="status")["status"] == "idle"


def test_scope_and_review_does_not_leak_backend_errors(service, monkeypatch):
    build, home, llm, left = service
    pid = tool(build(), action="check")["pending_id"]

    def fail(**kw):
        raise RuntimeError("SECRET PRIVATE backend token")

    monkeypatch.setattr(llm, "complete", fail)
    result = json.loads(build().command("setup " + pid))
    assert result["status"] == "error"
    assert "SECRET" not in json.dumps(result)
    assert tool(build(), action="status")["status"] == "reviewing"
    assert not (home / "SOUL.md").exists()


def test_ready_displays_exact_reviewed_result(service):
    build, home, llm, left = service
    pid, ready = setup_ready(build)
    assert ready["results"] == [
        {"path": "SOUL.md", "mode": 0o100644, "text": "remote", "delete": False}
    ]


def test_retry_after_failed_review_resumes_without_setup_again(service, monkeypatch):
    build, home, llm, left = service
    pid = tool(build(), action="check")["pending_id"]
    original = llm.complete
    with monkeypatch.context() as p:
        p.setattr(llm, "complete", lambda **kw: SimpleNamespace(text="invalid"))
        assert json.loads(build().command("setup " + pid))["status"] == "error"
    assert llm.complete == original
    assert json.loads(build().command("resume " + pid))["status"] == "ready"


def test_rejects_extra_command_arguments_and_missing_ids(service):
    build, home, llm, left = service
    pid = tool(build(), action="check")["pending_id"]
    for text in [
        "setup",
        "setup " + pid + " extra",
        "cancel",
        "approve " + pid + " --writers-paused extra",
        "recover " + pid + " continue",
        "delete " + pid,
    ]:
        assert json.loads(build().command(text))["status"] == "error", text
    assert not (home / "SOUL.md").exists()


def test_changed_remote_invalidates_approval_without_writes(service, git_run):
    build, home, llm, left = service
    pid, ready = setup_ready(build)
    (left / "SOUL.md").write_bytes(b"new remote")
    git_run(left, "add", "SOUL.md")
    git_run(left, "commit", "-m", "Concurrent remote update")
    git_run(left, "push", "origin", "master")
    result = json.loads(build().command("approve " + pid + " --writers-paused"))
    assert result["status"] == "stale", result
    assert not (home / "SOUL.md").exists()
    assert len(llm.calls) == 1


def test_oversized_result_is_not_approvable_without_display(service, git_run):
    build, home, llm, left = service
    (left / "SOUL.md").write_bytes(b"remote" * 8200)
    git_run(left, "add", "SOUL.md")
    git_run(left, "commit", "-m", "Large synthetic input")
    git_run(left, "push", "origin", "master")
    pid = tool(build(), action="check")["pending_id"]
    result = json.loads(build().command("setup " + pid))
    assert result["status"] == "display-blocked"
    assert json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "error"
    assert tool(build(), action="status")["status"] == "display-blocked"


def test_noop_does_not_even_construct_host_llm(service):
    build, home, llm, left = service
    pid, ready = setup_ready(build)
    assert (
        json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "completed"
    )
    s = build()

    class NoLLM:
        @property
        def llm(self):
            raise AssertionError("Noop must not initialize host model")

    s.context = NoLLM()
    assert tool(s, action="check")["status"] == "no-op"


def test_successful_apply_with_failed_state_clear_does_not_reapply(service, monkeypatch):
    from hermes_agent_sync.integration import SyncService

    build, home, llm, left = service
    pid, ready = setup_ready(build)
    original = SyncService._save

    def fail_clear(s, state):
        if state["pending"] is None:
            raise OSError("private final state error")
        return original(s, state)

    with monkeypatch.context() as p:
        p.setattr(SyncService, "_save", fail_clear)
        assert (
            json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "error"
        )
    (home / "SOUL.md").write_bytes(b"later change")
    result = tool(build(), action="check")
    assert result["status"] == "completed", result
    assert (home / "SOUL.md").read_bytes() == b"later change"


def test_directory_bridge_loads_real_service_without_installed_package(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    probe = r"""
import importlib.util,sys
root=sys.argv[1]
from types import ModuleType
poison=ModuleType('hermes_agent_sync');poison.__path__=[]
sys.modules['hermes_agent_sync']=poison
spec=importlib.util.spec_from_file_location('hermes_test_directory',root+'/__init__.py',submodule_search_locations=[root])
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
class Context:
    def register_hook(self,*args,**kw): pass
    def register_tool(self,**kw): self.tool=kw
    def register_command(self,*args,**kw): pass
ctx=Context();module.register(ctx)
from importlib import import_module
service=import_module(ctx.tool['handler'].__module__.rsplit('.',1)[0]+'.integration')
assert hasattr(service,'SyncService')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(root)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("content", ["é" * 9000, "🙂" * 4800], ids=["unicode", "surrogate-pair"])
def test_rendered_response_must_fit_before_ready_is_saved(service, git_run, content):
    build, home, llm, left = service
    (left / "SOUL.md").write_text(content)
    git_run(left, "add", "SOUL.md")
    git_run(left, "commit", "-m", "Escaped display bound")
    git_run(left, "push", "origin", "master")
    pid = tool(build(), action="check")["pending_id"]
    ready = json.loads(build().command("setup " + pid))
    assert ready["status"] == "display-blocked", ready
    assert build().state.read()["pending"]["status"] == "display-blocked"
    assert tool(build(), action="status")["status"] == "display-blocked"
    assert json.loads(build().command("approve " + pid + " --writers-paused"))["status"] == "error"
    assert not (home / "SOUL.md").exists()


def test_interrupted_noop_has_recoverable_execution_identity(service, monkeypatch):
    from hermes_agent_sync.safe_io import JournalStore

    build, home, llm, left = service
    (home / "SOUL.md").write_bytes(b"remote")
    pid = tool(build(), action="check")["pending_id"]
    original = JournalStore.clear

    def crash(store):
        if store.path.name == "execution":
            raise OSError("synthetic no-op interruption")
        return original(store)

    with monkeypatch.context() as p:
        p.setattr(JournalStore, "clear", crash)
        assert json.loads(build().command("setup " + pid))["status"] == "error"
    assert tool(build(), action="check")["status"] == "recovery-required"
    result = json.loads(build().command("recover " + pid + " continue --writers-paused"))
    assert result["status"] == "completed", result
    assert build().journal.read() is None
    assert tool(build(), action="status")["status"] == "idle"
    assert (home / "SOUL.md").read_bytes() == b"remote"
    assert not llm.calls


def test_direct_answers_require_exact_pending_id(service):
    build, home, llm, left = service
    first = tool(build(), action="check")["pending_id"]
    llm.ask = True
    assert json.loads(build().command("setup " + first))["status"] == "pending"
    assert tool(build(), action="cancel", pending_id=first)["status"] == "cancelled"
    second = tool(build(), action="check")["pending_id"]
    assert second != first
    llm.ask = False
    calls = len(llm.calls)
    for args in ({}, {"pending_id": None}, {"pending_id": ""}, {"pending_id": first}):
        pid = args.get("pending_id")
        words = "answer " + (pid if type(pid) is str else "") + " Keep the previous change"
        result = json.loads(build().command(words))
        assert result["status"] == "error", result
        assert len(llm.calls) == calls
    assert tool(build(), action="status")["status"] == "pending"
    assert (
        json.loads(build().command("answer " + second + " Keep this change"))["status"] == "ready"
    )


@pytest.mark.parametrize("noop", [False, True], ids=["apply", "first-noop"])
def test_first_completion_save_failure_retains_recovery_evidence(service, monkeypatch, noop):
    from hermes_agent_sync.integration import SyncService

    build, home, llm, left = service
    if noop:
        (home / "SOUL.md").write_bytes(b"remote")
        pid = tool(build(), action="check")["pending_id"]
        command = "setup " + pid
    else:
        pid, _ = setup_ready(build)
        command = "approve " + pid + " --writers-paused"
    original = SyncService._save

    def fail_completed(s, state):
        if state["pending"] and state["pending"]["status"] == "completed":
            raise OSError("Synthetic first completion save failure")
        return original(s, state)

    with monkeypatch.context() as p:
        p.setattr(SyncService, "_save", fail_completed)
        assert json.loads(build().command(command))["status"] == "error"
    assert build().journal.read() is not None
    assert tool(build(), action="check")["status"] == "recovery-required"
    (home / "SOUL.md").write_bytes(b"later user edit")
    result = json.loads(build().command("recover " + pid + " continue --writers-paused"))
    assert result["status"] == "completed", result
    assert (home / "SOUL.md").read_bytes() == b"later user edit"
    assert build().journal.read() is None
    assert tool(build(), action="status")["status"] == "idle"


def test_tool_cancel_requires_exact_pending_id(service):
    build, home, llm, left = service
    first = tool(build(), action="check")["pending_id"]
    assert tool(build(), action="cancel", pending_id=first)["status"] == "cancelled"
    second = tool(build(), action="check")["pending_id"]
    for args in ({}, {"pending_id": None}, {"pending_id": ""}, {"pending_id": first}):
        assert tool(build(), action="cancel", **args)["status"] == "error"
    assert tool(build(), action="status")["pending_id"] == second


def test_manual_question_guidance_preserves_same_chat_and_fails_closed(service):
    build, home, llm, _ = service
    pending_id = tool(build(), action="check")["pending_id"]
    llm.ask = True
    result = json.loads(build().command("setup " + pending_id))
    assert result["status"] == "pending"
    guidance = result["next"]
    assert "same local conversation" in guidance
    assert "original reply" in guidance
    assert "without supplying answer text" in guidance
    assert "does not approve" in guidance
    assert not (home / "SOUL.md").exists()


def test_scheduled_question_guidance_separates_clarification_from_approval(service):
    build, home, llm, _ = service
    svc = build()
    pending_id = tool(svc, action="check")["pending_id"]
    llm.ask = True
    assert json.loads(svc.command("setup " + pending_id))["status"] == "pending"
    with svc.state.locked():
        state = svc._load()
        state["pending"]["scheduled_settings"] = {"memory-guard-enabled": False}
        state["pending"]["delivery"] = "delivered"
        svc._save(state)
    result = tool(svc, action="status")
    assert result["status"] == "pending"
    assert "Bot Chat" in result["next"]
    assert f"/profile-sync answer {pending_id} {result['revision']} TEXT" in result["next"]
    assert "does not approve file writes or deletions" in result["next"]
    assert "plain-text reply continuation remains blocked" in result["next"]
    assert "explicitly approve" in result["next"]
    assert not (home / "SOUL.md").exists()


def test_direct_answer_requires_unchanged_pending_question_during_review(service):
    """A reviewed result cannot be published for a replaced question."""
    build, home, llm, _ = service
    svc = build()
    pid = tool(svc, action="check")["pending_id"]
    llm.ask = True
    assert json.loads(svc.command("setup " + pid))["status"] == "pending"
    llm.ask = False
    complete = llm.complete

    def replace_question(**kwargs):
        response = complete(**kwargs)
        state = svc._load()
        state["pending"]["review"]["outcomes"][0]["question"] = "A different question?"
        svc._save(state)
        return response

    llm.complete = replace_question
    result = json.loads(svc.command("answer " + pid + " Keep remote"))
    assert result["status"] == "error", result
    state = svc.state.read()["pending"]
    assert state["status"] != "ready"
    assert state["review"]["outcomes"][0]["question"] == "A different question?"
    assert not (home / "SOUL.md").exists()


def test_answer_discards_review_if_profile_changes_during_wait(service):
    build, home, llm, _ = service
    svc = build()
    pid = tool(svc, action="check")["pending_id"]
    llm.ask = True
    assert json.loads(svc.command("setup " + pid))["status"] == "pending"
    llm.ask = False
    complete = llm.complete

    def change_profile(**kwargs):
        response = complete(**kwargs)
        (home / "SOUL.md").write_bytes(b"user edit during review")
        return response

    llm.complete = change_profile
    result = json.loads(svc.command("answer " + pid + " Keep remote"))
    assert result["status"] == "error", result
    assert svc.state.read()["pending"]["status"] != "ready"
    assert (home / "SOUL.md").read_bytes() == b"user edit during review"


def test_reviewing_an_answer_cannot_be_resumed_as_new_authority(service):
    build, home, llm, _ = service
    svc = build()
    pid = tool(svc, action="check")["pending_id"]
    llm.ask = True
    assert json.loads(svc.command("setup " + pid))["status"] == "pending"
    complete = llm.complete

    def replace_question(**kwargs):
        response = complete(**kwargs)
        state = svc._load()
        state["pending"]["review"]["outcomes"][0]["question"] = "A different question?"
        svc._save(state)
        return response

    llm.complete = replace_question
    assert json.loads(svc.command("answer " + pid + " Keep remote"))["status"] == "error"
    assert svc.state.read()["pending"]["status"] == "reviewing"
    calls = len(llm.calls)
    llm.complete = complete
    result = json.loads(svc.command("resume " + pid))
    assert result["status"] == "error", result
    assert len(llm.calls) == calls
    assert (
        svc.state.read()["pending"]["review"]["outcomes"][0]["question"] == "A different question?"
    )
    assert not (home / "SOUL.md").exists()


@pytest.mark.parametrize("surface", ["tool", "command"])
@pytest.mark.parametrize("change", ["revoked", "principal", "profile", "destination"])
@pytest.mark.parametrize("boundary", ["after-load", "after-render"])
def test_status_revalidates_identity_at_read_and_response_boundaries(
    service, monkeypatch, surface, change, boundary
):
    """A delayed read or presentation must not return a stale private preview."""
    build, home, _, _ = service
    svc = build()
    initial = tool(svc, action="check")
    assert initial["status"] == "setup-required"
    assert "remote" in json.dumps(initial)
    identity = SimpleNamespace(profile_home=home, principal="fixture-user", platform="cli")
    state = SimpleNamespace(identity=identity, enabled=True, url=svc.repo_url)

    def provider(**kwargs):
        if not state.enabled:
            raise RuntimeError("revoked")
        return state.identity

    svc.identity_provider = provider
    svc.context.get_config = lambda key, default=None: {
        "data-repo-url": state.url,
        "data-repo-branch": svc.branch,
    }.get(key, default)
    calls = []
    name = "_load" if boundary == "after-load" else "_status"
    original = getattr(svc, name)

    def delayed(*args):
        result = original(*args)
        calls.append(name)
        if change == "revoked":
            state.enabled = False
        elif change == "principal":
            state.identity = SimpleNamespace(profile_home=home, principal="other", platform="cli")
        elif change == "profile":
            state.identity = SimpleNamespace(
                profile_home=home / "other", principal="fixture-user", platform="cli"
            )
        else:
            state.url = "different-destination"
        return result

    # Both routes must work before injecting a delay, with the private preview present.
    positive = (
        tool(svc, action="status") if surface == "tool" else json.loads(svc.command("status"))
    )
    assert positive["status"] == "setup-required"
    assert "remote" in json.dumps(positive)
    monkeypatch.setattr(svc, name, delayed)
    result = tool(svc, action="status") if surface == "tool" else json.loads(svc.command("status"))
    assert calls == [name]
    assert result["status"] == "error", result
    assert "remote" not in json.dumps(result)


def test_manual_model_review_does_not_retry_after_identity_is_revoked(service):
    build, home, llm, _ = service
    initial = json.loads(build().tool({"action": "check"}))["pending_id"]
    assert json.loads(build().command("setup " + initial))["status"] == "ready"
    assert (
        json.loads(build().command("approve " + initial + " --writers-paused"))["status"]
        == "completed"
    )
    (home / "SOUL.md").write_bytes(b"changed")
    svc = build()
    original_identity = svc.identity_provider
    live = True
    calls = []

    def identity(**kwargs):
        if not live:
            raise ValueError("identity revoked")
        return original_identity(**kwargs)

    def revoked_attempt(**kwargs):
        nonlocal live
        calls.append(1)
        live = False
        return SimpleNamespace(text="not valid JSON")

    svc.identity_provider = identity
    llm.complete = revoked_attempt
    result = json.loads(svc.tool({"action": "check"}))
    assert result["status"] == "error"
    assert calls == [1]
