"""Manual skill policy at the real execution boundary, with disposable native/Git state."""

import json
import sys
from types import SimpleNamespace

import pytest
from test_integration import ArtificialLLM

from hermes_agent_sync import native_host
from hermes_agent_sync.git_store import GitStore
from hermes_agent_sync.integration import SyncService


@pytest.fixture
def manual_skill_sync(tmp_path, git_repositories, git_run, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    left = git_repositories["left"]
    (left / "sync.yaml").write_text(
        "version: 1\nskip-symlinks: true\ninclude: [SOUL.md, skills/**]\n"
    )
    skill = left / "skills/example/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"remote skill\n")
    git_run(left, "add", ".")
    git_run(left, "commit", "-m", "Synthetic skill")
    git_run(left, "push", "origin", "master")
    (home / "SOUL.md").write_bytes(b"local change to publish\n")

    config = {"skills": {"write_approval": False}}
    env = {
        "HERMES_SESSION_PLATFORM": "cli",
        "HERMES_SESSION_SOURCE": "cli",
        "HERMES_SESSION_ID": "human-session",
    }
    modules = {
        "hermes_constants": SimpleNamespace(get_hermes_home=lambda: home),
        "gateway.session_context": SimpleNamespace(
            get_session_env=lambda key, default="": env.get(key, default)
        ),
        "agent.delegation_context": SimpleNamespace(
            is_delegated_child_process_context=lambda: False
        ),
        "agent.session_source": SimpleNamespace(session_source_for=lambda platform: "cli"),
        "hermes_cli.config": SimpleNamespace(load_config_readonly=lambda: config),
        "tools.write_approval": SimpleNamespace(
            SKILLS="skills",
            CONFIG_KEY="write_approval",
            write_approval_enabled=lambda subsystem: config[subsystem]["write_approval"],
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    ctx = SimpleNamespace(llm=ArtificialLLM())
    svc = SyncService(
        ctx,
        home,
        str(git_repositories["remote"]),
        "master",
        identity_provider=native_host.current_identity,
        store_factory=lambda path, url, branch: GitStore(path, url, branch, allow_file=True),
    )
    checked = json.loads(svc.tool({"action": "check"}))
    assert checked["status"] == "setup-required", checked
    pid = checked["pending_id"]
    ready = json.loads(svc.command("setup " + pid))
    assert ready["status"] == "ready", ready
    assert not (home / "skills/example/SKILL.md").exists()
    return svc, home, config, pid


def test_manual_skill_policy_revoked_while_executor_waits_blocks_write_and_push(
    manual_skill_sync, git_repositories, git_run, monkeypatch
):
    svc, home, config, pid = manual_skill_sync
    remote = git_repositories["remote"]
    remote_before = git_run(remote, "rev-parse", "refs/heads/master")
    calls = []
    prepare = GitStore.prepare_commit
    publish = GitStore.publish

    def revoke_after_prepare(self, *args, **kwargs):
        result = prepare(self, *args, **kwargs)
        calls.append("prepared")
        config["skills"]["write_approval"] = True
        return result

    def record_publish(self, *args, **kwargs):
        calls.append("publish")
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "prepare_commit", revoke_after_prepare)
    monkeypatch.setattr(GitStore, "publish", record_publish)
    result = json.loads(svc.command("approve " + pid + " --writers-paused"))
    assert result["status"] == "error", result
    assert calls == ["prepared"]
    assert not (home / "skills/example/SKILL.md").exists()
    assert (home / "SOUL.md").read_bytes() == b"local change to publish\n"
    assert git_run(remote, "rev-parse", "refs/heads/master") == remote_before
    assert svc.journal.read()["stage"] == "prepared"


def test_manual_skill_policy_unrevoked_allows_write_and_push(
    manual_skill_sync, git_repositories, git_run, monkeypatch
):
    svc, home, config, pid = manual_skill_sync
    remote = git_repositories["remote"]
    remote_before = git_run(remote, "rev-parse", "refs/heads/master")
    calls = []
    publish = GitStore.publish

    def record_publish(self, *args, **kwargs):
        calls.append("publish")
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "publish", record_publish)
    result = json.loads(svc.command("approve " + pid + " --writers-paused"))
    assert result["status"] == "completed", result
    assert calls == ["publish"]
    assert (home / "skills/example/SKILL.md").read_bytes() == b"remote skill\n"
    assert git_run(remote, "rev-parse", "refs/heads/master") != remote_before
    assert git_run(remote, "show", "master:SOUL.md") == "local change to publish"
    assert svc.journal.read() is None


def test_skill_recovery_rechecks_policy_after_publication_check(
    manual_skill_sync, git_repositories, git_run, monkeypatch
):
    svc, home, config, pid = manual_skill_sync
    remote = git_repositories["remote"]
    remote_before = git_run(remote, "rev-parse", "refs/heads/master")
    prepare = GitStore.prepare_commit

    def revoke_after_prepare(self, *args, **kwargs):
        result = prepare(self, *args, **kwargs)
        config["skills"]["write_approval"] = True
        return result

    monkeypatch.setattr(GitStore, "prepare_commit", revoke_after_prepare)
    assert json.loads(svc.command("approve " + pid + " --writers-paused"))["status"] == "error"
    assert svc.journal.read()["stage"] == "prepared"
    status = json.loads(svc.tool({"action": "check"}))
    assert status["status"] == "recovery-required"
    assert "/profile-sync recover" in status["next"]
    assert "policies still apply" in status["next"]
    monkeypatch.setattr(GitStore, "prepare_commit", prepare)
    config["skills"]["write_approval"] = False
    checks = []
    published = GitStore.is_published
    publish = GitStore.publish

    def revoke_during_recovery(self, *args, **kwargs):
        checks.append("publication-check")
        config["skills"]["write_approval"] = True
        return published(self, *args, **kwargs)

    def record_publish(self, *args, **kwargs):
        checks.append("publish")
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(GitStore, "is_published", revoke_during_recovery)
    monkeypatch.setattr(GitStore, "publish", record_publish)
    result = json.loads(svc.command("recover " + pid + " continue --writers-paused"))
    assert result["status"] == "error", result
    assert "publish" not in checks
    assert not (home / "skills/example/SKILL.md").exists()
    assert git_run(remote, "rev-parse", "refs/heads/master") == remote_before
    assert svc.journal.read()["stage"] == "prepared"


def test_manual_skill_recovery_continues_when_current_policy_allows(manual_skill_sync, monkeypatch):
    svc, home, config, pid = manual_skill_sync
    prepare = GitStore.prepare_commit

    def revoke_after_prepare(self, *args, **kwargs):
        result = prepare(self, *args, **kwargs)
        config["skills"]["write_approval"] = True
        return result

    monkeypatch.setattr(GitStore, "prepare_commit", revoke_after_prepare)
    assert json.loads(svc.command("approve " + pid + " --writers-paused"))["status"] == "error"
    assert svc.journal.read()["stage"] == "prepared"
    monkeypatch.setattr(GitStore, "prepare_commit", prepare)
    config["skills"]["write_approval"] = False
    result = json.loads(svc.command("recover " + pid + " continue --writers-paused"))
    assert result["status"] == "completed", result
    assert (home / "skills/example/SKILL.md").read_bytes() == b"remote skill\n"
    assert svc.journal.read() is None
