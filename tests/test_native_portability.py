"""Portable discovery must never depend on a gateway host installation."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def helper():
    p = Path(__file__).with_name("native_runtime.py")
    assert p.is_file(), "shared native runtime discovery is missing"
    spec = importlib.util.spec_from_file_location("native_runtime", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_runtime_and_interpreter_survive_foreign_home(tmp_path, monkeypatch):
    runtime = tmp_path / "public-source"
    (runtime / "hermes_cli").mkdir(parents=True)
    (runtime / "hermes_cli/plugins.py").touch()
    (runtime / "hermes_constants.py").touch()
    monkeypatch.setenv("HERMES_TEST_RUNTIME", str(runtime))
    monkeypatch.setenv("HERMES_TEST_PYTHON", sys.executable)
    api = helper()
    assert api.runtime_source() == runtime
    assert Path(api.runtime_python()).absolute() == Path(sys.executable).absolute()


def test_missing_runtime_fails_before_any_probe(tmp_path):
    runner = Path(__file__).resolve().parents[1] / "scripts/run-native-tests.py"
    assert runner.is_file(), "native runner fail-fast entry point is missing"
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "HERMES_TEST_RUNTIME": str(tmp_path / "missing"),
        "HERMES_TEST_PYTHON": sys.executable,
    }
    result = subprocess.run([sys.executable, str(runner)], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "HERMES_TEST_RUNTIME" in result.stderr
    assert "setup-hermes-tests.py" in result.stderr
    assert "Traceback" not in result.stderr


def test_source_stamp_uses_selected_public_git_checkout(tmp_path, monkeypatch):
    api = helper()
    source = tmp_path / "source"
    (source / "hermes_cli").mkdir(parents=True)
    (source / "hermes_cli/plugins.py").touch()
    (source / "hermes_constants.py").touch()
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    subprocess.run(["git", "init", str(source)], env=env, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=f@invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-m",
            "Fixture",
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "unrelated-invalid-git-dir"))
    stamp = api.runtime_stamp(source)
    assert stamp["source"] == str(source)
    assert stamp["kind"] == "public-source-git"
    assert len(stamp["commit"]) == 40


def test_scheduled_environment_retains_explicit_runtime_not_credentials(tmp_path, monkeypatch):
    import runpy

    runtime = tmp_path / "source"
    (runtime / "hermes_cli").mkdir(parents=True)
    (runtime / "hermes_cli/plugins.py").touch()
    (runtime / "hermes_constants.py").touch()
    monkeypatch.setenv("HERMES_TEST_RUNTIME", str(runtime))
    monkeypatch.setenv("HERMES_TEST_PYTHON", sys.executable)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-credential")
    module = runpy.run_path(str(Path(__file__).with_name("native_scheduled_probe.py")))
    # The helper deliberately clears the environment and blocks sockets. Restore both.
    import socket
    from unittest.mock import patch

    with (
        patch.dict(os.environ, dict(os.environ), clear=True),
        patch.object(socket.socket, "connect"),
        patch.object(socket.socket, "connect_ex"),
        patch.object(socket, "create_connection"),
    ):
        module["isolated_environment"](tmp_path / "profile", tmp_path)
        assert os.environ.get("HERMES_TEST_RUNTIME") == str(runtime)
        assert os.environ.get("HERMES_TEST_PYTHON") == sys.executable
        assert "OPENAI_API_KEY" not in os.environ


def test_discovery_uses_setup_receipt_without_assuming_venv_layout(tmp_path, monkeypatch):
    import json

    api = helper()
    source = tmp_path / "source"
    (source / "hermes_cli").mkdir(parents=True)
    (source / "hermes_cli/plugins.py").touch()
    (source / "hermes_constants.py").touch()
    (tmp_path / "receipt.json").write_text(
        json.dumps({"source": str(source), "test_python": sys.executable})
    )
    monkeypatch.setenv("HERMES_TEST_RUNTIME", str(source))
    monkeypatch.delenv("HERMES_TEST_PYTHON", raising=False)
    assert api.runtime_python() == sys.executable


def test_explicit_missing_interpreter_never_falls_back(tmp_path, monkeypatch):
    import pytest

    api = helper()
    monkeypatch.setenv("HERMES_TEST_PYTHON", str(tmp_path / "missing-python"))
    with pytest.raises(RuntimeError, match="HERMES_TEST_PYTHON"):
        api.runtime_python()


def test_runner_accepts_explicit_plugin_dependency_layer(tmp_path):
    runner = Path(__file__).resolve().parents[1] / "scripts/run-native-tests.py"
    result = subprocess.run([sys.executable, str(runner), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--deps" in result.stdout
