"""Focused acceptance-runner boundaries; no Hermes or network needed."""

import importlib.util
import os
from pathlib import Path
from unittest.mock import patch


def helper():
    path = Path(__file__).resolve().parents[1] / "scripts/check-plugin-install.py"
    assert path.exists(), "native installation acceptance helper is missing"
    spec = importlib.util.spec_from_file_location("check_plugin_install", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_profile_environment_does_not_inherit_authority(tmp_path):
    module = helper()
    with patch.dict(
        os.environ,
        {
            "OPENAI_API_KEY": "secret",
            "GH_TOKEN": "secret",
            "PYTHONPATH": "/foreign",
            "HERMES_PROFILE": "live",
            "HERMES_HOME": "/live",
            "HTTPS_PROXY": "http://proxy",
        },
    ):
        env = module.profile_environment(tmp_path / "a", tmp_path / "runtime")
    assert env["HERMES_HOME"] == str(tmp_path / "a/profile")
    assert env["HOME"] == str(tmp_path / "a/user-home")
    assert env["HERMES_RUNTIME_DIR"] == str(tmp_path / "runtime/home/tools")
    assert env["UV_CACHE_DIR"] == str(tmp_path / "runtime/uv-cache")
    assert env["PYTHONPATH"] == str(tmp_path / "runtime/source")
    assert env["PYTHONNOUSERSITE"] == "1"
    for name in ("OPENAI_API_KEY", "GH_TOKEN", "HERMES_PROFILE", "HTTPS_PROXY"):
        assert name not in env
    assert not any("GRANT" in key or "BYPASS" in key for key in env)


def test_cli_zero_is_not_enabled_proof():
    module = helper()
    validate = getattr(module, "require_enabled", None)
    assert callable(validate), "strict readback validator is missing"
    import pytest

    for rows in (
        [],
        [{"name": "other", "status": "enabled"}],
        [{"name": "profile-sync", "status": "not enabled"}],
        [{"name": "profile-sync", "status": True}],
        [{"name": "profile-sync", "status": "enabled"}] * 2,
    ):
        with pytest.raises(ValueError, match="enabled"):
            validate(0, rows)
    with pytest.raises(ValueError, match="enabled"):
        validate(1, [{"name": "profile-sync", "status": "enabled"}])
    record = {"name": "profile-sync", "status": "enabled"}
    assert validate(0, [record]) == record


def test_pm_workspace_package_requires_selected_generation_and_exact_hash(tmp_path):
    module = helper()
    validate = getattr(module, "require_package_origin", None)
    assert callable(validate), "PM immutable workspace origin validator is missing"
    import hashlib

    import pytest

    selected = tmp_path / "generation/venv/bin/python"
    package = tmp_path / "generation/workspace/plugin-sources/p/src/hermes_agent_sync/plugin.py"
    package.parent.mkdir(parents=True)
    package.write_text("expected plugin")
    expected = hashlib.sha256(package.read_bytes()).hexdigest()
    assert validate(package, selected, expected) == package
    foreign = tmp_path / "foreign/plugin.py"
    foreign.parent.mkdir()
    foreign.write_bytes(package.read_bytes())
    with pytest.raises(ValueError, match="origin"):
        validate(foreign, selected, expected)
    package.write_text("changed plugin")
    with pytest.raises(ValueError, match="hash"):
        validate(package, selected, expected)
