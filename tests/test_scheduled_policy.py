"""Scheduled plugin policy checks use fake Hermes config, never a live profile."""

import importlib
import sys
from types import ModuleType

import pytest


@pytest.fixture
def fake_config(monkeypatch):
    package = ModuleType("hermes_cli")
    package.__path__ = []
    config_module = ModuleType("hermes_cli.config")
    state = {"value": {"plugins": {"enabled": ["profile-sync"], "disabled": []}}}
    config_module.load_config_readonly = lambda: state["value"]
    monkeypatch.setitem(sys.modules, "hermes_cli", package)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", config_module)
    return state


def policy():
    try:
        return importlib.import_module("hermes_agent_sync.scheduled_policy")
    except ModuleNotFoundError as exc:
        if exc.name != "hermes_agent_sync.scheduled_policy":
            raise
        raise AssertionError("scheduled plugin policy not implemented") from exc


def test_disable_after_first_check_is_detected(fake_config):
    require = policy().require_scheduled_plugin_enabled
    require()
    fake_config["value"]["plugins"]["disabled"].append("profile-sync")
    with pytest.raises(ValueError):
        require()


@pytest.mark.parametrize(
    "config",
    [
        None,
        [],
        {},
        {"plugins": None},
        {"plugins": {}},
        {"plugins": {"enabled": "profile-sync"}},
        {"plugins": {"enabled": ["profile-sync", 1]}},
        {"plugins": {"enabled": ["profile-sync"], "disabled": None}},
        {"plugins": {"enabled": ["profile-sync"], "disabled": [1]}},
    ],
)
def test_invalid_config_fails_closed(fake_config, config):
    fake_config["value"] = config
    with pytest.raises(ValueError):
        policy().require_scheduled_plugin_enabled()


def test_loader_failure_fails_closed_without_leaking_detail(fake_config, monkeypatch):
    def fail():
        raise RuntimeError("sensitive native config error")

    monkeypatch.setattr(sys.modules["hermes_cli.config"], "load_config_readonly", fail)
    with pytest.raises(ValueError) as error:
        policy().require_scheduled_plugin_enabled()
    assert "sensitive" not in str(error.value)


def test_missing_native_module_fails_closed(monkeypatch):
    monkeypatch.setitem(sys.modules, "hermes_cli", None)
    monkeypatch.delitem(sys.modules, "hermes_cli.config", raising=False)
    with pytest.raises(ValueError, match="Cannot read"):
        policy().require_scheduled_plugin_enabled()


def test_native_failed_read_fallback_is_not_accepted(fake_config):
    class FailedConfigRead(dict):
        pass

    fake_config["value"] = FailedConfigRead(
        {"plugins": {"enabled": ["profile-sync"], "disabled": []}}
    )
    with pytest.raises(ValueError):
        policy().require_scheduled_plugin_enabled()


def test_missing_disabled_list_defaults_to_empty(fake_config):
    fake_config["value"] = {"plugins": {"enabled": ["profile-sync"]}}
    assert policy().require_scheduled_plugin_enabled() is None


@pytest.mark.parametrize(
    "plugins",
    [
        {"enabled": []},
        {"enabled": ["other"]},
        {"enabled": ["profile-sync"], "disabled": ["profile-sync"]},
    ],
)
def test_disabled_or_not_enabled_blocks_work(fake_config, plugins):
    fake_config["value"] = {"plugins": plugins}
    with pytest.raises(ValueError):
        policy().require_scheduled_plugin_enabled()


def test_enablement_removal_between_checks_is_detected(fake_config):
    require = policy().require_scheduled_plugin_enabled
    require()
    fake_config["value"] = {"plugins": {"enabled": []}}
    with pytest.raises(ValueError):
        require()


def test_config_is_not_mutated(fake_config):
    import copy

    original = copy.deepcopy(fake_config["value"])
    policy().require_scheduled_plugin_enabled()
    assert fake_config["value"] == original
