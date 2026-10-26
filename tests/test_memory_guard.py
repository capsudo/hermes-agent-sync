"""Artificial scanner/approval fixtures; not a native approval UI integration."""

import importlib

import pytest

from hermes_agent_sync.snapshot import FileSnapshot

USER = "memories/USER.md"
MEMORY = "memories/MEMORY.md"


def api():
    assert importlib.util.find_spec("hermes_agent_sync.memory_guard") is not None, (
        "MemoryGuard safeguards have not been implemented"
    )
    return importlib.import_module("hermes_agent_sync.memory_guard")


def snap(text, path=USER, mode=0o100644):
    return FileSnapshot(path, text.encode("utf-8") if isinstance(text, str) else text, mode)


def guard(**overrides):
    settings = dict(
        enabled=True,
        profile_identity="fixture-profile",
        memory_enabled=True,
        user_profile_enabled=True,
        memory_char_limit=2200,
        user_char_limit=1375,
        write_approval="off",
        content_checker=lambda text, *, scope: [],
        checker_identity="artificial-clean-scanner-v1",
        scanner_char_limit=65536,
    )
    settings.update(overrides)
    return api().MemoryGuard(**settings)


def test_guard_is_explicitly_enabled_and_preserves_exact_candidates():
    g = guard()
    assert g.validate(USER, None, snap("Likes tea")) is None
    assert g.validate(MEMORY, None, snap("Lab notes", MEMORY)) is None
    with pytest.raises(api().MemoryGuardError):
        guard(enabled=False).validate(USER, snap("Old"), None)


@pytest.mark.parametrize("path,flag", [(USER, "user_profile_enabled"), (MEMORY, "memory_enabled")])
@pytest.mark.parametrize("deleting", [False, True])
def test_disabled_target_blocks_writes_and_deletes(path, flag, deleting):
    with pytest.raises(api().MemoryGuardError, match="disabled"):
        guard(**{flag: False}).validate(
            path, snap("Old", path), None if deleting else snap("New", path)
        )


@pytest.mark.parametrize(
    "raw",
    [
        b" padded",
        b"trailing\n",
        b"\xef\xbb\xbfBOM",
        b"nul\0",
        b"bad\xff",
        b"\r\n",
        b"x\r\ny",
        "x\n§\nx",
        "\n§\nx",
        "x\n§\n",
    ],
)
def test_rejects_noncanonical_memory_without_rewriting(raw):
    with pytest.raises(api().MemoryGuardError):
        guard().validate(USER, None, snap(raw))


def test_canonical_delimiter_counts_unicode_characters_and_is_not_bytes():
    raw = "é\n§\n😀"
    guard(user_char_limit=5).validate(USER, None, snap(raw))
    with pytest.raises(api().MemoryGuardError, match="limit"):
        guard(user_char_limit=4).validate(USER, None, snap(raw))
    guard().validate(USER, None, snap("Bare § survives\nmultiline entry"))
    guard().validate(USER, None, snap(b""))
    guard().validate(USER, snap(b""), None)


@pytest.mark.parametrize("which", ["before", "after"])
def test_paths_and_git_mode_are_exact(which):
    for bad in (snap("A", mode=0o100755), snap("A", MEMORY)):
        args = dict(before=snap("A"), after=snap("B"))
        args[which] = bad
        with pytest.raises(api().MemoryGuardError):
            guard().validate(USER, **args)
    with pytest.raises(api().MemoryGuardError):
        guard().validate("./memories/USER.md", None, snap("A"))


@pytest.mark.parametrize(
    "checker",
    [
        None,
        lambda text, *, scope: ["artificial-hit"],
        lambda text, *, scope: None,
        lambda text, *, scope: False,
        lambda text, *, scope: "",
    ],
)
def test_missing_or_unsafe_scanner_fails_closed(checker):
    with pytest.raises(api().MemoryGuardError):
        guard(content_checker=checker).validate(USER, None, snap("A"))


def test_scanner_is_strict_checks_full_candidate_and_sanitizes_errors():
    calls = []

    def checker(text, *, scope):
        calls.append((text, scope))
        return []

    guard(content_checker=checker).validate(USER, None, snap("a\n§\nb"))
    assert calls == [("a\n§\nb", "strict")]

    def broken(text, *, scope):
        raise RuntimeError("PRIVATE FIXTURE")

    with pytest.raises(api().MemoryGuardError) as error:
        guard(content_checker=broken).validate(USER, None, snap("A"))
    assert "PRIVATE" not in str(error.value)
    assert error.value.__suppress_context__
    with pytest.raises(api().MemoryGuardError):
        guard(scanner_char_limit=1).validate(USER, None, snap("AB"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"memory_char_limit": True},
        {"user_char_limit": -1},
        {"user_char_limit": "12"},
        {"enabled": "yes"},
        {"memory_enabled": 1},
        {"write_approval": "nonsense"},
        {"profile_identity": ""},
        {"checker_identity": ""},
        {"scanner_char_limit": 0},
    ],
)
def test_invalid_policy_cannot_be_used(overrides):
    with pytest.raises(api().MemoryGuardError):
        guard(**overrides).validate(USER, None, snap("A"))


@pytest.mark.parametrize("approval", [None, True, False, "approved", {"pending_id": "fixture"}])
def test_manual_requires_exact_evidence_and_host_validation(approval):
    with pytest.raises(api().MemoryGuardError):
        guard(write_approval="manual").validate(USER, snap("A"), snap("B"), approval=approval)


def test_immutable_approval_is_bound_and_callback_is_not_just_a_boolean():
    from dataclasses import FrozenInstanceError, replace

    checked = []

    def attest(evidence):
        checked.append(evidence)
        return evidence.attestation == "fixture-human-reviewed"

    g = guard(write_approval="manual", approval_validator=attest)
    a = g.bind_approval(USER, snap("A"), snap("B"), attestation="fixture-human-reviewed")
    assert isinstance(a, api().MemoryApproval)
    g.validate(USER, snap("A"), snap("B"), approval=a)
    assert checked == [a]
    with pytest.raises(FrozenInstanceError):
        a.path = MEMORY
    for bad in (
        replace(a, path=MEMORY),
        replace(a, profile_identity="other-profile"),
        replace(a, policy_digest="0" * 64),
        replace(a, before_hash="0" * 64),
        replace(a, after_hash="0" * 64),
        replace(a, before_mode=0o100755),
        replace(a, after_mode=0o100755),
        replace(a, attestation="unreviewed"),
    ):
        with pytest.raises(api().MemoryGuardError):
            g.validate(USER, snap("A"), snap("B"), approval=bad)
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, snap("concurrent edit"), snap("B"), approval=a)
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, snap("A"), snap("changed result"), approval=a)
    with pytest.raises(api().MemoryGuardError):
        replace(g, user_char_limit=1500).validate(USER, snap("A"), snap("B"), approval=a)
    with pytest.raises(api().MemoryGuardError):
        replace(g, checker_identity="scanner-v2").validate(USER, snap("A"), snap("B"), approval=a)
    with pytest.raises(api().MemoryGuardError):
        replace(g, approval_validator=None).validate(USER, snap("A"), snap("B"), approval=a)
    with pytest.raises(api().MemoryGuardError):
        replace(g, approval_validator=True).validate(USER, snap("A"), snap("B"), approval=a)

    def broken(evidence):
        raise RuntimeError("PRIVATE ATTESTATION")

    with pytest.raises(api().MemoryGuardError) as error:
        replace(g, approval_validator=broken).validate(USER, snap("A"), snap("B"), approval=a)
    assert "PRIVATE" not in str(error.value)


def test_approval_distinguishes_absent_empty_and_deletion_and_never_self_approves():
    g = guard(write_approval="manual", approval_validator=lambda evidence: True)
    a = g.bind_approval(USER, None, snap(b""), attestation="fixture")
    g.validate(USER, None, snap(b""), approval=a)
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, snap(b""), snap(b""), approval=a)
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, None, None, approval=a)
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, snap("A"), None)
    deletion = g.bind_approval(USER, snap("A"), None, attestation="fixture")
    g.validate(USER, snap("A"), None, approval=deletion)
    with pytest.raises(api().MemoryGuardError):
        guard(write_approval="manual").validate(USER, snap("A"), None, approval=deletion)


@pytest.mark.parametrize("size", [65535, 65536, 65537])
def test_exact_scanner_boundary_never_truncates(size):
    seen = []

    def scanner(text, *, scope):
        seen.append(text)
        return []

    g = guard(content_checker=scanner, user_char_limit=70000, scanner_char_limit=65536)
    candidate = snap("x" * size)
    if size <= 65536:
        g.validate(USER, None, candidate)
        assert seen == ["x" * size]
    else:
        with pytest.raises(api().MemoryGuardError):
            g.validate(USER, None, candidate)
        assert seen == []


def test_restore_approval_is_not_forward_approval():
    g = guard(write_approval="manual", approval_validator=lambda evidence: True)
    before, after = snap("before"), snap("after")
    forward = g.bind_approval(USER, before, after, attestation="fixture-forward")
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, after, before, approval=forward)
    restore = g.bind_approval(USER, after, before, attestation="fixture-restore")
    g.validate(USER, after, before, approval=restore)


class FixtureContext:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.keys = []

    def get_config(self, key, default=None):
        self.keys.append(key)
        assert key == "memory-guard-enabled"  # Plugin-relative, NEVER global memory config.
        return self.enabled


@pytest.fixture
def native_modules(monkeypatch, tmp_path):
    """Artificial installed-capability fixtures; no actual Hermes imports here."""
    import sys
    from types import SimpleNamespace

    home = tmp_path / "owning-profile"
    home.mkdir()
    config = {
        "memory": {
            "memory_enabled": True,
            "user_profile_enabled": True,
            "memory_char_limit": 30,
            "user_char_limit": 20,
            "write_approval": True,
        }
    }
    modules = {
        "hermes_constants": SimpleNamespace(get_hermes_home=lambda: home),
        "hermes_cli.config": SimpleNamespace(load_config_readonly=lambda: config),
        "tools.memory_tool": SimpleNamespace(
            get_builtin_memory_store_flags=lambda cfg: (
                cfg["memory"]["memory_enabled"],
                cfg["memory"]["user_profile_enabled"],
            )
        ),
        "tools.memory_tool_store": SimpleNamespace(ENTRY_DELIMITER="\n§\n"),
        "tools.threat_patterns": SimpleNamespace(
            scan_for_threats=lambda text, *, scope: [], MAX_SCAN_CHARS=65536
        ),
        "tools.write_approval": SimpleNamespace(
            CONFIG_KEY="write_approval",
            MEMORY="memory",
            write_approval_enabled=lambda subsystem: config["memory"]["write_approval"],
        ),
    }
    # Source identity files represent artificial capabilities, not installed runtime output.
    for name, module in modules.items():
        source_file = tmp_path / (name.replace(".", "_") + ".py")
        source_file.write_text("# Artificial capability fixture: " + name)
        module.__file__ = str(source_file)
        monkeypatch.setitem(sys.modules, name, module)
    return home, config, modules


def test_native_factory_reads_supported_profile_and_plugin_config(native_modules):
    home, config, modules = native_modules
    ctx = FixtureContext()
    adapter = api().native_memory_guard(ctx, profile_home=home)
    assert adapter.policy.memory_char_limit == 30
    assert adapter.policy.user_char_limit == 20
    assert adapter.policy.write_approval == "manual"
    assert ctx.keys == ["memory-guard-enabled"]
    with pytest.raises(api().MemoryGuardError, match="approval"):
        adapter.validate(USER, snap("A"), snap("B"))
    adapter = api().native_memory_guard(
        ctx, profile_home=home, approval_validator=lambda evidence: True
    )
    approval = adapter.bind_approval(USER, snap("A"), snap("B"), attestation="fixture")
    adapter.validate(USER, snap("A"), snap("B"), approval=approval)
    config["memory"]["user_char_limit"] = 19
    with pytest.raises(api().MemoryGuardError):
        adapter.validate(USER, snap("A"), snap("B"), approval=approval)


@pytest.mark.parametrize(
    "module_name,missing",
    [
        ("hermes_constants", "get_hermes_home"),
        ("hermes_cli.config", "load_config_readonly"),
        ("tools.memory_tool", "get_builtin_memory_store_flags"),
        ("tools.threat_patterns", "scan_for_threats"),
        ("tools.write_approval", "write_approval_enabled"),
        ("tools.memory_tool_store", "ENTRY_DELIMITER"),
    ],
)
def test_native_factory_missing_capability_fails_closed(native_modules, module_name, missing):
    home, config, modules = native_modules
    delattr(modules[module_name], missing)
    with pytest.raises(api().MemoryGuardError):
        api().native_memory_guard(FixtureContext(), profile_home=home)


def test_native_factory_disabled_wrong_context_and_failed_config_fail_closed(
    native_modules, tmp_path
):
    home, config, modules = native_modules
    with pytest.raises(api().MemoryGuardError):
        api().native_memory_guard(FixtureContext(False), profile_home=home)
    with pytest.raises(api().MemoryGuardError):
        api().native_memory_guard(FixtureContext(), profile_home=tmp_path)

    def broken():
        raise RuntimeError("PRIVATE CONFIG")

    modules["hermes_cli.config"].load_config_readonly = broken
    with pytest.raises(api().MemoryGuardError) as error:
        api().native_memory_guard(FixtureContext(), profile_home=home)
    assert "PRIVATE" not in str(error.value)


def test_native_adapter_revalidates_profile_context_and_no_approval_off_bypass(native_modules):
    home, config, modules = native_modules
    config["memory"]["write_approval"] = False
    ctx = FixtureContext()
    adapter = api().native_memory_guard(ctx, profile_home=home)
    adapter.validate(USER, None, snap("B"))
    modules["hermes_constants"].get_hermes_home = lambda: home.parent
    with pytest.raises(api().MemoryGuardError):
        adapter.validate(USER, None, snap("B"))


@pytest.mark.parametrize("granted", [False, None, 1, "once", {"pending_id": "fixture"}])
def test_approval_validator_requires_exact_true(granted):
    g = guard(write_approval="manual", approval_validator=lambda evidence: granted)
    evidence = g.bind_approval(USER, snap("A"), snap("B"), attestation="fixture")
    with pytest.raises(api().MemoryGuardError):
        g.validate(USER, snap("A"), snap("B"), approval=evidence)


@pytest.mark.parametrize("value", [None, 1, "manual", "unknown", [], {}])
def test_unknown_native_approval_semantics_refuse_instead_of_disable(native_modules, value):
    home, config, modules = native_modules
    config["memory"]["write_approval"] = value
    with pytest.raises(api().MemoryGuardError):
        api().native_memory_guard(FixtureContext(), profile_home=home)


def test_native_adapter_retains_disabled_flags_and_rechecks_opt_in(native_modules):
    home, config, modules = native_modules
    config["memory"]["write_approval"] = False
    ctx = FixtureContext()
    adapter = api().native_memory_guard(ctx, profile_home=home)
    ctx.enabled = False
    with pytest.raises(api().MemoryGuardError):
        adapter.validate(USER, None, snap("B"))
    ctx.enabled = True
    config["memory"]["memory_enabled"] = False
    config["memory"]["user_profile_enabled"] = False
    adapter = api().native_memory_guard(ctx, profile_home=home)
    for path in (USER, MEMORY):
        with pytest.raises(api().MemoryGuardError):
            adapter.validate(path, snap("A", path), None)


def test_native_factory_rejects_fallback_config_and_symlink_profile(native_modules, tmp_path):
    home, config, modules = native_modules

    class FailedConfigRead(dict):
        pass

    modules["hermes_cli.config"].load_config_readonly = lambda: FailedConfigRead(config)
    with pytest.raises(api().MemoryGuardError):
        api().native_memory_guard(FixtureContext(), profile_home=home)
    modules["hermes_cli.config"].load_config_readonly = lambda: config
    linked = tmp_path / "linked"
    linked.symlink_to(home, target_is_directory=True)
    modules["hermes_constants"].get_hermes_home = lambda: linked
    with pytest.raises(api().MemoryGuardError):
        api().native_memory_guard(FixtureContext(), profile_home=linked)


def test_invalid_unhashable_policy_and_path_are_guard_errors():
    with pytest.raises(api().MemoryGuardError):
        guard().validate([], None, None)


@pytest.mark.parametrize("field", ["before_mode", "after_mode"])
def test_approval_modes_do_not_accept_equal_floats(field):
    from dataclasses import replace

    g = guard(write_approval="manual", approval_validator=lambda evidence: True)
    evidence = g.bind_approval(USER, snap("A"), snap("B"), attestation="fixture")
    with pytest.raises(api().MemoryGuardError):
        g.validate(
            USER, snap("A"), snap("B"), approval=replace(evidence, **{field: float(0o100644)})
        )
