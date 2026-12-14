"""Native write policy regressions using disposable synthetic host capabilities."""

import pytest
from test_native_host import api, snapshot
from test_native_host import host as host
from test_native_host import memory_host as memory_host


def test_generic_slash_consent_is_not_native_memory_approval(memory_host):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = True
    calls = []
    guard = api().memory_guard(
        ctx, host.home, consent="execution", principal=api().current_identity().principal
    )
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        evidence = guard.bind_approval(
            "memories/USER.md",
            snapshot("Before"),
            snapshot("After"),
            attestation="execution",
        )
        guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"), approval=evidence)
        calls.append("authorized")
    assert calls == []


def test_generic_slash_consent_is_not_native_skill_approval(memory_host):
    host, config, modules, ctx = memory_host
    config["skills"]["write_approval"] = True
    with pytest.raises(api().HostContextError):
        api().validate_skill_policy(
            host.home, consent="execution", principal=api().current_identity().principal
        )


@pytest.mark.parametrize("scheduled", [False, True])
def test_missing_memory_policy_is_not_invented_as_off(memory_host, scheduled):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    del config["memory"]["write_approval"]
    # Model the native function's failure/default-to-False behavior.
    modules["tools.write_approval"].write_approval_enabled = lambda subsystem: False
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        if scheduled:
            api().scheduled_memory_guard(ctx, host.home)
        else:
            api().memory_guard(
                ctx, host.home, consent="execution", principal=api().current_identity().principal
            )


@pytest.mark.parametrize("scheduled", [False, True])
def test_missing_skill_policy_is_not_invented_as_off(memory_host, scheduled):
    host, config, modules, ctx = memory_host
    del config["skills"]["write_approval"]
    modules["tools.write_approval"].write_approval_enabled = lambda subsystem: False
    with pytest.raises(api().HostContextError):
        if scheduled:
            api().validate_scheduled_skill_policy(host.home)
        else:
            api().validate_skill_policy(
                host.home, consent="execution", principal=api().current_identity().principal
            )


@pytest.mark.parametrize("scheduled", [False, True])
def test_skill_policy_switch_during_native_check_fails_closed(memory_host, scheduled):
    host, config, modules, ctx = memory_host
    config["skills"]["write_approval"] = False

    def changed(subsystem):
        config["skills"]["write_approval"] = True
        return False

    modules["tools.write_approval"].write_approval_enabled = changed
    with pytest.raises(api().HostContextError):
        if scheduled:
            api().validate_scheduled_skill_policy(host.home)
        else:
            api().validate_skill_policy(
                host.home, consent="execution", principal=api().current_identity().principal
            )


@pytest.mark.parametrize("scheduled", [False, True])
def test_memory_policy_disappearing_during_final_validation_blocks_use(memory_host, scheduled):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    if scheduled:
        guard = api().scheduled_memory_guard(ctx, host.home)
    else:
        guard = api().memory_guard(
            ctx, host.home, consent="execution", principal=api().current_identity().principal
        )
    original_loader = modules["hermes_cli.config"].load_config_readonly
    reads = []

    def disappearing():
        reads.append(1)
        if len(reads) == 2:
            del config["memory"]["write_approval"]
        return original_loader()

    modules["hermes_cli.config"].load_config_readonly = disappearing
    modules["tools.write_approval"].write_approval_enabled = lambda subsystem: False
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"))


@pytest.mark.parametrize("scheduled", [False, True])
def test_memory_policy_switch_after_native_validation_blocks_use(memory_host, scheduled):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    guard = (
        api().scheduled_memory_guard(ctx, host.home)
        if scheduled
        else api().memory_guard(
            ctx, host.home, consent="execution", principal=api().current_identity().principal
        )
    )
    scans = []

    def scan(text, *, scope):
        scans.append(text)
        config["memory"]["write_approval"] = True
        return []

    modules["tools.threat_patterns"].scan_for_threats = scan
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"))
    assert scans


def test_memory_policy_off_does_not_invent_approval_evidence(memory_host):
    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    guard = api().memory_guard(
        ctx, host.home, consent="execution", principal=api().current_identity().principal
    )
    before, after = snapshot("Before"), snapshot("After")
    evidence = guard.bind_approval("memories/USER.md", before, after, attestation="execution")
    assert evidence is None
    guard.validate("memories/USER.md", before, after, approval=evidence)


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("policy", [True, "unknown", 1])
def test_memory_approval_required_or_unknown_blocks_without_native_proof(
    memory_host, scheduled, policy
):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = policy
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        guard = (
            api().scheduled_memory_guard(ctx, host.home)
            if scheduled
            else api().memory_guard(
                ctx, host.home, consent="execution", principal=api().current_identity().principal
            )
        )
        guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"))


@pytest.mark.parametrize("scheduled", [False, True])
def test_memory_off_allows_validated_change_then_blocks_policy_switch(memory_host, scheduled):
    from hermes_agent_sync.memory_guard import MemoryGuardError

    host, config, modules, ctx = memory_host
    config["memory"]["write_approval"] = False
    guard = (
        api().scheduled_memory_guard(ctx, host.home)
        if scheduled
        else api().memory_guard(
            ctx, host.home, consent="execution", principal=api().current_identity().principal
        )
    )
    guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"))
    config["memory"]["write_approval"] = True
    with pytest.raises((api().HostContextError, MemoryGuardError)):
        guard.validate("memories/USER.md", snapshot("Before"), snapshot("After"))


@pytest.mark.parametrize("scheduled", [False, True])
def test_skill_off_allows_then_blocks_policy_switch(memory_host, scheduled):
    host, config, modules, ctx = memory_host
    config["skills"]["write_approval"] = False
    principal = api().current_identity().principal

    def check():
        if scheduled:
            api().validate_scheduled_skill_policy(host.home)
        else:
            api().validate_skill_policy(host.home, consent="execution", principal=principal)

    check()
    config["skills"]["write_approval"] = True
    with pytest.raises(api().HostContextError):
        check()
