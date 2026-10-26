"""Fail-closed memory validation; no persistence, prompt reload or native mutation API.

Contract: validate(path, before, after, *, approval=None) returns None or raises
MemoryGuardError(RuntimeError). Paths are exact memories/USER.md and optionally
selected memories/MEMORY.md. Snapshots retain exact bytes/Git mode 100644; IO
writes memory as disk 0600. Enabled/target flags also apply to deletions. Existing
before bytes may be noncanonical so a reviewed repair/removal remains possible.
Candidates must round-trip byte-exactly as native ENTRY_DELIMITER.join(parsed),
without duplicate entries. Empty file and absence remain distinct. Unlike native
utf-8-sig/universal-newline reads, BOM, NUL and CR are conservatively rejected;
no normalization, trimming, shortening or deduplication is performed on output.

The executor must reject an absent guard for ANY memory-changing batch, obtain
review/approval outside locks, acquire the exact native <file>.lock, re-read and
compare complete reviewed bytes/modes, validate every memory change before ANY
apply, then atomically write/read-verify before unlocking. Use this for restores
as well; restored content is a new exact approval direction. This validator alone
does NOT perform CAS, acquire locks, grant approval or prevent an uncooperative
editor from writing. Native pending/staging UI is step8, not simulated here.
"""

import hashlib
import importlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from hermes_agent_sync.snapshot import FileSnapshot

ENTRY_DELIMITER = "\n§\n"
MEMORY_PATHS = frozenset({"memories/USER.md", "memories/MEMORY.md"})


class MemoryGuardError(RuntimeError):
    """Unsafe or unverifiable memory change; abort the complete apply batch."""


@dataclass(frozen=True)
class MemoryApproval:
    """Exact binding, NOT proof of approval. Only a trusted host validator grants it.

    Attestation is an opaque immutable host reference, not a staged pending ID.
    bind_approval constructs evidence; it never prompts, stages or approves.
    """

    path: str
    profile_identity: str
    policy_digest: str
    before_hash: str | None
    before_mode: int | None
    after_hash: str | None
    after_mode: int | None
    attestation: str


@dataclass(frozen=True, kw_only=True)
class MemoryGuard:
    enabled: bool
    profile_identity: str
    memory_enabled: bool
    user_profile_enabled: bool
    memory_char_limit: int
    user_char_limit: int
    write_approval: str
    content_checker: object
    checker_identity: str
    scanner_char_limit: int
    approval_validator: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if (
            any(
                type(flag) is not bool
                for flag in (self.enabled, self.memory_enabled, self.user_profile_enabled)
            )
            or any(
                type(limit) is not int or limit < 0
                for limit in (self.memory_char_limit, self.user_char_limit)
            )
            or type(self.scanner_char_limit) is not int
            or self.scanner_char_limit <= 0
            or self.write_approval not in ("off", "manual")
            or not isinstance(self.profile_identity, str)
            or not self.profile_identity
            or not isinstance(self.checker_identity, str)
            or not self.checker_identity
        ):
            raise MemoryGuardError("Invalid memory policy configuration")

    @property
    def policy_digest(self) -> str:
        """Identity of the complete retained validation policy (not credentials)."""
        policy = dict(
            version=1,
            enabled=self.enabled,
            memory_enabled=self.memory_enabled,
            user_profile_enabled=self.user_profile_enabled,
            memory_char_limit=self.memory_char_limit,
            user_char_limit=self.user_char_limit,
            write_approval=self.write_approval,
            checker_identity=self.checker_identity,
            scanner_char_limit=self.scanner_char_limit,
            delimiter=ENTRY_DELIMITER,
            format="strict-utf8-no-bom-nul-cr-canonical-distinct-v1",
            mode=0o100644,
        )
        return hashlib.sha256(json.dumps(policy, sort_keys=True).encode("utf-8")).hexdigest()

    def bind_approval(
        self,
        path: str,
        before: FileSnapshot | None,
        after: FileSnapshot | None,
        *,
        attestation: str,
    ) -> MemoryApproval:
        """Bind exact input/result; caller must separately obtain host approval."""
        self._check_snapshots(path, before, after)
        if not isinstance(attestation, str) or not attestation:
            raise MemoryGuardError("An immutable host attestation reference is required")
        return MemoryApproval(
            path,
            self.profile_identity,
            self.policy_digest,
            None if before is None else hashlib.sha256(before.data).hexdigest(),
            None if before is None else before.mode,
            None if after is None else hashlib.sha256(after.data).hexdigest(),
            None if after is None else after.mode,
            attestation,
        )

    @staticmethod
    def _check_snapshots(path, before, after):
        if not isinstance(path, str) or path not in MEMORY_PATHS:
            raise MemoryGuardError("Not an exact supported memory path")
        for snapshot in (before, after):
            if snapshot is not None and (
                not isinstance(snapshot, FileSnapshot)
                or snapshot.path != path
                or type(snapshot.data) is not bytes
                or type(snapshot.mode) is not int
                or snapshot.mode != 0o100644
            ):
                raise MemoryGuardError("Memory requires exact path, bytes and mode 100644")

    def _check_approval(self, path, before, after, approval):
        if self.write_approval == "off":
            return
        if type(approval) is not MemoryApproval or not callable(self.approval_validator):
            raise MemoryGuardError("Host approval attestation and validator required")
        expected = self.bind_approval(path, before, after, attestation=approval.attestation)
        if approval != expected or any(
            type(value) is not int
            for value in (approval.before_mode, approval.after_mode)
            if value is not None
        ):
            raise MemoryGuardError("Memory approval is stale or bound to another exact result")
        try:
            granted = self.approval_validator(approval)
        except Exception:
            raise MemoryGuardError("Host memory approval validation failed") from None
        if granted is not True:
            raise MemoryGuardError("Host did not attest approval for this exact memory change")

    def validate(
        self,
        path: str,
        before: FileSnapshot | None,
        after: FileSnapshot | None,
        *,
        approval: object = None,
    ) -> None:
        if self.enabled is not True:
            raise MemoryGuardError("Memory guard is disabled")
        self._check_snapshots(path, before, after)
        target_on = self.user_profile_enabled if path == "memories/USER.md" else self.memory_enabled
        if target_on is not True:
            raise MemoryGuardError("Memory target is disabled")
        self._check_approval(path, before, after, approval)
        if not callable(self.content_checker):
            raise MemoryGuardError("Strict memory content checker unavailable")
        if after is None:
            return
        try:
            text = after.data.decode("utf-8", errors="strict")
        except UnicodeError:
            raise MemoryGuardError("Memory is not strict UTF-8") from None
        if any(ch in text for ch in ("\0", "\ufeff", "\r")):
            raise MemoryGuardError("Memory contains NUL, BOM or noncanonical newlines")
        entries = [entry for part in text.split(ENTRY_DELIMITER) if (entry := part.strip())]
        if ENTRY_DELIMITER.join(entries) != text or len(set(entries)) != len(entries):
            raise MemoryGuardError("Memory must round-trip exactly without duplicates")
        limit = self.user_char_limit if path == "memories/USER.md" else self.memory_char_limit
        if len(text) > limit:
            raise MemoryGuardError("Memory character limit exceeded")

        if len(text) > self.scanner_char_limit:
            raise MemoryGuardError("Memory exceeds complete threat scanner coverage")
        try:
            findings = self.content_checker(text, scope="strict")
        except Exception:
            raise MemoryGuardError("Strict memory content check failed") from None
        if type(findings) is not list or findings:
            raise MemoryGuardError("Strict memory content check did not attest safe content")


@dataclass(frozen=True)
class HostMemoryGuard:
    """Feature-detected host seam; validate under the caller's native-compatible lock.

    Re-read host config/context at apply/restore time. No public exact-file CAS
    mutation API was verified. This does not stage/replay native pending writes,
    prompt a human, refresh agent memory or reload frozen system prompts.
    The validator is trusted host code: it must verify an actually granted,
    unexpired attestation for ALL binding fields, not just a pending ID.
    """

    policy: MemoryGuard
    context: object = field(repr=False, compare=False)
    profile_home: Path
    approval_validator: object = field(default=None, repr=False, compare=False)

    def bind_approval(self, path, before, after, *, attestation):
        return self.policy.bind_approval(path, before, after, attestation=attestation)

    def validate(
        self,
        path: str,
        before: FileSnapshot | None,
        after: FileSnapshot | None,
        *,
        approval: object = None,
    ) -> None:
        fresh = native_memory_guard(
            self.context,
            profile_home=self.profile_home,
            approval_validator=self.approval_validator,
        ).policy
        if (
            fresh.profile_identity != self.policy.profile_identity
            or fresh.policy_digest != self.policy.policy_digest
        ):
            raise MemoryGuardError("Host memory policy or owning profile changed; review again")
        fresh.validate(path, before, after, approval=approval)


def native_memory_guard(
    context: object, *, profile_home: Path, approval_validator: object = None
) -> HostMemoryGuard:
    """Read current owning-host policy; refuse missing/unknown native capabilities.

    ctx.get_config is PLUGIN-relative on the installed build. It supplies only
    explicit ``memory-guard-enabled`` opt-in (default False). Global memory flags,
    caps and approval policy come from hermes_cli.config.load_config_readonly,
    not ctx.get_config("memory"). That native loader may maintain config backups
    on cache miss; never exercise this factory against live profiles in tests.
    No dotenv/credentials are loaded and no process-global profile is changed.

    Supported native memory.write_approval is boolean, not approvals.mode. When
    true, an exact host approval attestation is mandatory; absent callback never
    means approval. Native staging/UI/replay is deferred to step8.
    """
    try:
        if not callable(getattr(context, "get_config", None)):
            raise ValueError
        modules = {
            name: importlib.import_module(name)
            for name in (
                "hermes_constants",
                "hermes_cli.config",
                "tools.memory_tool",
                "tools.memory_tool_store",
                "tools.threat_patterns",
                "tools.write_approval",
            )
        }
        constants = modules["hermes_constants"]
        config_module = modules["hermes_cli.config"]
        memory = modules["tools.memory_tool"]
        store = modules["tools.memory_tool_store"]
        threats = modules["tools.threat_patterns"]
        wa = modules["tools.write_approval"]
        for module, name in (
            (constants, "get_hermes_home"),
            (config_module, "load_config_readonly"),
            (memory, "get_builtin_memory_store_flags"),
            (threats, "scan_for_threats"),
            (wa, "write_approval_enabled"),
        ):
            if not callable(getattr(module, name, None)):
                raise ValueError
        if store.ENTRY_DELIMITER != ENTRY_DELIMITER:
            raise ValueError
        if wa.CONFIG_KEY != "write_approval" or wa.MEMORY != "memory":
            raise ValueError
        home = Path(profile_home)
        current = Path(constants.get_hermes_home())
        if (
            not home.is_absolute()
            or ".." in home.parts
            or home != current
            or str(home) != os.path.normpath(str(home))
        ):
            raise ValueError
        # Reject profile/ancestor links and bind directory identity, not just name.
        from hermes_agent_sync.snapshot import _open_root

        with _open_root(home) as descriptor:
            info = os.fstat(descriptor)
            identity = hashlib.sha256(
                json.dumps([str(home), info.st_dev, info.st_ino]).encode("utf-8")
            ).hexdigest()
        if context.get_config("memory-guard-enabled", False) is not True:
            raise MemoryGuardError("Host memory guard is not explicitly enabled")
        config = config_module.load_config_readonly()
        # FailedConfigRead derives from dict. Refuse defaults/LKG fallback objects.
        if type(config) is not dict or type(config.get("memory")) is not dict:
            raise ValueError
        cfg = config["memory"]
        flags = memory.get_builtin_memory_store_flags(config)
        if (
            type(flags) is not tuple
            or len(flags) != 2
            or any(type(flag) is not bool for flag in flags)
        ):
            raise ValueError
        approval_value = cfg.get("write_approval", False)
        if type(approval_value) is bool:
            approval_needed = approval_value
        elif isinstance(approval_value, str):
            value = approval_value.strip().lower()
            if value not in {
                "on",
                "true",
                "yes",
                "1",
                "approve",
                "enabled",
                "off",
                "false",
                "no",
                "0",
                "disabled",
                "",
            }:
                raise ValueError
            approval_needed = value in {"on", "true", "yes", "1", "approve", "enabled"}
        else:
            raise ValueError
        # Verify actual native semantics agree; don't infer approval from pending state.
        if wa.write_approval_enabled(wa.MEMORY) is not approval_needed:
            raise ValueError
        # Include installed policy source identity so upgrades invalidate approval.
        digest = hashlib.sha256()
        for name, module in sorted(modules.items()):
            digest.update(name.encode("utf-8"))
            digest.update(Path(module.__file__).read_bytes())
        policy = MemoryGuard(
            enabled=True,
            profile_identity=identity,
            memory_enabled=flags[0],
            user_profile_enabled=flags[1],
            memory_char_limit=cfg.get("memory_char_limit", 2200),
            user_char_limit=cfg.get("user_char_limit", 1375),
            write_approval="manual" if approval_needed else "off",
            content_checker=threats.scan_for_threats,
            checker_identity=digest.hexdigest(),
            scanner_char_limit=threats.MAX_SCAN_CHARS,
            approval_validator=approval_validator,
        )
        if Path(constants.get_hermes_home()) != home:
            raise ValueError
        return HostMemoryGuard(policy, context, home, approval_validator)
    except MemoryGuardError:
        raise
    except Exception:
        raise MemoryGuardError(
            "Cannot verify native memory policy in owning profile context"
        ) from None
