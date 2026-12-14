"""Owning native host identity. Native modules are imported only at call time."""

import hashlib
import importlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .snapshot import _open_root


class HostContextError(RuntimeError):
    """The current native caller cannot safely own a sync operation."""


def _profile():
    try:
        constants = importlib.import_module("hermes_constants")
        home = Path(constants.get_hermes_home())
        if not home.is_absolute() or ".." in home.parts:
            raise ValueError
        with _open_root(home) as descriptor:
            info = os.fstat(descriptor)
            fingerprint = (str(home), info.st_dev, info.st_ino)
        if Path(constants.get_hermes_home()) != home:
            raise ValueError
        return home, fingerprint
    except Exception:
        raise HostContextError("Cannot pin owning native profile") from None


def owning_home() -> Path:
    """Return the current absolute profile after no-follow descriptor traversal."""
    return _profile()[0]


def _source_platform(source):
    value = getattr(source, "platform", "")
    return getattr(value, "value", value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True).encode()).hexdigest()


def _canonical_bot_chat(home):
    """Identify the canonical chat without creating or modifying its database."""
    state = home / "state.db"
    if not state.is_file() or state.is_symlink():
        return None
    db = importlib.import_module("hermes_state").SessionDB(db_path=state, read_only=True)
    try:
        row = db.get_session_by_title("Bot Chat")
        if not row:
            return None
        tip = db.get_compression_tip(row["id"])
        lineage = db.get_compression_lineage(tip)
        if not lineage or tip not in lineage or row["id"] not in lineage:
            raise ValueError
        return lineage[0], frozenset(lineage)
    finally:
        db.close()


@dataclass(frozen=True)
class HostIdentity:
    profile_home: Path
    profile_fingerprint: tuple[str, int, int]
    session_id: str
    session_key: str
    platform: str
    key: str

    @property
    def principal(self):
        return self.key

    @classmethod
    def from_session(cls, *, session_id="", session_key="", platform="", source=None):
        try:
            context = importlib.import_module("gateway.session_context")
            env = context.get_session_env
            delegated = importlib.import_module("agent.delegation_context")
            if delegated.is_delegated_child_process_context() is not False:
                raise ValueError
            if any(
                env(name, "") not in ("", "0", "false", "off")
                for name in (
                    "HERMES_CRON_SESSION",
                    "HERMES_KANBAN_TASK",
                    "HERMES_SINGLE_QUERY_SESSION",
                )
            ):
                raise ValueError
            sid = env("HERMES_SESSION_ID", "")
            key = env("HERMES_SESSION_KEY", "")
            surface = env("HERMES_SESSION_PLATFORM", "")
            for supplied, actual in ((session_id, sid), (session_key, key), (platform, surface)):
                if type(supplied) is not str or type(actual) is not str:
                    raise ValueError
                if supplied and supplied != actual:
                    raise ValueError
                if actual and (actual != actual.strip() or any(ord(c) < 32 for c in actual)):
                    raise ValueError
            local = {"cli", "tui", "desktop", "local"}
            native_source = importlib.import_module("agent.session_source")
            origin = native_source.session_source_for(surface)
            # Native TUI/Desktop bind source but leave session platform empty.
            # Resolve only explicit UI origins, never the API's default CLI label.
            if not surface and origin in {"tui", "desktop"}:
                surface = origin
            elif (
                not surface
                and env("HERMES_SESSION_SOURCE", "") == ""
                and origin == "cli"
                and sid
                and sys.stdin is not None
                and sys.stdin.isatty() is True
            ):
                # Classic cli._run_plugin_slash_command passes raw_args only;
                # _publish_session_id binds SID, not source/platform. The source
                # API's CLI default is NOT attendance: require live terminal input
                # and an actual host SID, after the automation/delegation gates.
                surface = "cli"
            if not (sid or key):
                raise ValueError
            if surface in local:
                if origin not in local:
                    raise ValueError
                if source is not None and _source_platform(source) != surface:
                    raise ValueError
                route = [surface, key or sid]
            else:
                # Recover only the genuine source captured by the native ingress
                # hook; route strings or caller-provided objects are not authority.
                from .messaging import current_source

                actual_source = current_source()
                if source is not None and source is not actual_source:
                    raise ValueError
                source = actual_source
                if (
                    origin != surface
                    or not key
                    or surface
                    in {
                        "api_server",
                        "webhook",
                        "msgraph_webhook",
                        "kanban",
                        "cron",
                        "subagent",
                        "tool",
                        "oneshot",
                        "gateway",
                        "a2a",
                        "acp",
                        "background_review",
                    }
                ):
                    raise ValueError
                if (
                    _source_platform(source) != surface
                    or getattr(source, "is_bot", False) is not False
                ):
                    raise ValueError
                values = []
                for field, var in (
                    ("user_id", "USER_ID"),
                    ("chat_id", "CHAT_ID"),
                    ("chat_type", "CHAT_TYPE"),
                    ("thread_id", "THREAD_ID"),
                    ("scope_id", "SCOPE_ID"),
                    ("profile", "PROFILE"),
                ):
                    value = getattr(source, field, None) or ""
                    actual = env("HERMES_SESSION_" + var, "")
                    if type(value) is not str or value != actual:
                        raise ValueError
                    if value != value.strip() or any(ord(c) < 32 for c in value):
                        raise ValueError
                    values.append(value)
                user, chat, kind, thread, scope, profile = values
                if not user or not chat or kind != "dm" or thread:
                    raise ValueError
                route = [surface, key, *values]
            home, fingerprint = _profile()
            if surface in {"tui", "desktop"}:
                canonical = _canonical_bot_chat(home)
                if canonical is not None and all(
                    value in canonical[1] for value in (key, sid) if value
                ):
                    route = ["bot-chat", canonical[0]]
            identity = cls(home, fingerprint, sid, key, surface, _digest([fingerprint, route]))
            return identity
        except HostContextError:
            raise
        except Exception:
            raise HostContextError("Cannot verify attended native calling context") from None


def current_identity(**session_kwargs) -> HostIdentity:
    """Resolve host-only caller data; never pass model arguments into this seam."""
    return HostIdentity.from_session(**session_kwargs)


def scheduled_bot_identity() -> HostIdentity:
    """Resolve a profile's canonical chat for scheduling, never authorize a write."""
    try:
        home, fingerprint = _profile()
        canonical = _canonical_bot_chat(home)
        if canonical is None:
            raise ValueError
        root = canonical[0]
        return HostIdentity(
            home, fingerprint, "", "", "bot-chat", _digest([fingerprint, ["bot-chat", root]])
        )
    except Exception:
        raise HostContextError("Cannot resolve canonical Bot Chat in owning profile") from None


def current_scheduled_review_identity() -> HostIdentity:
    """Resolve a canonical Bot Chat for read-only review; this is not human consent."""
    try:
        context = importlib.import_module("gateway.session_context")
        env = context.get_session_env
        delegated = importlib.import_module("agent.delegation_context")
        if delegated.is_delegated_child_process_context() is not False:
            raise ValueError
        if any(
            env(name, "") not in ("", "0", "false", "off")
            for name in ("HERMES_CRON_SESSION", "HERMES_KANBAN_TASK")
        ):
            raise ValueError
        sid = env("HERMES_SESSION_ID", "")
        key = env("HERMES_SESSION_KEY", "")
        if any(type(value) is not str or value != value.strip() for value in (sid, key)):
            raise ValueError
        source = importlib.import_module("agent.session_source").session_source_for(
            env("HERMES_SESSION_PLATFORM", "")
        )
        if source not in {"tui", "desktop", "oneshot"} or not (sid or key):
            raise ValueError
        home, fingerprint = _profile()
        canonical = _canonical_bot_chat(home)
        if canonical is None or any(value not in canonical[1] for value in (key, sid) if value):
            raise ValueError
        principal = _digest([fingerprint, ["bot-chat", canonical[0]]])
        if _profile() != (home, fingerprint):
            raise ValueError
        return HostIdentity(home, fingerprint, sid, key, "bot-chat", principal)
    except Exception:
        raise HostContextError("Cannot verify canonical Bot Chat review context") from None


def _bound_identity(principal):
    identity = HostIdentity.from_session()
    if identity.platform not in {"cli", "tui", "desktop", "local"}:
        from .messaging import require_command

        require_command()
    if identity.principal != principal:
        raise HostContextError("Direct slash principal changed")
    return identity


def _require_memory_policy_value():
    """Do not treat a missing native approval value as a verified off policy."""
    try:
        config = importlib.import_module("hermes_cli.config").load_config_readonly()
        if (
            type(config) is not dict
            or type(config.get("memory")) is not dict
            or "write_approval" not in config["memory"]
        ):
            raise ValueError
    except Exception:
        raise HostContextError("Native memory approval policy is unavailable") from None


def memory_guard(ctx, home, *, consent: str | None, principal: str):
    """Build a per-execution guard; sync consent is not native approval.

    Native-required writes stay blocked until an authenticated native approval
    bridge exists. Policy-off writes still receive native safety validation.
    This factory does not prompt, stage, approve or mutate anything.
    """
    identity = _bound_identity(principal)
    return native_memory(ctx, home, identity, consent, principal=principal)


def native_memory(ctx, home, identity, attestation, *, principal=None):
    from .memory_guard import native_memory_guard

    if principal is None:
        principal = identity.principal
    if (
        type(identity) is not HostIdentity
        or principal != identity.principal
        or Path(home) != identity.profile_home
        or _bound_identity(principal) != identity
    ):
        raise HostContextError("Consent principal or owning profile changed")
    if attestation is not None and (type(attestation) is not str or not attestation):
        raise HostContextError("Invalid direct slash execution consent")

    def check_identity():
        if _bound_identity(principal) != identity:
            raise HostContextError("Direct slash calling context changed")
        _require_memory_policy_value()

    check_identity()
    # A sync execution digest is not a native memory approval. With no trusted
    # native approval bridge, the guard must reject manual policy.
    guard = native_memory_guard(ctx, profile_home=Path(home))
    return _ExecutionMemoryGuard(guard, check_identity, attestation)


def _skill_approval_off():
    """Require a known, consistent, currently-off native skills gate."""
    config_module = importlib.import_module("hermes_cli.config")
    wa = importlib.import_module("tools.write_approval")

    def value():
        config = config_module.load_config_readonly()
        if (
            type(config) is not dict
            or type(config.get("skills")) is not dict
            or wa.SKILLS != "skills"
            or wa.CONFIG_KEY != "write_approval"
        ):
            raise ValueError
        return config["skills"]["write_approval"]

    before = value()
    if type(before) is bool:
        off = before is False
    elif type(before) is str:
        off = before.strip().lower() in {"off", "false", "no", "0", "disabled", ""}
    else:
        off = False
    if not off or wa.write_approval_enabled(wa.SKILLS) is not False:
        raise ValueError
    after = value()
    if type(before) is not type(after) or before != after:
        raise ValueError


def validate_skill_policy(home, *, consent: str | None, principal: str) -> None:
    """Reject native-required skill approval; generic sync consent is not approval."""
    try:
        identity = _bound_identity(principal)
        if Path(home) != identity.profile_home:
            raise ValueError
        if consent is not None and (type(consent) is not str or not consent):
            raise ValueError
        _skill_approval_off()
        if _bound_identity(principal) != identity:
            raise ValueError
    except Exception:
        raise HostContextError(
            "Cannot authorize selected skill writes under native policy"
        ) from None


def scheduled_memory_guard(ctx, home):
    """Build the native guard only when memory approval is not required."""
    from .memory_guard import native_memory_guard

    profile = _profile()
    if Path(home) != profile[0]:
        raise HostContextError("Scheduled memory profile changed")

    def check_identity():
        if _profile() != profile:
            raise HostContextError("Scheduled memory profile changed")
        _require_memory_policy_value()

    check_identity()
    guard = native_memory_guard(ctx, profile_home=Path(home))
    if guard.policy.write_approval != "off":
        raise HostContextError("Native memory approval is required")
    return _ExecutionMemoryGuard(guard, check_identity, None)


def validate_scheduled_skill_policy(home) -> None:
    """Permit unattended skill writes only when current native policy is off."""
    try:
        profile = _profile()
        if Path(home) != profile[0]:
            raise ValueError
        _skill_approval_off()
        if _profile() != profile:
            raise ValueError
    except Exception:
        raise HostContextError("Native skill approval is required or unavailable") from None


@dataclass(frozen=True)
class _ExecutionMemoryGuard:
    native: object
    check_identity: object
    consent: str | None

    @property
    def policy(self):
        return self.native.policy

    def bind_approval(self, path, before, after, *, attestation):
        self.check_identity()
        if self.consent is None or attestation != self.consent:
            raise HostContextError("Missing matching direct slash execution consent")
        if self.native.policy.write_approval != "off":
            raise HostContextError(
                "Native memory approval is required; sync consent is not approval"
            )
        # The native gate is off; there is no native approval to manufacture.
        return None

    def validate(self, path, before, after, *, approval=None):
        self.check_identity()
        self.native.validate(path, before, after, approval=approval)
        self.check_identity()
        from .memory_guard import native_memory_guard

        fresh = native_memory_guard(self.native.context, profile_home=self.native.profile_home)
        if fresh.policy.policy_digest != self.native.policy.policy_digest:
            raise HostContextError("Native memory policy changed during validation")
        self.check_identity()
