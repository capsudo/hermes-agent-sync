"""Owning native host identity. Native modules are imported only at call time."""

import hashlib
import importlib
import json
import os
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .snapshot import _open_root

_SLASH_SOURCE = ContextVar("profile_sync_native_slash_source", default=None)

# The current native messaging dispatcher passes raw_args without an authorized
# source capability. Explicit-source paths below are internal, not transport support.
UNSUPPORTED_MESSAGING = (
    "Profile sync over messaging is unsupported: the native dispatcher provides no "
    "trusted inbound source capability. Use an attended native CLI/TUI/Desktop session."
)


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
                # Native plugin messaging dispatch supplies raw_args only; no
                # public trusted source seam is available. Explicit-source paths
                # are internal checks, not evidence of messaging support.
                if source is None:
                    raise HostContextError(UNSUPPORTED_MESSAGING)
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
            identity = cls(home, fingerprint, sid, key, surface, _digest([fingerprint, route]))
            if surface not in local:
                # A copied primitive route, never the caller's mutable source object.
                _SLASH_SOURCE.set((identity, surface, tuple(values)))
            return identity
        except HostContextError:
            raise
        except Exception:
            raise HostContextError("Cannot verify attended native calling context") from None


def current_identity(**session_kwargs) -> HostIdentity:
    """Resolve host-only caller data; never pass model arguments into this seam."""
    _SLASH_SOURCE.set(None)
    return HostIdentity.from_session(**session_kwargs)


def _bound_identity(principal):
    binding = _SLASH_SOURCE.get()
    if binding is None:
        identity = HostIdentity.from_session()
    else:
        original, platform, values = binding
        source = SimpleNamespace(
            platform=platform,
            is_bot=False,
            **dict(
                zip(
                    ("user_id", "chat_id", "chat_type", "thread_id", "scope_id", "profile"),
                    values,
                    strict=True,
                )
            ),
        )
        identity = HostIdentity.from_session(source=source)
        if identity != original:
            raise HostContextError("Slash source binding changed")
    if identity.principal != principal:
        raise HostContextError("Direct slash principal changed")
    return identity


def memory_guard(ctx, home, *, consent: str | None, principal: str):
    """Build a per-execution guard from DIRECT HUMAN SLASH consent only.

    ``consent`` is the parent's opaque execution capability, never model input,
    general tool approval, a pending native write id, or an approval-mode value.
    The parent must bind each exact before/after with guard.bind_approval and
    attestation=consent. This factory does not prompt, stage or mutate anything.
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

    def validate(evidence):
        check_identity()
        return (
            attestation is not None
            and evidence.attestation == attestation
            and evidence.profile_identity == guard.policy.profile_identity
            and evidence.policy_digest == guard.policy.policy_digest
        )

    guard = native_memory_guard(ctx, profile_home=Path(home), approval_validator=validate)
    return _ExecutionMemoryGuard(guard, check_identity, attestation)


def validate_skill_policy(home, *, consent: str | None, principal: str) -> None:
    """Check native skills policy before selected skill writes/apply/recovery.

    Only the parent's direct slash exact-execution consent satisfies approval.
    No general approval API or native pending-write staging is consulted.
    """
    try:
        identity = _bound_identity(principal)
        if Path(home) != identity.profile_home:
            raise ValueError
        if consent is not None and (type(consent) is not str or not consent):
            raise ValueError
        config = importlib.import_module("hermes_cli.config").load_config_readonly()
        wa = importlib.import_module("tools.write_approval")
        if (
            type(config) is not dict
            or type(config.get("skills")) is not dict
            or wa.SKILLS != "skills"
            or wa.CONFIG_KEY != "write_approval"
        ):
            raise ValueError
        value = config["skills"].get("write_approval", False)
        if type(value) is bool:
            needed = value
        elif type(value) is str and value.strip().lower() in {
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
            needed = value.strip().lower() in {"on", "true", "yes", "1", "approve", "enabled"}
        else:
            raise ValueError
        if wa.write_approval_enabled(wa.SKILLS) is not needed or (needed and consent is None):
            raise ValueError
        if _bound_identity(principal) != identity:
            raise ValueError
    except Exception:
        raise HostContextError(
            "Cannot authorize selected skill writes under native policy"
        ) from None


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
        return self.native.bind_approval(path, before, after, attestation=attestation)

    def validate(self, path, before, after, *, approval=None):
        self.check_identity()
        return self.native.validate(path, before, after, approval=approval)
