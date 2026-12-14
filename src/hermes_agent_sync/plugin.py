"""Native Hermes tool and slash-command registration, with lazy service dispatch."""

_scheduled_contexts = {}
_scheduled_home_fingerprints = {}


def get_scheduled_context(home):
    """Resolve the exact enabled native registration for the active profile.

    Call native discovery first. A directory plugin has a host-owned namespace,
    so the native scoped tool registration, not a canonical package import,
    selects the module holding its context. This helper neither discovers nor
    constructs contexts, changes policy, starts work, nor grants approval.
    """
    import sys
    from pathlib import Path

    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.plugins import get_plugin_manager
        from hermes_constants import get_hermes_home
        from tools.registry import registry

        requested = Path(home)
        if not requested.is_absolute() or ".." in requested.parts:
            raise ValueError
        requested = requested.resolve(strict=True)
        manager = get_plugin_manager()
        if requested != Path(get_hermes_home()).resolve(strict=True) or requested != Path(
            manager.home_path
        ).resolve(strict=True):
            raise ValueError
        config = load_config_readonly()
        policy = config["plugins"]
        enabled, disabled = policy["enabled"], policy.get("disabled", [])
        if (
            type(enabled) is not list
            or type(disabled) is not list
            or any(type(name) is not str for name in enabled + disabled)
            or "profile-sync" not in enabled
            or "profile-sync" in disabled
            or policy.get("isolation", "in_process") != "in_process"
        ):
            raise ValueError
        loaded = [p for p in manager.list_plugins() if p.get("key") == "profile-sync"]
        if len(loaded) != 1 or loaded[0].get("enabled") is not True or loaded[0].get("error"):
            raise ValueError
        entry = registry.get_entry("profile_sync", scope=manager.scope_key)
        module = sys.modules[entry.handler.__module__]
        context = module._scheduled_contexts.get(entry.handler)
        if context is None or context._manager is not manager:
            raise ValueError
        info = requested.stat()
        fingerprint = (str(requested), info.st_dev, info.st_ino)
        previous = module._scheduled_home_fingerprints.get(entry.handler)
        if previous is not None and previous != fingerprint:
            raise ValueError
        module._scheduled_home_fingerprints[entry.handler] = fingerprint
        return context
    except Exception:
        raise RuntimeError(
            "Profile Sync has not been registered for this enabled native profile"
        ) from None


def register(ctx):
    """Declare interfaces only; the service owns policy and all runtime effects."""

    def inbound_hook(**kwargs):
        from .messaging import capture_inbound

        return capture_inbound(**kwargs)

    def end_turn_hook(**kwargs):
        from .messaging import end_turn

        end_turn(**kwargs)

    def original_turn_hook(**kwargs):
        from .integration import SyncService

        try:
            SyncService.from_context(ctx).capture_reply(**kwargs)
        except Exception:
            # Unsupported, unconfigured or foreign turns never acquire an answer.
            return None

    def reply_execution(**kwargs):
        if kwargs.get("tool_name") != "profile_sync":
            return kwargs["next_call"](kwargs["args"])
        from .integration import SyncService
        from .manual_input import tool_execution

        # Profile scope comes from this native registration, never tool arguments.
        return tool_execution(home=SyncService.from_context(ctx).home, **kwargs)

    ctx.register_hook("pre_gateway_dispatch", inbound_hook)
    ctx.register_hook("on_session_end", end_turn_hook)
    ctx.register_hook("pre_llm_call", original_turn_hook)
    register_middleware = getattr(ctx, "register_middleware", None)
    if callable(register_middleware):
        register_middleware("tool_execution", reply_execution)

    def is_messaging():
        try:
            from gateway.session_context import session_is_messaging_surface

            return session_is_messaging_surface()
        except ImportError:
            return False  # The native service still fails closed without host context.

    def blocked():
        import json

        return json.dumps(
            {
                "status": "error",
                "message": "Messaging sync blocked; use an authorized human private DM with native "
                "inbound context. No approval was granted.",
            }
        )

    def tool_handler(args, **kwargs):
        if is_messaging():
            try:
                from .messaging import current_source

                current_source()
            except Exception:
                return blocked()
        from .integration import SyncService

        return SyncService.from_context(ctx).tool(args)

    def command_handler(raw_args, *, session_id="", session_key="", platform="", source=None):
        if not is_messaging() and (type(raw_args) is not str or raw_args.strip() != "status"):
            try:
                from .native_host import current_identity

                # Native manual commands are operator input under Hermes's own
                # trust model, not proof of physical human authorship. Reject
                # unattended/delegated/foreign contexts in the identity resolver.
                current_identity(
                    session_id=session_id, session_key=session_key, platform=platform, source=source
                )
            except Exception:
                import json

                return json.dumps(
                    {
                        "status": "error",
                        "message": (
                            "Command blocked: an attended native profile conversation is required."
                        ),
                    }
                )
        if is_messaging():

            async def incoming_command():
                try:
                    from .messaging import run_command

                    return await run_command(
                        raw_args,
                        lambda: dispatch_command(
                            raw_args,
                            session_id=session_id,
                            session_key=session_key,
                            platform=platform,
                            source=source,
                        ),
                    )
                except Exception:
                    return blocked()

            return incoming_command()
        return dispatch_command(
            raw_args,
            session_id=session_id,
            session_key=session_key,
            platform=platform,
            source=source,
        )

    def dispatch_command(raw_args, **session):
        from .integration import SyncService

        if not is_messaging():
            session["require_revision"] = True
        return SyncService.from_context(ctx).command(
            raw_args,
            **session,
        )

    ctx.register_tool(
        name="profile_sync",
        toolset="profile-sync",
        schema={
            "name": "profile_sync",
            "description": (
                "Check profile changes, "
                "inspect a review, continue with action=answer and its pending_id, or cancel. "
                "Answer text comes only from the original user turn captured by Hermes; "
                "never supply an answer argument. Keep questions and replies in the requesting "
                "conversation. Setup, deletions and applying a reviewed result require direct "
                "/profile-sync commands. This tool cannot grant approval or consent. "
                "Automatic/scheduled synchronization is disabled in this model tool. "
                "Scheduled review is blocked here; only the separately approved supervised "
                "script can run scheduled synchronization. Scheduled reports cannot approve "
                "or answer pending work. "
                "Private messaging "
                "answer/approval ingress remains blocked; use an attended local conversation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["check", "status", "answer", "cancel"],
                    },
                    "pending_id": {"type": "string"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
        handler=tool_handler,
    )
    ctx.register_command(
        "profile-sync",
        command_handler,
        description=(
            "Manually check, set up, answer, approve or recover profile synchronization "
            "in the requesting conversation. Private messaging approval ingress remains blocked. "
            "Inspect supervised scheduling with schedule-status, approve its displayed scope "
            "with schedule-approve, or revoke its generation with schedule-stop. "
            "These scheduling commands do not approve pending synchronized changes."
        ),
        args_hint=(
            "<check|status|setup|answer|delete|approve|recover|cancel|"
            "schedule-status|schedule-approve|schedule-stop> [arguments]"
        ),
    )

    # Publish only after every native registration above succeeded.
    _scheduled_contexts[tool_handler] = ctx
