"""Native Hermes tool and slash-command registration, with lazy service dispatch."""


def register(ctx):
    """Declare interfaces only; the service owns policy and all runtime effects."""

    def unsupported_messaging():
        try:
            from gateway.session_context import session_is_messaging_surface
        except ImportError:
            return None  # The service's native identity check still fails closed.
        if session_is_messaging_surface():
            import json

            from .native_host import UNSUPPORTED_MESSAGING

            return json.dumps({"status": "error", "message": UNSUPPORTED_MESSAGING})
        return None

    def tool_handler(args, **kwargs):
        blocked = unsupported_messaging()
        if blocked is not None:
            return blocked
        from .integration import SyncService

        return SyncService.from_context(ctx).tool(args)

    def command_handler(raw_args, *, session_id="", session_key="", platform="", source=None):
        if source is None:
            # Native messaging dispatch supplies raw_args only. Session route IDs
            # alone do not prove inbound authorization; never synthesize source.
            blocked = unsupported_messaging()
            if blocked is not None:
                return blocked
        from .integration import SyncService

        return SyncService.from_context(ctx).command(
            raw_args,
            session_id=session_id,
            session_key=session_key,
            platform=platform,
            source=source,
        )

    ctx.register_tool(
        name="profile_sync",
        toolset="profile-sync",
        schema={
            "name": "profile_sync",
            "description": (
                "Check profile changes, inspect a pending review, answer a review question, "
                "or cancel. This tool never applies changes or grants consent; "
                "use /profile-sync for trusted human approval in native CLI/TUI/Desktop. "
                "Messaging is unsupported: no trusted inbound source capability."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["check", "status", "answer", "cancel"]},
                    "pending_id": {"type": "string"},
                    "answer": {"type": "string"},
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
            "Review profile changes in attended native CLI/TUI/Desktop. "
            "Messaging is unsupported: no trusted inbound source capability."
        ),
        args_hint="<check|status|answer|cancel|approve> [arguments]",
    )
