"""Fresh native enablement gate for scheduled profile synchronization."""


def require_scheduled_plugin_enabled():
    """Reject scheduled work unless the effective native policy still enables it."""
    try:
        from hermes_cli.config import load_config_readonly

        config = load_config_readonly()
    except Exception:
        raise ValueError("Cannot read native plugin policy") from None
    if type(config) is not dict or type(config.get("plugins")) is not dict:
        raise ValueError("Invalid native plugin policy")
    plugins = config["plugins"]
    enabled, disabled = plugins.get("enabled"), plugins.get("disabled", [])
    if (
        type(enabled) is not list
        or type(disabled) is not list
        or any(type(name) is not str for name in enabled + disabled)
    ):
        raise ValueError("Invalid native plugin policy")
    if "profile-sync" not in enabled or "profile-sync" in disabled:
        raise ValueError("Scheduled profile sync is disabled")


def scheduled_opt_in_enabled():
    """Classify known disabled ticks before discovery; malformed policy errors.

    A missing setting is the documented false default, not an inference or a
    reason to emit a new native failure alert on every scheduled occurrence.
    """
    from hermes_cli.config import load_config_readonly

    config = load_config_readonly()
    if type(config) is not dict or type(config.get("plugins", {})) is not dict:
        raise ValueError("Cannot classify scheduled policy")
    plugins = config.get("plugins", {})
    enabled, disabled = plugins.get("enabled", []), plugins.get("disabled", [])
    if (
        type(enabled) is not list
        or type(disabled) is not list
        or any(type(name) is not str for name in enabled + disabled)
    ):
        raise ValueError("Invalid native plugin policy")
    if "profile-sync" not in enabled or "profile-sync" in disabled:
        return False
    entries = plugins.get("entries", {})
    if type(entries) is not dict:
        raise ValueError("Invalid plugin settings")
    entry = entries.get("profile-sync", {})
    if type(entry) is not dict:
        raise ValueError("Invalid plugin settings")
    settings, legacy = entry.get("settings", {}), entry.get("config", {})
    if type(settings) is not dict or type(legacy) is not dict:
        raise ValueError("Invalid plugin settings")
    opt_in = settings.get("scheduled-enabled", legacy.get("scheduled-enabled", False))
    if type(opt_in) is not bool:
        raise ValueError("Scheduled opt-in must be boolean")
    return opt_in
