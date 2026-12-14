"""Profile-local supervised no-agent scheduled sync for Profile Sync."""

import importlib
import importlib.util
import sys
from pathlib import Path


def _main():
    # Reject arguments before importing the sync package or accessing a profile.
    if len(sys.argv) != 1:
        print("Profile Sync scheduled check takes no arguments.", file=sys.stderr)
        return 2
    try:
        from hermes_constants import get_hermes_home

        # Use only dependencies of the interpreter selected by Hermes. Never
        # borrow site-packages from an unrelated Python or install at runtime.
        if importlib.util.find_spec("yaml") is None:
            print(
                "Profile Sync scheduled check blocked: PyYAML is unavailable in the "
                "scheduler interpreter.",
                file=sys.stderr,
            )
            return 1
        home = Path(get_hermes_home())
        if not home.is_absolute() or ".." in home.parts:
            raise ValueError
        plugin = home / "plugins" / "profile-sync"
        package_dir = plugin / "src" / "hermes_agent_sync"
        if plugin.is_dir():
            spec = importlib.util.spec_from_file_location(
                "_profile_sync_cron",
                package_dir / "__init__.py",
                submodule_search_locations=[str(package_dir)],
            )
            if spec is None or spec.loader is None:
                raise ImportError
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return importlib.import_module("_profile_sync_cron.scheduled_worker").main([])
        return importlib.import_module("hermes_agent_sync.scheduled_worker").main([])
    except Exception:
        print("Profile Sync scheduled check blocked; inspect profile sync status.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_main())
