"""Directory-plugin bridge for Hermes' profile-isolated import namespace.

Load the checkout's src package under this directory module, never a globally
installed copy. Hermes evicts the complete namespace on reload.
"""

import importlib.util
import sys
from pathlib import Path


def register(ctx):
    """Register this checkout without modifying the interpreter's search path."""
    package_name = f"{__name__}._sync"
    package_dir = Path(__file__).resolve().parent / "src" / "hermes_agent_sync"
    if package_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            package_name,
            package_dir / "__init__.py",
            submodule_search_locations=[str(package_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError("Cannot load the Profile Sync package from this plugin directory")
        package = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = package
        try:
            spec.loader.exec_module(package)
        except BaseException:
            sys.modules.pop(package_name, None)
            raise
    from importlib import import_module

    import_module(f"{package_name}.plugin").register(ctx)
