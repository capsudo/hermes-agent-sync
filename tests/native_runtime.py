"""Discovery shared by offline native probes; never search a live profile or host install."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDANCE = "Run scripts/setup-hermes-tests.py; set HERMES_TEST_RUNTIME and HERMES_TEST_PYTHON."


def runtime_source(value=None):
    candidate = (
        Path(
            value
            or os.environ.get("HERMES_TEST_RUNTIME")
            or ROOT / ".scratch/hermes-runtime/source"
        )
        .expanduser()
        .absolute()
    )
    required = ("hermes_cli/plugins.py", "hermes_constants.py")
    if not all((candidate / name).is_file() for name in required):
        raise RuntimeError(
            f"HERMES_TEST_RUNTIME is not a Hermes source tree: {candidate}. {GUIDANCE}"
        )
    return candidate.resolve()


def runtime_python(value=None):
    explicit = value or os.environ.get("HERMES_TEST_PYTHON")
    if explicit:
        candidates = [Path(explicit).expanduser().absolute()]
    else:
        source = runtime_source()
        receipt = source.parent / "receipt.json"
        candidates = []
        if receipt.is_file():
            metadata = json.loads(receipt.read_text())
            if metadata.get("source") == str(source) and metadata.get("test_python"):
                candidates.append(Path(metadata["test_python"]))
        candidates += [source / ".venv/bin/python", source.parent / "venv/bin/python"]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            # Do not resolve symlinks: a venv executable's spelling selects its site-packages.
            return str(candidate)
    raise RuntimeError(f"HERMES_TEST_PYTHON is unavailable: {candidates}. {GUIDANCE}")


def bootstrap(value=None):
    source = runtime_source(value)
    sys.path.insert(0, str(source))
    os.environ["HERMES_TEST_RUNTIME"] = str(source)
    os.environ["HERMES_TEST_PYTHON"] = sys.executable
    return source


def available_runtime():
    try:
        source = runtime_source()
    except RuntimeError:
        return False
    sys.path.insert(0, str(source))
    return True


def runtime_stamp(source=None):
    source = runtime_source(source)
    stamp = source / "install-stamp.json"
    if stamp.is_file():
        return json.loads(stamp.read_text())
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
        env={
            "PATH": os.defpath,
            "HOME": str(source.parent),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        },
    )
    return {"source": str(source), "commit": result.stdout.strip(), "kind": "public-source-git"}


def isolated_env(root, source=None, python=None):
    root = Path(root).absolute()
    for name in ("home", "profile", "tmp", "xdg-config", "xdg-cache", "xdg-data"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.pathsep.join(
            dict.fromkeys(
                [
                    str(Path(runtime_python(python)).parent),
                    str(Path(shutil.which("git") or "/usr/bin/git").parent),
                    "/usr/bin",
                    "/bin",
                ]
            )
        ),
        "HOME": str(root / "home"),
        "USERPROFILE": str(root / "home"),
        "HERMES_HOME": str(root / "profile"),
        "TMPDIR": str(root / "tmp"),
        "XDG_CONFIG_HOME": str(root / "xdg-config"),
        "XDG_CACHE_HOME": str(root / "xdg-cache"),
        "XDG_DATA_HOME": str(root / "xdg-data"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ALLOW_PROTOCOL": "file",
        "HERMES_TEST_RUNTIME": str(runtime_source(source)),
        "HERMES_TEST_PYTHON": runtime_python(python),
        "PYTHONPATH": os.pathsep.join(
            [str(runtime_source(source)), str(ROOT / "src"), str(ROOT / "tests")]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "TZ": "UTC",
        "LANG": "C.UTF-8",
        "HERMES_NATIVE_REPORT_PROBES": "1",
    }
    return env
