#!/usr/bin/env python3
"""Prepare the pinned, isolated Hermes test runtime through official PM activation.

Run from any directory: python3 scripts/setup-hermes-tests.py
Recheck without provisioning: python3 scripts/setup-hermes-tests.py --check
All downloaded source, tools, caches and user state stay in .scratch/hermes-runtime.
No providers, profile creation, shell setup, services, or pip/uv mutation are used.
The generated env.sh selects this checkout for the repository's native probes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / ".scratch" / "hermes-runtime"
SOURCE = ROOT / "source"
LOCK = REPO / "tests" / "hermes-runtime.lock.json"


def run(args: list[str], env: dict[str, str], *, capture: bool = False) -> str:
    result = subprocess.run(
        args,
        cwd=SOURCE if SOURCE.exists() else REPO,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else ""


def isolated_environment() -> dict[str, str]:
    # Deliberately do not inherit credentials, proxy settings, Python packages,
    # profile selectors, Git config, provider endpoints or an activated venv.
    paths = {
        "HOME": "user-home",
        "HERMES_HOME": "home",
        "HERMES_RUNTIME_DIR": "home/tools",
        "XDG_CONFIG_HOME": "xdg-config",
        "XDG_CACHE_HOME": "xdg-cache",
        "XDG_DATA_HOME": "xdg-data",
        "TMPDIR": "tmp",
        "UV_CACHE_DIR": "uv-cache",
        "UV_PYTHON_INSTALL_DIR": "bootstrap-python",
    }
    env = {name: str(ROOT / path) for name, path in paths.items()}
    env.update(
        PATH="/usr/local/bin:/usr/bin:/bin",
        LANG="C.UTF-8",
        TZ="UTC",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_TERMINAL_PROMPT="0",
        PYTHONNOUSERSITE="1",
        PIP_CONFIG_FILE="/dev/null",
    )
    return env


def verify_source(lock: dict, env: dict[str, str]) -> None:
    actual = run(["git", "rev-parse", "HEAD"], env, capture=True)
    if actual != lock["commit"]:
        raise ValueError(f"Hermes HEAD differs from lock: {actual}")
    # Refuse modified tracked source rather than resetting anyone's work.
    if run(["git", "status", "--porcelain", "--untracked-files=no"], env, capture=True):
        raise ValueError("Hermes source has tracked modifications; refusing to overwrite")
    for name, expected in lock["source_sha256"].items():
        actual = hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Hermes source hash mismatch: {name}")


def bootstrap_python() -> str:
    candidates = sorted((ROOT / "home" / "tools").glob("python-*/bin/python3"))
    if not candidates:
        raise ValueError("No PM-managed Python; run setup without --check first")
    return str(candidates[0])


def check_runtime(lock: dict, env: dict[str, str]) -> dict:
    composed = json.loads(
        run([bootstrap_python(), "-m", "pm.environments", "--format", "json"], env, capture=True)
    )
    # PM composition is local installed-state discovery, not dependency mutation.
    selected_env = {**env, **composed}
    discovery = (
        "import json; from pathlib import Path; "
        "from pm.environments import committed_venv,venv_python; "
        "from pm.testenv import testenv_python; "
        "r=Path.cwd(); print(json.dumps({'runtime_python':str(venv_python(committed_venv(r))),"
        "'test_python':str(testenv_python(r))}))"
    )
    selected = json.loads(run([bootstrap_python(), "-c", discovery], selected_env, capture=True))
    for name in ("runtime_python", "test_python"):
        path = Path(selected[name])
        if not path.is_file() or not path.is_relative_to(ROOT):
            raise ValueError(f"PM selected no isolated {name}: {path}")
    probe = (
        "import json,sys; import cli,run_agent,gateway.run,hermes_cli.main; "
        "from cli import HermesCLI; from tools.registry import registry; "
        "print(json.dumps({'python_version':sys.version.split()[0],"
        "'hermes_cli_class':HermesCLI.__name__,'cli_path':cli.__file__}))"
    )
    imported = json.loads(
        run([selected["runtime_python"], "-c", probe], selected_env, capture=True).splitlines()[-1]
    )
    # Version/help use the actual CLI launcher; neither starts a conversation.
    version = run([selected["runtime_python"], "hermes", "--version"], selected_env, capture=True)
    help_text = run([selected["runtime_python"], "hermes", "--help"], selected_env, capture=True)
    if "hermes" not in help_text.lower():
        raise ValueError("Hermes CLI help did not identify Hermes")
    run(
        [selected["test_python"], "-c", "import pytest; print('PM test dependencies import OK')"],
        {**selected_env, "PYTHONPATH": str(SOURCE)},
    )
    return {
        "source": str(SOURCE),
        "commit": lock["commit"],
        "release": lock["release"],
        **selected,
        **imported,
        "cli_version_output": version,
        "source_sha256": lock["source_sha256"],
        "environment": selected_env,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only; never download or sync")
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text())
    if not re.fullmatch(r"[0-9a-f]{40}", lock["commit"]):
        raise ValueError("lock commit must be a complete Git SHA")
    if lock["repository"] != "https://github.com/NousResearch/hermes-agent.git":
        raise ValueError("lock repository must be the official public source")
    env = isolated_environment()
    if not args.check:
        ROOT.mkdir(parents=True, exist_ok=True)
        for value in env.values():
            if value.startswith(str(ROOT) + os.sep):
                Path(value).mkdir(parents=True, exist_ok=True)
        if not SOURCE.exists():
            run(["git", "init", str(SOURCE)], env)
            run(["git", "fetch", "--depth=1", lock["repository"], lock["commit"]], env)
            run(["git", "checkout", "--detach", "FETCH_HEAD"], env)
    verify_source(lock, env)
    if not args.check:
        # Official developer workflow. This release's activation also provisions
        # PM's isolated dev+test environment (no separate raw installer needed).
        run(["bash", "--noprofile", "--norc", "-c", "source ./activate"], env)
    result = check_runtime(lock, env)
    selected_env = result.pop("environment")
    if not args.check:
        exports = {
            **selected_env,
            "HERMES_TEST_RUNTIME": str(SOURCE),
            "HERMES_TEST_PYTHON": result["test_python"],
            "HERMES_RUNTIME_PYTHON": result["runtime_python"],
        }
        (ROOT / "env.sh").write_text(
            "# Generated isolated Hermes test environment; source in a subshell.\n"
            + "\n".join(f"export {k}={shlex.quote(v)}" for k, v in sorted(exports.items()))
            + "\n"
        )
        (ROOT / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Hermes test setup failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
