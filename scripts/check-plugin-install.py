#!/usr/bin/env python3
"""Cold directory-plugin/PM acceptance in two disposable profiles.

Run python3 scripts/check-plugin-install.py after setup-hermes-tests.py.
This places the exact checkout's directory plugin, then invokes ordinary CLI
`plugins enable` (real PM resolution/build/install), list readback and Doctor.
It does not test the Git URL clone installer. Network is allowed for PM packages
and native catalog checks; no provider, sync, service or capability grants run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNTIME = REPO / ".scratch/hermes-runtime"


def profile_environment(root: Path, runtime: Path) -> dict[str, str]:
    paths = {
        "HOME": root / "user-home",
        "HERMES_HOME": root / "profile",
        "XDG_CONFIG_HOME": root / "xdg-config",
        "XDG_CACHE_HOME": root / "xdg-cache",
        "XDG_DATA_HOME": root / "xdg-data",
        "TMPDIR": root / "tmp",
        "HERMES_RUNTIME_DIR": runtime / "home/tools",
        "UV_CACHE_DIR": runtime / "uv-cache",
        "UV_PYTHON_INSTALL_DIR": runtime / "bootstrap-python",
    }
    env = {k: str(v) for k, v in paths.items()}
    env.update(
        PATH="/usr/local/bin:/usr/bin:/bin",
        LANG="C.UTF-8",
        TZ="UTC",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_TERMINAL_PROMPT="0",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PIP_CONFIG_FILE="/dev/null",
        PYTHONPATH=str(runtime / "source"),
    )
    return env


def require_enabled(returncode: int, rows: list[dict]) -> dict:
    records = [r for r in rows if isinstance(r, dict) and r.get("name") == "profile-sync"]
    if returncode != 0 or len(records) != 1 or records[0].get("status") != "enabled":
        raise ValueError(f"CLI/PM enabled readback failed: exit={returncode}, records={records!r}")
    return records[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_package_origin(package: Path, selected: Path, expected: str) -> Path:
    # PM deliberately installs from its immutable workspace snapshot, not the
    # mutable plugins directory. Accept only this selected generation's bytes.
    package = package.resolve(strict=True)
    generation = selected.parent.parent.parent.resolve(strict=True)
    if not package.is_relative_to(generation):
        raise ValueError(f"Foreign PM package origin: {package}")
    if sha256(package) != expected:
        raise ValueError(f"PM package hash mismatch: {package}")
    return package


def primary_state(runtime: Path) -> dict[str, str]:
    home = runtime / "home"
    paths = [home / "config.yaml", home / ".env", home / "active_profile"]
    paths += list((home / "installs").glob("*/facts.json"))
    return {str(p): sha256(p) for p in paths if p.is_file()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        type=Path,
        default=RUNTIME,
        help="setup-hermes-tests.py runtime root (contains receipt.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new, empty evidence directory (default: unique install-acceptance/run-*)",
    )
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per CLI/PM command")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    base = runtime / "install-acceptance"
    base.mkdir(parents=True, exist_ok=True)
    output = (
        args.output.absolute() if args.output else Path(tempfile.mkdtemp(prefix="run-", dir=base))
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("--output must be empty; refusing to reuse a warm profile")
    result = {
        "status": "failed",
        "mode": "directory-plugin-cli-enable-pm",
        "output": str(output),
        "profiles": [],
        "commands": [],
        "provider_calls": 0,
        "capability_grants": False,
        "network": "PM packages and native catalog checks permitted",
    }
    source = runtime / "source"
    protected = primary_state(runtime)
    lock = json.loads((REPO / "tests/hermes-runtime.lock.json").read_text())
    env_check = profile_environment(output / "source-check", runtime)
    for key in ("HOME", "HERMES_HOME", "TMPDIR"):
        Path(env_check[key]).mkdir(parents=True, exist_ok=True)

    def command(label, argv, env):
        proc = subprocess.run(
            argv,
            cwd=source,
            env=env,
            capture_output=True,
            text=True,
            timeout=args.timeout,
            stdin=subprocess.DEVNULL,
        )
        (output / f"{label}.stdout.log").write_text(proc.stdout)
        (output / f"{label}.stderr.log").write_text(proc.stderr)
        result["commands"].append({"label": label, "argv": argv, "returncode": proc.returncode})
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{label}: exit {proc.returncode}", flush=True)
        return proc

    try:
        # Independently check the pinned tracked core; never reset or edit it.
        actual = command("source-head", ["git", "rev-parse", "HEAD"], env_check)
        dirty = command(
            "source-status", ["git", "status", "--porcelain", "--untracked-files=no"], env_check
        )
        if (
            actual.returncode
            or actual.stdout.strip() != lock["commit"]
            or dirty.returncode
            or dirty.stdout.strip()
        ):
            raise ValueError("Pinned Hermes source is missing, modified or at the wrong commit")
        for name, expected in lock["source_sha256"].items():
            if sha256(source / name) != expected:
                raise ValueError(f"Pinned source hash mismatch: {name}")
        receipt = json.loads((runtime / "receipt.json").read_text())
        if receipt["source"] != str(source) or receipt["commit"] != lock["commit"]:
            raise ValueError("Runtime receipt does not match pinned source")
        python = receipt["runtime_python"]
        result["runtime"] = {
            "source": str(source),
            "commit": lock["commit"],
            "release": lock["release"],
            "source_sha256": lock["source_sha256"],
        }
        names = [
            "__init__.py",
            "plugin.yaml",
            "pyproject.toml",
            "README.md",
            "MANIFEST.in",
            "LICENSE",
        ]
        # Capture just distributable build inputs, never .git, private notes or live data.
        files = [REPO / n for n in names if (REPO / n).is_file()]
        for directory in ("src", "scripts", "tests"):
            files += [
                p
                for p in (REPO / directory).rglob("*")
                if p.is_file()
                and "__pycache__" not in p.parts
                and not any(x.endswith(".egg-info") for x in p.parts)
                and p.suffix != ".pyc"
            ]
        if (REPO / "DEVELOPMENT.md").exists():
            files.append(REPO / "DEVELOPMENT.md")
        hashes = {str(p.relative_to(REPO)): sha256(p) for p in files}
        result["package_input_sha256"] = hashes
        result["manifest_sha256"] = hashes["plugin.yaml"]
        profiles = []
        discover = (
            "import json; from pathlib import Path; "
            "from pm.environments import committed_venv,venv_python; "
            "v=committed_venv(Path.cwd()); "
            "print(json.dumps({'selected_python':str(venv_python(v)) if v else None}))"
        )
        for name in ("alpha", "beta"):
            root = output / name
            env = profile_environment(root, runtime)
            for key in (
                "HOME",
                "HERMES_HOME",
                "TMPDIR",
                "XDG_CONFIG_HOME",
                "XDG_CACHE_HOME",
                "XDG_DATA_HOME",
            ):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            home = Path(env["HERMES_HOME"])
            target = home / "plugins/profile-sync"
            before = command(f"{name}-cold-selection", [python, "-c", discover], env)
            if before.returncode or json.loads(before.stdout)["selected_python"] is not None:
                raise ValueError(f"{name} was not a cold PM selection")
            if (home / "config.yaml").exists():
                raise ValueError("Cold profile unexpectedly already has a config")
            for path in files:
                relative = path.relative_to(REPO)
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                if sha256(destination) != hashes[str(relative)]:
                    raise ValueError(f"Package copy mismatch: {relative}")
            cli = [python, "-m", "hermes_cli.main"]
            # Not a config.enabled fixture: this normal CLI invokes admission and real PM.
            enable = command(f"{name}-enable", [*cli, "plugins", "enable", "profile-sync"], env)
            listed = command(
                f"{name}-list", [*cli, "plugins", "list", "--no-bundled", "--json"], env
            )
            record = require_enabled(enable.returncode, json.loads(listed.stdout))
            if listed.returncode:
                raise ValueError("Plugin list failed")
            selected = command(f"{name}-selection", [python, "-c", discover], env)
            chosen = json.loads(selected.stdout)["selected_python"]
            if selected.returncode or not chosen or not Path(chosen).is_relative_to(root):
                raise ValueError("PM did not select a profile-owned environment")
            probe = (
                "import json,sys,yaml,importlib.metadata as m; from pathlib import Path; "
                "import hermes_agent_sync.plugin as p; "
                "from hermes_cli.config import load_config; c=load_config(); "
                "print(json.dumps({'python':sys.executable,'prefix':sys.prefix,"
                "'yaml':yaml.__file__,'yaml_version':m.version('PyYAML'),"
                "'package':p.__file__,'package_version':m.version('hermes-agent-sync'),"
                "'config':c.get('plugins',{})}))"
            )
            imported = command(f"{name}-imports", [chosen, "-c", probe], env)
            if imported.returncode:
                raise ValueError(f"{name} selected environment imports failed")
            info = json.loads(imported.stdout.strip().splitlines()[-1])
            if not Path(info["yaml"]).is_relative_to(Path(chosen).parent.parent):
                raise ValueError("PyYAML came from outside the selected environment")
            package = require_package_origin(
                Path(info["package"]), Path(chosen), hashes["src/hermes_agent_sync/plugin.py"]
            )
            package_root = package.parents[2]
            for rel, expected in hashes.items():
                if rel.startswith("src/") and sha256(package_root / rel) != expected:
                    raise ValueError(f"PM package source mismatch: {rel}")
            if "profile-sync" not in info["config"].get("enabled", []):
                raise ValueError("Enabled config readback is missing profile-sync")
            if info["package_version"] != "0.1.0.dev0" or not info["yaml_version"].startswith("6."):
                raise ValueError("Installed package versions differ from declarations")
            doctor = command(
                f"{name}-doctor", [*cli, "plugins", "doctor", "profile-sync", "--ci"], env
            )
            if doctor.returncode or "OK: runtime discovery" not in doctor.stdout:
                raise ValueError(f"{name} native Doctor did not pass")
            # A harmless, profile-only setting; never configure a model or data URL.
            setting = "plugins.entries.profile-sync.settings.install-acceptance-marker"
            changed = command(f"{name}-config-set", [*cli, "config", "set", setting, name], env)
            if changed.returncode:
                raise ValueError("Profile config set failed")
            profiles.append((name, env, chosen, cli))
            result["profiles"].append(
                {
                    "name": name,
                    "home": str(home),
                    "cold_selection": True,
                    "enabled_record": record,
                    "selected_python": chosen,
                    "imports": info,
                    "doctor_passed": True,
                    "installed_manifest_sha256": sha256(target / "plugin.yaml"),
                }
            )
        for name, env, _chosen, cli in profiles:
            readback = command(
                f"{name}-config-isolation",
                [
                    *cli,
                    "config",
                    "get",
                    "plugins.entries.profile-sync.settings.install-acceptance-marker",
                ],
                env,
            )
            if readback.returncode or readback.stdout.strip() != name:
                raise ValueError(f"{name} profile config leaked or did not persist")
            for rel, expected in hashes.items():
                if sha256(Path(env["HERMES_HOME"]) / "plugins/profile-sync" / rel) != expected:
                    raise ValueError(f"Installed package changed: {name}/{rel}")
        result["profile_config_isolation"] = True
        final = command(
            "source-final-status",
            ["git", "status", "--porcelain", "--untracked-files=no"],
            env_check,
        )
        if final.returncode or final.stdout.strip():
            raise ValueError("Hermes core source changed during acceptance")
        if primary_state(runtime) != protected:
            raise ValueError("Primary runtime home selection/config changed")
        result["primary_state_unchanged"] = True
        result["primary_state_sha256"] = protected
        result["status"] = "passed"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
        print(f"Installation acceptance failed: {exc}", file=sys.stderr)
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "result": str(output / "result.json")}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
