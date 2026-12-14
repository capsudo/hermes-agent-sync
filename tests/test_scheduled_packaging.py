"""Offline, noneditable distribution tests for the profile-local cron wrapper.

Hermes is not a project dependency. These tests supply a minimal hermes_constants
host seam and exercise the script with fresh interpreters, not a live scheduler.
"""

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(args, *, cwd, env=None):
    return subprocess.run(
        list(map(str, args)), cwd=cwd, env=env, capture_output=True, text=True, timeout=120
    )


def ok(args, *, cwd, env=None):
    result = run(args, cwd=cwd, env=env)
    assert result.returncode == 0, f"{result.args}\n{result.stdout}\n{result.stderr}"
    return result


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("offline-distribution")
    # Build a copy so setuptools cannot write build artifacts into the checkout.
    source = root / "source"
    shutil.copytree(
        ROOT,
        source,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv",
            ".scratch",
            ".pytest_cache",
            ".ruff_cache",
            "__pycache__",
            "build",
            "dist",
            "*.egg-info",
        ),
    )
    out = root / "dist"
    out.mkdir()
    env = dict(os.environ, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    ok([sys.executable, "-m", "build", "--no-isolation", "--outdir", out], cwd=source, env=env)
    wheels = list(out.glob("hermes_agent_sync-*.whl"))
    sdists = list(out.glob("hermes_agent_sync-*.tar.gz"))
    assert len(wheels) == len(sdists) == 1

    # Repack the already-installed PyYAML distribution as a local wheel. This
    # keeps pip offline while retaining a genuinely fresh, noneditable venv.
    dist = importlib.metadata.distribution("PyYAML")
    wheel_meta = dist.read_text("WHEEL")
    assert wheel_meta is not None
    tag = next(line[5:].strip() for line in wheel_meta.splitlines() if line.startswith("Tag: "))
    yaml_wheel = out / f"pyyaml-{dist.version}-{tag}.whl"
    with zipfile.ZipFile(yaml_wheel, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in dist.files or ():
            if "__pycache__" in item.parts or item.suffix == ".pyc":
                continue
            assert not item.is_absolute() and ".." not in item.parts
            file = Path(dist.locate_file(item))
            if file.is_file():
                archive.write(file, str(item))
    return wheels[0], sdists[0], yaml_wheel


def environment(tmp_path, artifacts, *, install_project):
    wheel, _, yaml_wheel = artifacts
    venv = tmp_path / "venv"
    ok([sys.executable, "-m", "venv", venv], cwd=tmp_path)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path / "user"),
        "USERPROFILE": str(tmp_path / "user"),
        "HERMES_HOME": str(tmp_path / "user/.hermes/profiles/test"),
        "XDG_CONFIG_HOME": str(tmp_path / "user/.config"),
        "PIP_NO_INDEX": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ALLOW_PROTOCOL": "file",
    }
    packages = [yaml_wheel] + ([wheel] if install_project else [])
    ok(
        [python, "-m", "pip", "install", "--no-index", "--no-deps", *packages],
        cwd=tmp_path,
        env=env,
    )
    info = ok(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        cwd=tmp_path,
        env=env,
    )
    site = Path(info.stdout.strip())
    # Only the host API is a double; the wrapper and scheduled module are real.
    (site / "hermes_constants.py").write_text(
        "import os\ndef get_hermes_home(): return os.environ['HERMES_HOME']\n"
    )
    # Record actual entry into main, including its filename. This also denies
    # sockets even if an unexpected configuration path tries to use the network.
    (site / "sitecustomize.py").write_text(
        "import os, socket, sys\n"
        "def deny(*args, **kwargs): raise RuntimeError('network forbidden by test')\n"
        "socket.socket.connect = deny\n"
        "socket.socket.connect_ex = deny\n"
        "socket.create_connection = deny\n"
        "socket.getaddrinfo = deny\n"
        "def trace(frame, event, arg):\n"
        "    if event == 'call' and frame.f_code.co_name == 'main' "
        "and frame.f_code.co_filename.endswith('scheduled_worker.py'):\n"
        "        with open(os.environ['TRACE_FILE'], 'w') as stream:\n"
        "            stream.write(frame.f_code.co_filename + '\\n' + "
        "repr(frame.f_locals.get('argv')))\n"
        "    return trace\n"
        "sys.settrace(trace)\n"
    )
    env["TRACE_FILE"] = str(tmp_path / "trace")
    home = Path(env["HERMES_HOME"])
    (home / "scripts").mkdir(parents=True)
    return python, site, home, env


def invoke(python, home, env, tmp_path, script_bytes):
    script = home / "scripts/profile-sync-cron.py"
    script.write_bytes(script_bytes)
    return run([python, script], cwd=tmp_path, env=env)


def reached_main(result, env, expected):
    # An empty disposable profile must fail closed *after* entering actual main.
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert result.stdout == ""
    assert "scheduled check blocked" in result.stderr.lower()
    trace = Path(env["TRACE_FILE"])
    assert trace.exists(), "wrapper never entered scheduled_worker.main"
    origin, argv = trace.read_text().splitlines()
    assert Path(origin).resolve() == expected.resolve()
    assert argv == "[]"


def wrapper_from_wheel(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = [
            name for name in archive.namelist() if name.endswith("/scripts/profile-sync-cron.py")
        ]
        assert len(names) == 1
        return archive.read(names[0])


def test_wheel_wrapper_loads_installed_noneditable_package(tmp_path, artifacts):
    wheel, _, _ = artifacts
    python, site, home, env = environment(tmp_path, artifacts, install_project=True)
    package = site / "hermes_agent_sync"
    assert (package / "scheduled_worker.py").is_file()
    assert not list(site.glob("*hermes*sync*.pth"))
    metadata = list(site.glob("hermes_agent_sync-*.dist-info"))
    assert len(metadata) == 1
    direct_url = json.loads((metadata[0] / "direct_url.json").read_text())
    assert direct_url.get("dir_info", {}).get("editable") is not True
    result = invoke(python, home, env, tmp_path, wrapper_from_wheel(wheel))
    reached_main(result, env, package / "scheduled_worker.py")


def test_directory_plugin_wrapper_loads_profile_package(tmp_path, artifacts):
    _, sdist, _ = artifacts
    python, site, home, env = environment(tmp_path, artifacts, install_project=False)
    plugin = home / "plugins/profile-sync"
    # A directory plugin must ship the bridge, manifest, src package and script
    # together. Construct the installed plugin from the actual source archive.
    import tarfile

    with tarfile.open(sdist, "r:gz") as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts
            relative = Path(*parts[1:])
            if member.isfile() and (
                relative
                in {Path("__init__.py"), Path("plugin.yaml"), Path("scripts/profile-sync-cron.py")}
                or relative.parts[:2] == ("src", "hermes_agent_sync")
            ):
                target = plugin / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source:
                    target.write_bytes(source.read())
    package = plugin / "src/hermes_agent_sync"
    assert (plugin / "__init__.py").is_file() and (plugin / "plugin.yaml").is_file()
    assert (package / "scheduled_worker.py").is_file()
    assert not (site / "hermes_agent_sync").exists()
    result = invoke(
        python, home, env, tmp_path, (plugin / "scripts/profile-sync-cron.py").read_bytes()
    )
    reached_main(result, env, package / "scheduled_worker.py")


def test_directory_package_takes_precedence_over_wheel(tmp_path, artifacts):
    wheel, _, _ = artifacts
    python, site, home, env = environment(tmp_path, artifacts, install_project=True)
    package = home / "plugins/profile-sync/src/hermes_agent_sync"
    shutil.copytree(
        ROOT / "src/hermes_agent_sync", package, ignore=shutil.ignore_patterns("__pycache__")
    )
    assert (site / "hermes_agent_sync/scheduled_worker.py").is_file()
    result = invoke(python, home, env, tmp_path, wrapper_from_wheel(wheel))
    reached_main(result, env, package / "scheduled_worker.py")


def test_missing_scheduled_module_cannot_pass_import_check(tmp_path, artifacts):
    wheel, _, _ = artifacts
    python, site, home, env = environment(tmp_path, artifacts, install_project=True)
    package = site / "hermes_agent_sync"
    (package / "scheduled_worker.py").unlink()
    result = invoke(python, home, env, tmp_path, wrapper_from_wheel(wheel))
    with pytest.raises(AssertionError, match="never entered"):
        reached_main(result, env, package / "scheduled_worker.py")


def test_missing_yaml_is_reported_without_leaking_import_details(tmp_path, artifacts):
    wheel, _, _ = artifacts
    python, site, home, env = environment(tmp_path, artifacts, install_project=True)
    shutil.rmtree(site / "yaml")
    result = invoke(python, home, env, tmp_path, wrapper_from_wheel(wheel))
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        "Profile Sync scheduled check blocked: PyYAML is unavailable in the "
        "scheduler interpreter.\n"
    )
    assert not Path(env["TRACE_FILE"]).exists()


def test_manifest_scheduled_opt_in_defaults_false():
    import yaml

    config = yaml.safe_load((ROOT / "plugin.yaml").read_text())["config_schema"]
    assert config.get("scheduled-enabled", {}).get("default") is False
    assert config["scheduled-enabled"]["type"] == "bool"
