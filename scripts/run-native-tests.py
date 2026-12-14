#!/usr/bin/env python3
"""Run real installed-Hermes offline probes inside a credential-free network namespace.

Prepare with setup-hermes-tests.py first. Logs and JSON verdicts remain under
.scratch/native-tests/<run>; no providers, remote Git or live profiles are used.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from native_runtime import isolated_env, runtime_python, runtime_source, runtime_stamp  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--deps", type=Path, help="explicit compatible plugin dependency site (e.g. PyYAML)"
    )
    parser.add_argument("--wheel-site", type=Path, help="optional fresh noneditable plugin install")
    args = parser.parse_args()
    try:
        source = runtime_source()
        python = runtime_python()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    base = ROOT / ".scratch/native-tests"
    base.mkdir(parents=True, exist_ok=True)
    output = (
        args.output.absolute() if args.output else Path(tempfile.mkdtemp(prefix="run-", dir=base))
    )
    output.mkdir(parents=True, exist_ok=True)
    env = isolated_env(output / "isolation", source, python)
    deps = args.deps.absolute() if args.deps else source
    if args.deps:
        env["PYTHONPATH"] += os.pathsep + str(deps)
        env["HERMES_TEST_DEPS"] = str(deps)
    unshare = shutil.which("unshare")
    if not unshare:
        print(
            "Native tests require Linux unshare user/network namespaces; "
            "refusing an unisolated run.",
            file=sys.stderr,
        )
        return 2
    sandbox = [unshare, "--user", "--map-root-user", "--net", "--fork"]
    check = subprocess.run(
        [
            *sandbox,
            python,
            "-c",
            "import socket; s=socket.socket(); code=s.connect_ex(('1.1.1.1',443)); "
            "assert code in (101,100), code; "
            "import hermes_cli.plugins, yaml, pytest; print('isolated-runtime-ready')",
        ],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    (output / "preflight.stdout.log").write_text(check.stdout)
    (output / "preflight.stderr.log").write_text(check.stderr)
    if check.returncode:
        print(
            f"Native runtime/network namespace preflight failed; see {output}.\n{check.stderr}",
            file=sys.stderr,
        )
        return 2
    # unittest counts skips as success; use a strict programmatic suite that rejects every skip.
    suite_code = (
        "import sys, unittest; "
        "suite=unittest.TestSuite(unittest.defaultTestLoader.discover('tests', pattern=p) "
        "for p in ('test_cron_report.py','test_report_delivery.py')); "
        "r=unittest.TextTestRunner(verbosity=2).run(suite); "
        "sys.exit(0 if r.wasSuccessful() and not r.skipped and r.testsRun else 1)"
    )
    commands = [("native-report-units", [python, "-c", suite_code])]
    for name in ("manual", "scheduled", "scheduled_lifetime", "installation"):
        command = [python, str(ROOT / f"tests/native_{name}_probe.py"), str(ROOT)]
        if name in ("scheduled", "scheduled_lifetime", "installation"):
            command.append(str(deps))  # optional explicit plugin dependency layer
        if name == "installation" and args.wheel_site:
            command.append(str(args.wheel_site.absolute()))
        commands.append((name, command))
    result = {
        "runtime": runtime_stamp(source),
        "python": python,
        "network": "kernel-user-net-namespace",
        "artificial_llm_only": True,
        "local_git_only": True,
        "results": [],
    }
    for name, command in commands:
        try:
            proc = subprocess.run(
                [*sandbox, *command], cwd=ROOT, env=env, capture_output=True, text=True, timeout=360
            )
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, stderr, rc = exc.stdout or b"", exc.stderr or b"", 124
            stdout = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
            stderr = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        (output / f"{name}.stdout.log").write_text(stdout)
        (output / f"{name}.stderr.log").write_text(stderr)
        verdict = {"name": name, "returncode": rc}
        if name != "native-report-units" and rc == 0:
            try:
                verdict["evidence"] = json.loads(stdout.strip().splitlines()[-1])
                if verdict["evidence"].get("status") != "passed":
                    verdict["returncode"] = 1
            except (ValueError, IndexError):
                verdict["returncode"] = 1
                verdict["error"] = "Probe did not produce its passing JSON verdict"
        result["results"].append(verdict)
        result["status"] = (
            "passed" if all(v["returncode"] == 0 for v in result["results"]) else "failed"
        )
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{name}: {'passed' if verdict['returncode'] == 0 else 'FAILED'}", flush=True)
    print(json.dumps({"status": result["status"], "logs": str(output)}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
