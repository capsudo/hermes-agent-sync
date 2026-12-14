# Development

Run these commands from the repository root inside the Codespace. The same setup works in a Linux development environment with Python 3.11 or newer, Git, Bash, curl and working user/network namespaces (`unshare`). No Hermes Cloud instance, existing Hermes installation, provider login or gateway service is required.

Normal plugin installation and use are described in [README.md](README.md).

## Prepare a fresh checkout

Create the project's development environment, then prepare the pinned Hermes runtime:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
python3 scripts/setup-hermes-tests.py
```

The setup script fetches official Hermes source at the full commit recorded in `tests/hermes-runtime.lock.json`, verifies its source hashes, and runs Hermes's supported PM activation workflow. PM prepares the application interpreter and a separate test interpreter. The script does not install services, configure providers or modify the shell profile.

Source, tools, dependency environments, temporary homes and caches stay under `.scratch/hermes-runtime/`. Setup can be repeated without recreating an unchanged installation. To verify the existing setup:

```bash
python3 scripts/setup-hermes-tests.py --check
```

`receipt.json` in that directory records the selected interpreters and source revision. Tests discover those paths automatically; no machine-specific interpreter path needs to be copied into a command. Setup also writes `env.sh` for diagnostics. If it is needed, source it inside a subshell because it deliberately changes HOME and related environment variables.

> [!NOTE]
> Setup needs network access and free disk space for the pinned tools and dependencies. Browser/computer-use features are not needed for these plugin tests; an optional computer-use library warning is separate from a failed required runtime setup. Do not install packages into Hermes's selected environment with pip or uv; use the supported PM workflow.

## Run development checks

The ordinary suite uses disposable profiles, local Git repositories and artificial model replies:

```bash
mkdir -p .scratch
TMPDIR="$PWD/.scratch" .venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
TMPDIR="$PWD/.scratch" .venv/bin/python -m build
```

The ordinary suite can skip host-dependent report tests. Run the native checks below to exercise those tests against the pinned Hermes runtime; their runner rejects skips rather than counting them as a passing native run.

## Run native integration checks

Supply the plugin's declared PyYAML dependency from the project development environment. Derive its location instead of hardcoding a Python-version-specific directory:

```bash
DEPS=$(.venv/bin/python -c 'from pathlib import Path; import yaml; print(Path(yaml.__file__).resolve().parent.parent)')
python3 scripts/run-native-tests.py --deps "$DEPS"
```

The runner selects the PM-managed test interpreter from the setup receipt. It clears inherited credentials, isolates HOME, profile and Git configuration, and runs inside a kernel network namespace. It requires namespace isolation and fails if that isolation or a probe fails. Native report tests and manual, scheduled, cancellation/restart and two-profile probes use real Hermes functions, artificial model replies and local-file Git only.

Logs and JSON verdicts remain under `.scratch/native-tests/`. Bot Chat owner discovery and final prompt submission are explicit fixtures; these checks do not certify real Desktop transport or provider reasoning.

### Check a noneditable wheel

Install the built plugin wheel into a separate project test environment, not into the Hermes runtime. Then run the same native checks against that package:

```bash
python3 -m venv .scratch/wheel-plugin
.scratch/wheel-plugin/bin/python -m pip install --no-deps dist/hermes_agent_sync-0.1.0.dev0-py3-none-any.whl
WHEEL_SITE=$(.scratch/wheel-plugin/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
python3 scripts/run-native-tests.py --deps "$DEPS" --wheel-site "$WHEEL_SITE"
```

The installation probe checks that the plugin imports from the noneditable package and that two profile contexts remain separate. The earlier run without `--wheel-site` covers source-directory loading.

## Check native installation and dependency admission

Run the separate installation acceptance command:

```bash
python3 scripts/check-plugin-install.py
```

This check uses the real Hermes CLI and PM to enable the plugin in disposable profiles under `.scratch/hermes-runtime/`. It verifies the enabled state and selected dependencies by reading them back; an installer exit code or a passing doctor check alone is not success. Package preparation can use the network. It does not configure a model, create a schedule, start a gateway, or transfer profile data.

## Reuse and cleanup

The scripts and runtime lock are part of the repository and source distribution. A fresh Codespace can reproduce the setup without accessing another machine. Keep the runtime pin deliberate rather than running the Hermes updater inside the test fixture.

`.scratch/native-tests/` contains generated probe results. `.scratch/hermes-runtime/` contains the downloaded runtime and disposable installation state; removing it requires running setup again. Neither directory is source or personal profile data. Preserve `.private/`, the Git index and uncommitted work when cleaning test artifacts.
