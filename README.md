# Hermes agent sync

Keep Hermes agents in sync by sharing their profile's instructions, preferences, and skills through a private GitHub repository.

**Development status:** Manual and opt-in scheduled sync are implemented. Clean native enablement and two-profile workflows pass disposable Codespace checks against a pinned Hermes runtime. Tests use artificial model replies and local Git; real Desktop/provider deployment remains unverified. The implementation remains unpublished and scheduling defaults to off.

> [!NOTE]
> The plugin synchronizes selected files from each agent’s profile, sessions are not included.<br/>
> Profiles can belong to the same gateway or different gateways, cf. [Terminology](#terminology) and [Setup](#setup).

## What is synced

File selection is configured by [`sync.yaml`](#1-setup-data-repository-with-syncyaml). The default selection includes:

| File | Description |
| --- | --- |
| `SOUL.md` | Agent instructions |
| `memories/USER.md` | User preferences |
| `skills/**` | Skills and supporting files, including newly added skills |

<br/>

> [!TIP]
> Machine notes (`memories/MEMORY.md`), credentials, sessions, and caches should not be synced.

## Getting started

Run installation and configuration commands on the gateway that owns each profile, not just on the Desktop client connected to it. Each participating profile needs a separate Hermes home, plugin configuration and local sync state, even when profiles share a data branch. Never share or copy `plugin-data/profile-sync` between profiles.

Requirements: Python 3.11 or newer in Hermes's interpreter, Git, a configured Hermes model, and noninteractive Git access to the private data repository from each gateway. The current implementation requires POSIX filesystem operations; native Windows is unsupported. Scheduled sync additionally requires Linux `/proc` process identity, native no-agent script supervision and the profile's existing Bot Chat. Linux is the validated host; macOS has not been validated.

### 1. Setup data repository with `sync.yaml`

Synced files are stored in a git repository that should be kept private. Ex. on GitHub:

```bash
gh repo create ACCOUNT/hermes-data --private
```

For each group of profiles that shares content, create a data branch containing `sync.yaml` (at root), listing what to sync. Commit and push this rules file before the first check; an empty repository or missing branch cannot be synchronized. Profiles sharing content use the same branch; independent content uses separate branches.

```yaml
version: 1
skip-symlinks: true
include:
  - SOUL.md
  - memories/USER.md
  - skills/**
exclude:
  - memories/MEMORY.md # Machine-local by default; additional patterns are optional
```

> [!NOTE]
> Symlinks and excluded files are skipped, not treated as deleted.<br/>
> Built-in safety rules also exclude credentials and runtime state.<br/>
> Exclusion patterns override inclusion patterns.

### 2. Install / config

The current implementation is not published. For development acceptance, place an inspected source distribution on the owning gateway and extract it into the selected profile's plugin directory. `PROFILE_HOME` below is that profile's absolute Hermes home; `-p PROFILE` does not change the parent shell's `$HERMES_HOME`. Start with a new destination directory rather than overwriting an existing installation:

```bash
PROFILE_HOME=/absolute/path/to/selected/profile
mkdir -p "$PROFILE_HOME/plugins"
mkdir "$PROFILE_HOME/plugins/profile-sync"
tar -xzf hermes_agent_sync-0.1.0.dev0.tar.gz --strip-components=1 \
  -C "$PROFILE_HOME/plugins/profile-sync"
hermes -p PROFILE plugins enable profile-sync
```

Keep the complete source distribution, including root `__init__.py`, `plugin.yaml`, `pyproject.toml`, `src/` and `scripts/`. A development virtualenv is not required for normal plugin use. Hermes prepares the declared PyYAML dependency through its native package manager; review any security and dependency prompts. Do not install into a managed Hermes runtime with pip or bypass dependency preparation by editing the enabled list.

After the tested implementation is published, each profile can instead install from GitHub:

```bash
hermes -p PROFILE plugins install capsudo/hermes-agent-sync --enable
```

Git installation creates its own checkout from committed content; it does not link to a dirty development checkout. A bare local directory is not a supported `plugins install` source on the tested Hermes build. Installing from GitHub now cannot include the uncommitted implementation.

Then set the data repo URL to use and set up the branch name to sync with (see [Setup](#setup) which explains this):

```bash
hermes -p PROFILE config set plugins.entries.profile-sync.settings.data-repo-url https://github.com/ACCOUNT/hermes-data.git
hermes -p PROFILE config set plugins.entries.profile-sync.settings.data-repo-branch PROFILE
hermes -p PROFILE config set plugins.entries.profile-sync.settings.memory-guard-enabled true
```

Verify the selected profile's actual state, then reload/restart its owning gateway through the host's normal controls before using a newly installed plugin:

```bash
hermes -p PROFILE plugins list --no-bundled --json
hermes -p PROFILE plugins doctor profile-sync --ci
hermes -p PROFILE config get plugins.entries.profile-sync.settings.data-repo-branch
```

> [!TIP]
> Confirm `profile-sync` is enabled, not merely installed: the tested installer can exit successfully while dependency consent or preparation leaves it disabled. A passing doctor check verifies loading/registration, not model access or a completed sync.<br/>
> Every participating profile needs its own repository URL and branch settings. The memory guard opt-in enables mandatory native checks for selected memory files; it does not disable Hermes's approval policy.

### 3. Trigger the sync

Actual syncing of selected files can be done in two ways:

- **Manual sync**: ask Hermes agent (in chat).
- **Scheduled checks**: opt into automatic synchronization at a configured interval, with reports and questions in the profile's existing Bot Chat.

#### Manual workflow

1. In a normal local CLI, TUI or Desktop conversation for the profile, ask Hermes to sync, or enter `/profile-sync check`.
2. On first sync or a selection change, review the destination and selected paths. Enter the exact `/profile-sync setup ID REVISION` command shown by the plugin to confirm them.
3. Answer merge questions in that same conversation. The plugin captures the original reply; the agent continues the pending review without supplying its own answer text.
4. Confirm each proposed whole-file deletion separately with `/profile-sync delete ID REVISION PATH`. Use the current ID and revision shown by the plugin.
5. Review the resulting changes, pause other editors, and enter the shown `/profile-sync approve ID REVISION --writers-paused` command to apply and publish them.

`/profile-sync status` shows pending work. Interrupted transactions can be continued or restored with the shown `/profile-sync recover ID REVISION continue|restore --writers-paused` command. Changed files or an outdated question require a fresh review; an earlier reply is not silently reused. Native slash answers can also use `/profile-sync answer ID REVISION TEXT`.

> [!NOTE]
> Private messaging approval/answer paths remain unavailable. Hermes's memory and skill approval settings still apply: when they require approval, affected sync writes remain blocked rather than treating sync confirmation as that approval. No dedicated conversation is required.<br/>
> First sync combines existing content without treating a missing file as a deletion.

Manual input uses Hermes's existing local operator/session trust. It does not independently authenticate a person: operator-configured `/loop` inputs share the native command path. Privileged sync commands should not be placed in unattended loops.

#### Scheduled workflow

Scheduling needs a completed manual first sync and the profile's existing Bot Chat. Installing or registering the plugin does not create a schedule or approve unattended writes. Enabling a live schedule is a separate deployment decision.

1. Enable the profile's opt-in setting:

   ```bash
   hermes -p PROFILE config set plugins.entries.profile-sync.settings.scheduled-enabled true
   ```

2. Place the shipped launcher under that profile's `scripts/` directory; plugin installation does not place it there automatically. For a source-directory installation, use the same absolute `PROFILE_HOME` as above:

   ```bash
   mkdir -p "$PROFILE_HOME/scripts"
   cp "$PROFILE_HOME/plugins/profile-sync/scripts/profile-sync-cron.py" \
     "$PROFILE_HOME/scripts/profile-sync-cron.py"
   ```

   The scheduler's Python must be able to import Hermes and the declared PyYAML dependency. The launcher also supports an installed Python package; wheels ship it under `<install-prefix>/share/hermes-agent/plugins/profile-sync/scripts/`.
3. In a local conversation for that profile, enter `/profile-sync schedule-status`. Check the displayed proposed home, repository, branch, selection rules and Bot Chat identity. Enter `/profile-sync schedule-approve ENROLLMENT_REVISION` using the exact `enrollment_revision` shown. Changed settings or selection require fresh approval.
4. Create a native **no-agent** job with `deliver=bot-chat` and the chosen interval. For example, this CLI command schedules a check every 30 minutes; it is not a default interval:

   ```bash
   hermes -p PROFILE cron create "every 30m" --name "Profile Sync" \
     --script profile-sync-cron.py --no-agent --deliver bot-chat
   ```

The script fetches and compares files, reviews actual changes through Hermes's model, then applies and publishes permitted results. Unchanged checks make no model call and produce no chat notification. Native memory/skill policies still apply; bootstrap, scope expansion and whole-file deletions are not approved automatically. Editors that ignore advisory locks can race automatic saves; scheduled sync does not require a writer-pause confirmation.

Bot Chat receives results and pending questions through Hermes's native delivery route. That delivery can start a normal Bot Chat agent turn to present the report; it does not start another sync or grant approval. Answer a scheduled question with the exact `/profile-sync answer ID REVISION TEXT` command shown in that Bot Chat. Plain-text scheduled reply capture is unavailable. The answer reviews the proposal but does not apply it: confirm deletions and apply separately using the manual commands above. A later timer tick never applies that human-clarified result automatically.

To stop future writes, obtain the current `revision` from `/profile-sync schedule-status`, then enter `/profile-sync schedule-stop REVISION`. An already admitted save or push may finish. A busy-lock or stale-revision error means stop was **not** acknowledged; inspect status and retry. Pausing the native job prevents future timer runs but does not necessarily cancel a running script.

> [!NOTE]
> Interrupted work, pending questions and uncertain reports remain saved; later checks do not blindly repeat them. Inspect `/profile-sync status` in Bot Chat and resolve pending work or recovery with the exact commands shown. Re-enrollment requires fresh scheduling approval; a retained worker must be definitively dead and pending/recovery work resolved. Live or unknown owners block re-enrollment. Script cancellation is supervised, but gateway death alone does not guarantee immediate child termination or verified chat delivery.

## Setup

### Single data repository

The default setup is to have a single data repository (`data-repo-url`) where each branch represents a profile.

#### Sync profile across different gateways

| Gateway | Profile | Data branch |
| --- | --- | --- |
| Local | `default` | `default` |
| Remote | `default` | `default` |

> [!TIP]
> This is useful for running the same agent on different gateways, for instance an agent for Computer Use on a **Local** gateway and another for long running tasks on a **Remote** gateway, cf. [Terminology](#terminology).

#### Sync profiles within a gateway

Two profiles in the same gateway can also use the same branch. They sync selected content just like profiles on different gateways, for instance:

| Gateway | Profile | Data branch |
| --- | --- | --- |
| Local | `default` | `default` |
| Local | `special` | `default` |

> [!TIP]
> This allows sessions to be split into different profiles while sharing skills and preferences, or anything that is listed for sync, cf. [Terminology](#terminology).

#### Sync multiple profiles

On each profile, `data-repo-branch` is used to select the branch to sync with.<br/>
Usually branch name = profile name but they can differ, for instance:

| Gateway | Profile | Data branch |
| --- | --- | --- |
| Local | `default` | `default` |
| Local | `work` | `work` |
| Remote | `default` | `default` |
| Remote | `research` | `work` |

> [!NOTE]
> Each branch contains its own `sync.yaml` (at root) listing selected files for syncing.<br/>
> Creating another profile does not enroll it automatically, it's opt-in.

### Multiple data repositories

Using different data repository URLs for different profiles is also possible:

| Gateway | Profile | Data Repository | Data branch |
| --- | --- | --- | --- |
| Local | `default` | github.com/personal/hermes-data.git | `default` |
| Remote | `default` | github.com/personal/hermes-data.git | `default` |
| Local | `work` | github.com/organization/hermes-data.git | `default` |
| Remote | `work` | github.com/organization/hermes-data.git | `default` |

## Troubleshooting

Start with `/profile-sync status` in the conversation that owns the pending work. Scheduled questions belong to the profile's Bot Chat; manual questions belong to the conversation that requested the check.

| Symptom | Check / action |
| --- | --- |
| `/profile-sync` is missing | Check plugin installation and enablement on the owning gateway and selected profile, not just the Desktop machine. Complete native dependency preparation and reload the plugin or restart the owning gateway through its normal controls. |
| Install exits successfully but the plugin stays disabled | Read `plugins list --no-bundled --json` and the dependency-preparation error. Check package-manager diagnostics, network access and free storage on that gateway. Use platform-supported preparation for managed installations; do not bypass admission or edit its runtime with pip. |
| Repository fetch fails | Confirm the exact URL, existing branch and committed `sync.yaml`. Configure Git credentials on that gateway for noninteractive fetch and push; Desktop/provider authentication is not Git authentication. Never put access tokens in the URL or shared files. |
| First check requests setup | Confirm the displayed destination and scope with the exact setup command. Installing the plugin or setting a URL does not approve first sync. |
| An answer or approval is rejected | Use the originating conversation, pending ID and current revision. Another profile's reply, stale revision or already-used reply cannot authorize this work. If selected files changed, run a fresh check and review again. |
| Destination settings changed | Restore the original settings and inspect pending work before changing destinations. Keep recovery records and the local Git cache; deleting them is not a safe reset. |
| Memory or skill writes are blocked | Keep native approval policy intact. Selected memory files need `memory-guard-enabled: true`; native approval-required writes still remain unavailable. Sync approval cannot replace native memory/skill approval. |
| Scheduled launcher fails to import | Confirm `profile-sync-cron.py` is in this profile's `scripts/` directory and that the scheduler's selected interpreter can import Hermes and PyYAML. Use Hermes's supported dependency preparation, not a separate development virtualenv or edits to its managed runtime. |
| Scheduling reports Bot Chat unavailable | Open the profile's existing Bot Chat and check its identity with `schedule-status`. A separate ordinary chat or another profile's Bot Chat is not the destination. |
| Scheduled question remains pending | Answer with the exact revision-bound slash command in Bot Chat, then approve the reviewed result separately. Plain-text scheduled answers and later ticks do not apply it automatically. |
| Check is unchanged and silent | Expected: no model review or repeated chat report is needed. Inspect status for saved pending work before assuming delivery failed. |
| Stop is busy, stale, or a worker was interrupted | Stop is not acknowledged on error. Read current status, retry with the displayed revision, and resolve recovery before re-enrollment. Pause the native job to prevent future ticks; use native run cancellation separately for active work. |
| Report delivery is uncertain | Check Bot Chat, sync status and native cron history/logs on the owning gateway. Do not clear state or blindly rerun the sync: file publication and chat delivery have separate outcomes. |

The plugin keeps its Git baseline, pending questions, execution journals and scheduling state under `$HERMES_HOME/plugin-data/profile-sync/`. These records stay local and must not be committed to the data repository. Preserve them when diagnosing interrupted work. Shared-branch profiles retain independent baselines; one profile's successful sync does not acknowledge another profile's changes.

> [!NOTE]
> Disposable native probes validate registration, dispatch and scheduler/delivery code paths with artificial models and local Git. They do not certify real Desktop transport, provider reasoning, GitHub credentials, live cross-gateway deployment or non-Linux hosts. See the upstream [plugin](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins), [profile](https://hermes-agent.nousresearch.com/docs/user-guide/profiles) and [cron](https://hermes-agent.nousresearch.com/docs/user-guide/features/cron) guides for host administration.

## How it works

### Workflow

Script does git stuff and checks, LLM does the merge and resolves potential conflicts:

1. Fetch latest changes from data repository and snapshot selected files from local profile.
2. Compare current and remote versions, skip (stop here) if they match.
3. Compare both against the previous synced version to identify where the change comes from.
4. LLM checks every actual change, including apparently straightforward merges.
5. Propose a resolution and ask a short question when needed. Manual work and answered questions require separate apply confirmation; an enrolled scheduled run can apply permitted question-free results automatically.
6. Commit/push changes to the data repository (only if result from step 5 differs from the repo version).
7. Update local ref to "last sync" commit.

> [!WARNING]
> LLM review sends relevant file content to the model configured in Hermes.

### Local vs repo changes

Comparing **local** and **repo** files shows differences, but not which side changed.
For example, a line present only locally could have been added locally or deleted in repo.

Instead of relying on modification date, 3 versions are compared:

- repo version: file in data repository.
- local current version: file on disk.
- local previous version: file at **last sync** commit for _this profile_ on _this gateway_

> [!NOTE]
> A local Git reference (`refs/profile-sync/base`) is used to mark this last successful sync commit.

## Terminology

### Agent

Running system that uses a model (LLM) and tools to answer messages and perform tasks. Its profile supplies instructions, preferences, skills, and settings.

### Profile

Set of sessions, instructions, preferences, and skills kept separate for different uses, such as personal and work.

### Gateway

Hermes backend serving profiles and where the agents run.<br/>
**Local** gateway means running on a workstation and a **Remote** gateway means running on Hermes Cloud or a VPS.

## Development checks

The [development guide](DEVELOPMENT.md) provides a pinned Hermes runtime and repeatable test commands for Codespaces or another Linux development environment. The tests do not require Hermes Cloud or an existing Hermes installation.