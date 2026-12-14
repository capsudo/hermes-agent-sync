"""Durable scheduled comparison, review, execution and recovery helpers.

These helpers do not establish scheduled authority. The production no-agent
script uses scheduled_worker's frozen opt-in scope, per-launch claim and typed
mutation admission lock. Default-compatible optional mutation_scope callbacks
are forwarded to SyncExecutor; legacy library callers retain their own gates.
The old main/native_service pair is a read-only prototype precheck, not the
supervised launcher's execution entrypoint.

Pending questions, model-review claims, exact candidate pins and uncertain
outcomes survive restart. Delivery callbacks remain observation seams, never
approval or permission to replay an uncertain report or effect.
"""

import json
import os
import uuid
from dataclasses import asdict

from .comparison import prepare_comparison, render_preview
from .integration import _digest, _prepared, _rules
from .snapshot import _open_root, collect_snapshot

# Reserve one question and one completion before beginning new work. Never
# evict outcomes: uncertain receipts are evidence, not disposable cache entries.
MAX_SCHEDULED_OUTCOMES = 256
MAX_SCHEDULED_OUTCOME_BYTES = 16 * 1024 * 1024
_OUTCOME_RESERVE_BYTES = 70_000


class ScheduledCheckError(RuntimeError):
    """The scheduled operation cannot safely establish its scope or state."""


def _require_pins(service, pending):
    store = service._store()
    prefix = store._transaction_prefix(pending["id"])
    refs = store._transaction_refs(prefix)
    prepared = pending["prepared"]
    required = {prepared["fetched"], prepared["baseline_commit"]} - {None}
    if not required or not required.issubset(set(refs.values())):
        raise ValueError


def _save_completion(service, state, pending, result):
    """Persist completion and its undelivered outcome before journal cleanup."""
    pending["status"] = "completed"
    pending["completed_commit"] = result.commit
    pending["completed_status"] = result.status
    events = state.setdefault("scheduled_outcomes", [])
    if type(events) is not list:
        raise ValueError
    matching = [
        event
        for event in events
        if event.get("pending_id") == pending["id"] and event.get("kind") == "completion"
    ]
    payload = {"status": result.status, "commit": result.commit}
    if matching:
        if len(matching) != 1 or matching[0].get("payload") != payload:
            raise ValueError
    else:
        events.append(
            {
                "id": uuid.uuid4().hex,
                "attempt_id": uuid.uuid4().hex,
                "pending_id": pending["id"],
                "principal": pending["principal"],
                "scheduled_settings": pending["scheduled_settings"],
                "kind": "completion",
                "payload": payload,
                "delivery": "uncertain",
            }
        )
    service._save(state)


def _scope(service, resolve, *, expected=None):
    scope = resolve()
    if (
        type(scope) is not tuple
        or len(scope) != 5
        or scope[:3] != (service.home, service.repo_url, service.branch)
        or type(scope[3]) is not str
        or not scope[3]
        or type(scope[4]) is not bool
        or (expected is not None and scope != expected)
        or service._identity().principal != scope[3]
    ):
        raise ValueError
    get_config = getattr(service.context, "get_config", None)
    if callable(get_config):
        actual = get_config("memory-guard-enabled", False)
        if type(actual) is not bool or actual is not scope[4]:
            raise ValueError
    with _open_root(service.home) as fd:
        info = os.fstat(fd)
        if (
            _digest([str(service.home), info.st_dev, info.st_ino, scope[1], scope[2]])
            != service.scope
        ):
            raise ValueError
    return scope


def check(service, *, resolve, worker_id=None):
    """Compare an explicitly approved profile, without initializing an LLM."""
    try:
        scope = _scope(service, resolve)
        with service.state.locked():
            _scope(service, resolve, expected=scope)
            state = service._load()
            if service.journal.read() is not None:
                raise ValueError
            if state["pending"] is not None:
                pending = state["pending"]
                if (
                    type(pending) is not dict
                    or type(pending.get("principal")) is not str
                    or not pending["principal"]
                ):
                    raise ValueError
                if pending.get("principal") != scope[3]:
                    # Another attended chat owns this work. It blocks new
                    # scheduled work, but exposes neither its ID nor contents.
                    _scope(service, resolve, expected=scope)
                    return {"wakeAgent": False}
                if pending.get("status") == "completed":
                    if "scheduled_settings" not in pending or not pending.get("completed_commit"):
                        raise ValueError
                    service._pending(state, service._identity(), pending["id"])
                    _scope(service, resolve, expected=scope)
                    from types import SimpleNamespace

                    _save_completion(
                        service,
                        state,
                        pending,
                        SimpleNamespace(
                            commit=pending["completed_commit"],
                            status=pending.get("completed_status", "completed"),
                        ),
                    )
                    service._finish(
                        state,
                        pending,
                        pending["completed_commit"],
                        pending.get("completed_status", "completed"),
                    )
                    return {"wakeAgent": False, "completed": True}
                if "scheduled_settings" in pending:
                    settings = pending["scheduled_settings"]
                    if (
                        type(settings) is not dict
                        or set(settings) != {"memory-guard-enabled"}
                        or type(settings["memory-guard-enabled"]) is not bool
                        or settings["memory-guard-enabled"] is not scope[4]
                    ):
                        raise ValueError
                    _require_pins(service, pending)
                    if pending.get("status") in {"pending", "deferred"}:
                        if not pending.get("review"):
                            raise ValueError
                        service._output(pending)
                        if pending.get("inputs") != _digest(pending["prepared"]):
                            raise ValueError
                        _, same = service._fresh(service._store(), pending)
                        if not same:
                            raise ValueError
                _scope(service, resolve, expected=scope)
                return {"wakeAgent": False}
            if state["approved_rules"] is None:
                raise ValueError
            rules = _rules(state["approved_rules"])
            store = service._store()
            if store.baseline() is None:
                raise ValueError
            prepared = prepare_comparison(store, service.home, approved_rules=rules)
            _scope(service, resolve, expected=scope)
            if not prepared.comparison.has_differences:
                previous = store.baseline()
                if previous is None or previous.commit != prepared.baseline_commit:
                    raise ValueError
                if previous.commit != prepared.fetched_commit:
                    from .safe_io import SafeProfile

                    paths = tuple(change.path for change in prepared.comparison.changes)
                    expected = {entry.path: entry for entry in prepared.local.files}
                    # No profile bytes are changed, but establish a consistent
                    # observation under the same locks as normal execution.
                    with SafeProfile(service.home).locked(paths) as locked:
                        for path in paths:
                            if locked.read(path) != expected.get(path):
                                raise ValueError
                        if (
                            collect_snapshot(service.home, rules, approved_rules=rules)
                            != prepared.local
                        ):
                            raise ValueError
                        if store.fetch() != prepared.fetched_commit:
                            raise ValueError
                        _scope(service, resolve, expected=scope)
                        store.acknowledge(
                            prepared.fetched_commit, paths, expected_commit=previous.commit
                        )
                return {"wakeAgent": False}
            events = state.get("scheduled_outcomes", [])
            if (
                type(events) is not list
                or len(events) + 2 > MAX_SCHEDULED_OUTCOMES
                or len(json.dumps(events, ensure_ascii=True).encode("utf-8"))
                + _OUTCOME_RESERVE_BYTES
                > MAX_SCHEDULED_OUTCOME_BYTES
            ):
                # Stop before pinning or applying: deleting uncertain outcomes
                # could hide delivery and make a duplicate send appear safe.
                raise ValueError
            pid = uuid.uuid4().hex
            exact = _prepared(prepared)
            state["pending"] = {
                "id": pid,
                "principal": scope[3],
                "rules": asdict(rules),
                "inputs": _digest(exact),
                "prepared": exact,
                "preview": render_preview(prepared.comparison, max_chars=12000),
                "answers": [],
                "deletions": [],
                "review": None,
                "status": "reviewing",
                # Delivery may occur as soon as the ID leaves this process.
                "delivery": "uncertain",
                "scheduled_settings": {"memory-guard-enabled": scope[4]},
            }
            if worker_id is not None:
                if (
                    type(worker_id) is not str
                    or len(worker_id) != 32
                    or any(char not in "0123456789abcdef" for char in worker_id)
                ):
                    raise ValueError
                state["pending"]["scheduled_worker"] = worker_id
            store.pin(
                pid,
                tuple(
                    dict.fromkeys(
                        x for x in (prepared.fetched_commit, prepared.baseline_commit) if x
                    )
                ),
            )
            try:
                _scope(service, resolve, expected=scope)
                service._save(state)
            except Exception:
                # The save may have completed before an error was reported.
                # Delete pins only when durable state proves they are unreferenced.
                try:
                    if service._load()["pending"] is None:
                        store.unpin(pid)
                except Exception:
                    pass  # Keep objects rather than risk an unpinned transaction.
                raise
            _scope(service, resolve, expected=scope)
            return {"wakeAgent": True, "pending_id": pid}
    except Exception:
        raise ScheduledCheckError("Scheduled check blocked; inspect profile sync status") from None


def delivery_status(service, *, resolve, pending_id):
    """Inspect delivery state only for the same verified owner and pending ID."""
    try:
        if type(pending_id) is not str or not pending_id:
            raise ValueError
        scope = _scope(service, resolve)
        with service.state.locked():
            pending = service._pending(service._load(), service._identity(), pending_id)
            _scope(service, resolve, expected=scope)
            if pending.get("scheduled_settings") != {"memory-guard-enabled": scope[4]}:
                raise ValueError
            if pending.get("delivery") not in {"uncertain", "failed", "delivered"}:
                raise ValueError
            return pending["delivery"]
    except Exception:
        raise ScheduledCheckError("Cannot inspect delivery state") from None


def record_delivery(service, *, resolve, pending_id, outcome):
    """Record a trusted adapter outcome; no retry or independent delivery proof."""
    try:
        if type(pending_id) is not str or not pending_id:
            raise ValueError
        if outcome not in {"failed", "delivered", "uncertain"}:
            raise ValueError
        scope = _scope(service, resolve)
        with service.state.locked():
            state = service._load()
            pending = service._pending(state, service._identity(), pending_id)
            if pending.get("scheduled_settings") != {"memory-guard-enabled": scope[4]}:
                raise ValueError
            if pending.get("delivery") != "uncertain":
                raise ValueError
            _scope(service, resolve, expected=scope)
            pending["delivery"] = outcome
            service._save(state)
    except Exception:
        raise ScheduledCheckError("Cannot record delivery state") from None


def _outcome_list(state, scope):
    events = state.get("scheduled_outcomes", [])
    if type(events) is not list:
        raise ValueError
    own = []
    seen = set()
    for event in events:
        if type(event) is not dict or type(event.get("id")) is not str:
            raise ValueError
        if event["id"] in seen:
            raise ValueError
        seen.add(event["id"])
        if event.get("principal") != scope[3]:
            continue
        settings = event.get("scheduled_settings")
        if (
            type(settings) is not dict
            or set(settings) != {"memory-guard-enabled"}
            or type(settings["memory-guard-enabled"]) is not bool
            or settings["memory-guard-enabled"] is not scope[4]
            or type(event.get("attempt_id")) is not str
            or not event["attempt_id"]
            or event.get("kind") not in {"question", "completion"}
            or event.get("delivery") not in {"uncertain", "failed", "delivered"}
            or type(event.get("payload")) is not dict
            or type(event.get("pending_id")) is not str
        ):
            raise ValueError
        own.append(event)
    return own


def outcomes(service, *, resolve):
    """Read durable outcomes for the verified owner; this proves no delivery."""
    import copy

    try:
        scope = _scope(service, resolve)
        with service.state.locked():
            state = service._load()
            events = copy.deepcopy(_outcome_list(state, scope))
            _scope(service, resolve, expected=scope)
            return events
    except Exception:
        raise ScheduledCheckError("Cannot inspect scheduled outcomes") from None


def outcome_status(service, *, resolve, pending_id):
    """Inspect exact owner-scoped outcomes; native status must wire this explicitly."""
    import copy

    try:
        if type(pending_id) is not str or not pending_id:
            raise ValueError
        scope = _scope(service, resolve)
        with service.state.locked():
            state = service._load()
            selected = [
                event for event in _outcome_list(state, scope) if event["pending_id"] == pending_id
            ]
            if not selected:
                raise ValueError
            result = copy.deepcopy(selected)
            for event in result:
                if event["kind"] == "question":
                    try:
                        pending = service._pending(state, service._identity(), pending_id)
                        rendered = service._output(pending)
                        payload = dict(event["payload"])
                        payload.pop("delivery", None)
                        rendered.pop("delivery", None)
                        current = (
                            pending.get("status") in {"pending", "deferred"}
                            and event.get("review_binding")
                            == _digest([pending["review"], pending["answers"]])
                            and payload == rendered
                            and service.journal.read() is None
                        )
                        if current:
                            _require_pins(service, pending)
                            _, current = service._fresh(service._store(), pending)
                    except Exception:
                        # An uncheckable question is never represented as current.
                        current = False
                    event["current"] = current
            _scope(service, resolve, expected=scope)
            return {"pending_id": pending_id, "outcomes": result}
    except Exception:
        raise ScheduledCheckError("Cannot inspect scheduled outcome status") from None


def record_outcome_delivery(service, *, resolve, outcome_id, attempt_id, outcome):
    """Record a trusted transport receipt bound to one exact attempt.

    The integration must authenticate the callback; this function cannot prove
    that a transport delivered anything, and must not be exposed to model tools.
    """
    try:
        if (
            type(outcome_id) is not str
            or not outcome_id
            or type(attempt_id) is not str
            or not attempt_id
            or outcome not in {"failed", "delivered"}
        ):
            raise ValueError
        scope = _scope(service, resolve)
        with service.state.locked():
            state = service._load()
            matches = [event for event in _outcome_list(state, scope) if event["id"] == outcome_id]
            if len(matches) != 1:
                raise ValueError
            event = matches[0]
            if event["attempt_id"] != attempt_id:
                raise ValueError
            _scope(service, resolve, expected=scope)
            if event["delivery"] == outcome:
                return
            if event["delivery"] != "uncertain":
                raise ValueError
            event["delivery"] = outcome
            service._save(state)
    except Exception:
        raise ScheduledCheckError("Cannot record outcome delivery") from None


def retry_outcome(service, *, resolve, outcome_id, expected_attempt_id=None):
    """Claim a fresh attempt only after a definitive no-delivery receipt.

    A crash after the claim remains uncertain and must not be retried blindly.
    """
    import copy

    try:
        if (
            type(outcome_id) is not str
            or not outcome_id
            or type(expected_attempt_id) is not str
            or not expected_attempt_id
        ):
            raise ValueError
        scope = _scope(service, resolve)
        with service.state.locked():
            state = service._load()
            matches = [event for event in _outcome_list(state, scope) if event["id"] == outcome_id]
            if (
                len(matches) != 1
                or matches[0]["delivery"] != "failed"
                or matches[0]["attempt_id"] != expected_attempt_id
            ):
                raise ValueError
            event = matches[0]
            if event["kind"] == "question":
                pending = service._pending(state, service._identity(), event["pending_id"])
                rendered = service._output(pending)
                saved_payload = dict(event["payload"])
                # Wake delivery state may legitimately change after the question
                # was saved; it is not part of the question's identity.
                saved_payload.pop("delivery", None)
                rendered.pop("delivery", None)
                if (
                    pending.get("status") not in {"pending", "deferred"}
                    or event.get("review_binding")
                    != _digest([pending["review"], pending["answers"]])
                    or saved_payload != rendered
                    or service.journal.read() is not None
                ):
                    raise ValueError
                _require_pins(service, pending)
                _, same = service._fresh(service._store(), pending)
                if not same:
                    raise ValueError
            _scope(service, resolve, expected=scope)
            event["attempt_id"] = uuid.uuid4().hex
            event["delivery"] = "uncertain"
            service._save(state)
            return copy.deepcopy(event)
    except Exception:
        raise ScheduledCheckError("Cannot retry scheduled outcome") from None


def review(service, *, resolve, pending_id):
    """Review exact scheduled work once, without granting write permission.

    The adapter must establish the owner; a pending ID is not authority. A
    durable claim prevents replay if the process dies while the model is running.
    """
    from .integration import _review
    from .merging import build_merge_plan
    from .review import HostReviewer, review_plan
    from .scheduled_policy import require_scheduled_plugin_enabled

    try:
        if type(pending_id) is not str or not pending_id:
            raise ValueError
        require_scheduled_plugin_enabled()
        scope = _scope(service, resolve)
        with service.state.locked():
            _scope(service, resolve, expected=scope)
            state = service._load()
            if service.journal.read() is not None:
                raise ValueError
            pending = service._pending(state, service._identity(), pending_id)
            if "scheduled_settings" not in pending:
                raise ValueError
            _require_pins(service, pending)
            if pending.get("inputs") != _digest(pending["prepared"]):
                raise ValueError
            if pending.get("review") is not None:
                if pending.get("status") in {"pending", "deferred", "ready"}:
                    _, same = service._fresh(service._store(), pending)
                    _scope(service, resolve, expected=scope)
                    if not same:
                        pending["status"] = "stale"
                        service._save(state)
                return service._present(state, pending)
            if pending.get("status") != "reviewing":
                raise ValueError
            prepared, same = service._fresh(service._store(), pending)
            _scope(service, resolve, expected=scope)
            if not same:
                pending["status"] = "stale"
                service._save(state)
                return service._present(state, pending)
            binding = _digest([service.scope, pending["answers"]])
            pending["binding"] = binding
            pending["status"] = "review-running"
            service._save(state)
            expected_pending = _digest(pending)

        # Neither profile file locks nor the per-profile state lock are held
        # during model calls. A running claim is never automatically retried.
        def before_attempt():
            require_scheduled_plugin_enabled()
            _scope(service, resolve, expected=scope)
            with service.state.locked():
                state = service._load()
                current = service._pending(state, service._identity(), pending_id)
                if (
                    _digest(current) != expected_pending
                    or current.get("status") != "review-running"
                    or current.get("binding") != binding
                    or current.get("inputs") != _digest(current["prepared"])
                    or service.journal.read() is not None
                ):
                    raise ValueError
                _require_pins(service, current)
                _, same = service._fresh(service._store(), current)
                if not same:
                    raise ValueError
            # The resolver and plugin hooks are outside the lock and rechecked
            # after the potentially slow input refresh.
            _scope(service, resolve, expected=scope)
            require_scheduled_plugin_enabled()

        plan = build_merge_plan(prepared.comparison)
        reviewed = review_plan(
            plan,
            HostReviewer(service.context.llm),
            binding=binding,
            before_attempt=before_attempt,
        )
        require_scheduled_plugin_enabled()
        with service.state.locked():
            require_scheduled_plugin_enabled()
            _scope(service, resolve, expected=scope)
            state = service._load()
            pending = service._pending(state, service._identity(), pending_id)
            if (
                pending.get("status") != "review-running"
                or pending.get("binding") != binding
                or _digest(pending) != expected_pending
                or service.journal.read() is not None
            ):
                raise ValueError
            _require_pins(service, pending)
            _, same = service._fresh(service._store(), pending)
            _scope(service, resolve, expected=scope)
            require_scheduled_plugin_enabled()
            if not same:
                pending["status"] = "stale"
                service._save(state)
                return service._present(state, pending)
            pending["review"] = _review(reviewed)
            pending["status"] = "ready" if reviewed.status == "ready" else reviewed.status
            result = service._present(state, pending)
            if result["status"] in {"pending", "deferred"}:
                events = state.setdefault("scheduled_outcomes", [])
                if type(events) is not list:
                    raise ValueError
                events.append(
                    {
                        "id": uuid.uuid4().hex,
                        "attempt_id": uuid.uuid4().hex,
                        "review_binding": _digest([pending["review"], pending["answers"]]),
                        "pending_id": pending["id"],
                        "principal": pending["principal"],
                        "scheduled_settings": pending["scheduled_settings"],
                        "kind": "question",
                        "payload": result,
                        "delivery": "uncertain",
                    }
                )
            service._save(state)
            return result
    except Exception:
        raise ScheduledCheckError("Scheduled review blocked; inspect profile sync status") from None


def execute_ready(service, *, resolve, pending_id, mutation_scope=None):
    """Publish a ready review with current policy and writer-race checks.

    This helper does not establish native scheduler authority; callers must
    supply separately verified admission and occurrence lifetime fencing.
    """
    from .execution import SyncExecutor, execution_identity
    from .integration import _unreview
    from .scheduled_policy import require_scheduled_plugin_enabled

    try:
        require_scheduled_plugin_enabled()
        scope = _scope(service, resolve)
        with service.state.locked():
            _scope(service, resolve, expected=scope)
            state = service._load()
            pending = service._pending(state, service._identity(), pending_id)
            if (
                not pending.get("scheduled_settings")
                or pending.get("status") != "ready"
                or pending.get("review") is None
                or pending.get("deletions")
                or service.journal.read() is not None
            ):
                raise ValueError
            _require_pins(service, pending)
            service._output(pending)
            prepared, same = service._fresh(service._store(), pending)
            _scope(service, resolve, expected=scope)
            if not same:
                pending["status"] = "stale"
                service._save(state)
                return service._present(state, pending)
            reviewed = _unreview(pending["review"])
            memory_changes = any(
                outcome.path in {"memories/USER.md", "memories/MEMORY.md"}
                for outcome in reviewed.outcomes
            )
            guard = None
            if memory_changes:
                from .native_host import scheduled_memory_guard

                try:
                    guard = scheduled_memory_guard(service.context, service.home)
                except Exception:
                    return {
                        "status": "policy-blocked",
                        "pending_id": pending_id,
                        "message": (
                            "Native memory policy did not permit unattended application; "
                            "the reviewed work remains pending."
                        ),
                    }
            skill_changes = any(outcome.path.startswith("skills/") for outcome in reviewed.outcomes)
            if skill_changes:
                from .native_host import validate_scheduled_skill_policy

                try:
                    validate_scheduled_skill_policy(service.home)
                except Exception:
                    return {
                        "status": "policy-blocked",
                        "pending_id": pending_id,
                        "message": (
                            "Native skill policy did not permit unattended application; "
                            "the reviewed work remains pending."
                        ),
                    }
            binding = pending["binding"]
            consent = execution_identity(
                prepared, reviewed, service.home, service.repo_url, service.branch, binding
            )
            pending["execution_identity"] = consent
            # Do not let a prior attempt authorize a later manual transaction.
            pending.pop("scheduled_execution", None)
            service._save(state)
            _scope(service, resolve, expected=scope)

            def current_policy():
                require_scheduled_plugin_enabled()
                _scope(service, resolve, expected=scope)
                if skill_changes:
                    validate_scheduled_skill_policy(service.home)
                if memory_changes:
                    original = {item.path: item for item in prepared.local.files}
                    for outcome in reviewed.outcomes:
                        if outcome.path in {"memories/USER.md", "memories/MEMORY.md"}:
                            guard.validate(
                                outcome.path,
                                original.get(outcome.path),
                                outcome.result,
                                approval=None,
                            )
                require_scheduled_plugin_enabled()
                _scope(service, resolve, expected=scope)

            def before_apply():
                current_policy()
                # This durable marker prevents an interrupted manual transaction
                # from being promoted by a later scheduler tick. It is not itself
                # a native cron capability or native/human approval.
                record = service.journal.read()
                if (
                    type(record) is not dict
                    or record.get("identity") != consent
                    or record.get("stage")
                    not in {
                        "prepared",
                        "applying",
                        "applied",
                        "pushing",
                        "published",
                        "acknowledged",
                    }
                    or type(record.get("transaction_id")) is not str
                ):
                    raise ValueError
                marker = {"identity": consent, "transaction_id": record["transaction_id"]}
                if pending.get("scheduled_execution") != marker:
                    pending["scheduled_execution"] = marker
                    service._save(state)
                    # The durable state save may block while policy changes.
                    current_policy()

            result = SyncExecutor(
                service._store(),
                service.home,
                service.journal,
                binding=binding,
                memory_guard=guard,
                on_completed=lambda result: _save_completion(service, state, pending, result),
                before_apply=before_apply,
                **({"mutation_scope": mutation_scope} if mutation_scope is not None else {}),
            ).execute(
                prepared,
                reviewed,
                approved_identity=consent,
                approved_rules=prepared.local.rules,
                allow_uncooperative_writers=True,
            )
            return service._finish(state, pending, result.commit, result.status)
    except Exception:
        raise ScheduledCheckError(
            "Scheduled application blocked; inspect profile sync status"
        ) from None


def recover(service, *, resolve, pending_id, mutation_scope=None):
    """Reconcile interrupted scheduled work without replaying uncertain writes."""
    from .execution import SyncExecutor
    from .integration import _rules
    from .scheduled_policy import require_scheduled_plugin_enabled

    try:
        require_scheduled_plugin_enabled()
        scope = _scope(service, resolve)
        with service.state.locked():
            require_scheduled_plugin_enabled()
            _scope(service, resolve, expected=scope)
            state = service._load()
            pending = service._pending(state, service._identity(), pending_id)
            if "scheduled_settings" not in pending or not pending.get("execution_identity"):
                raise ValueError
            _require_pins(service, pending)
            record = service.journal.read()
            if not record:
                raise ValueError
            publication_authorized = pending.get("scheduled_execution") == {
                "identity": pending["execution_identity"],
                "transaction_id": record.get("transaction_id"),
            }
            if record.get("stage") not in {"applied", "pushing", "published", "acknowledged"}:
                raise ValueError
            _scope(service, resolve, expected=scope)

            # An upload can change a memory or skill remotely even if the local
            # reviewed file was already equal to its result. Include those paths.
            from .integration import _unprepared, _unreview, execution_identity

            prepared, reviewed = _unprepared(pending["prepared"]), _unreview(pending["review"])
            if (
                execution_identity(
                    prepared,
                    reviewed,
                    service.home,
                    service.repo_url,
                    service.branch,
                    pending["binding"],
                )
                != pending["execution_identity"]
            ):
                raise ValueError
            originals = {entry.path: entry for entry in prepared.local.files}
            memory_items = [
                (outcome.path, originals.get(outcome.path), outcome.result)
                for outcome in reviewed.outcomes
                if outcome.path in {"memories/USER.md", "memories/MEMORY.md"}
            ]
            skill_changes = any(outcome.path.startswith("skills/") for outcome in reviewed.outcomes)

            def before_apply():
                # Only an execution begun by the unattended path can attempt a
                # push; generic manual consent or scheduler routing is not that.
                # Already-published exact-result reconciliation skips this hook.
                if not publication_authorized:
                    raise ValueError
                require_scheduled_plugin_enabled()
                _scope(service, resolve, expected=scope)
                if skill_changes:
                    from .native_host import validate_scheduled_skill_policy

                    validate_scheduled_skill_policy(service.home)
                if memory_items:
                    from .native_host import scheduled_memory_guard

                    guard = scheduled_memory_guard(service.context, service.home)
                    for path, before, after in memory_items:
                        guard.validate(path, before, after, approval=None)
                require_scheduled_plugin_enabled()
                _scope(service, resolve, expected=scope)

            result = SyncExecutor(
                service._store(),
                service.home,
                service.journal,
                binding=pending["binding"],
                on_completed=lambda result: _save_completion(service, state, pending, result),
                before_apply=before_apply,
                **({"mutation_scope": mutation_scope} if mutation_scope is not None else {}),
            ).recover(
                action="continue",
                approved_identity=pending["execution_identity"],
                approved_rules=_rules(pending["rules"]),
                allow_uncooperative_writers=True,
            )
            return service._finish(state, pending, result.commit, result.status)
    except Exception:
        raise ScheduledCheckError(
            "Scheduled recovery blocked; inspect profile sync status"
        ) from None


def script_output(service, *, resolve):
    """Produce an empty no-agent tick or a bounded identifier-only Bot Chat wake."""
    # Reconcile only a durable automatic transaction already past local apply.
    # Repeating unknown/partial writes is never authorized by a scheduler tick.
    if service.journal.read() is not None:
        scope = _scope(service, resolve)
        with service.state.locked():
            _scope(service, resolve, expected=scope)
            state = service._load()
            pending = service._pending(state, service._identity())
            if "scheduled_settings" not in pending:
                raise ScheduledCheckError("Manual recovery is required")
            pending_id = pending["id"]
        recover(service, resolve=resolve, pending_id=pending_id)
        return "Profile Sync recovered a completed scheduled synchronization."
    result = check(service, resolve=resolve)
    if result == {"wakeAgent": False, "completed": True}:
        return "Profile Sync completed a scheduled synchronization."
    if result == {"wakeAgent": False}:
        return ""
    pending_id = result.get("pending_id")
    if (
        result.get("wakeAgent") is not True
        or type(pending_id) is not str
        or len(pending_id) != 32
        or any(char not in "0123456789abcdef" for char in pending_id)
    ):
        raise ScheduledCheckError("Scheduled check returned invalid pending work")
    return (
        "Profile Sync found changes, but scheduled execution is unavailable. "
        f"Pending work {pending_id} is retained; inspect Profile Sync status. "
        "This report is not human approval or an answer."
    )


def native_service():
    """Resolve a native cron subprocess's profile and plugin-relative settings."""
    from .integration import SyncService
    from .native_host import scheduled_bot_identity

    class NativeSettings:
        def get_config(self, key, default=None):
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly()
            if type(config) is not dict:
                raise ValueError
            plugins = config.get("plugins")
            if type(plugins) is not dict:
                raise ValueError
            enabled = plugins.get("enabled")
            disabled = plugins.get("disabled", [])
            if (
                type(enabled) is not list
                or type(disabled) is not list
                or "profile-sync" not in enabled
                or "profile-sync" in disabled
            ):
                raise ValueError
            entries = plugins.get("entries")
            if type(entries) is not dict or type(entries.get("profile-sync")) is not dict:
                raise ValueError
            entry = entries["profile-sync"]
            settings = entry.get("settings", {})
            legacy = entry.get("config", {})
            if type(settings) is not dict or type(legacy) is not dict:
                raise ValueError
            return settings[key] if key in settings else legacy.get(key, default)

    context = NativeSettings()
    identity = scheduled_bot_identity()
    url = context.get_config("data-repo-url", "")
    branch = context.get_config("data-repo-branch", "")
    if type(url) is not str or not url or type(branch) is not str or not branch:
        raise ValueError
    service = SyncService(
        context, identity.profile_home, url, branch, identity_provider=scheduled_bot_identity
    )

    def resolve():
        fresh = scheduled_bot_identity()
        return (
            fresh.profile_home,
            context.get_config("data-repo-url", ""),
            context.get_config("data-repo-branch", ""),
            fresh.principal,
            context.get_config("memory-guard-enabled", False),
        )

    return service, resolve


def main(argv=None):
    """Emit a deterministic agent-backed cron wake gate without private bytes."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print("Profile Sync scheduled check takes no arguments.", file=sys.stderr)
        return 2
    try:
        service, resolve = native_service()
        from .cron_admission import precheck

        print(json.dumps(precheck(service, resolve=resolve), separators=(",", ":")))
        return 0
    except Exception:
        print("Profile Sync scheduled check blocked; inspect profile sync status.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
