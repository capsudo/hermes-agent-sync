"""Offline fixtures exercising the installed scheduler and real native mailboxes.

Run through scripts/run-native-tests.py with the selected Codespace Hermes Python.
All homes and subprocesses are synthetic; no provider is contacted.
"""

import contextlib
import importlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from native_runtime import available_runtime

_NATIVE_AVAILABLE = (os.environ.get("HERMES_NATIVE_REPORT_PROBES") == "1") and available_runtime()


@unittest.skipUnless(
    _NATIVE_AVAILABLE, "requires installed Hermes source (scripts/setup-hermes-tests.py)"
)
class NativeReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name) / "profile"
        self.home.mkdir()
        clean_env = {
            "HOME": str(self.home),
            "HERMES_HOME": str(self.home),
            "PATH": "/usr/bin:/bin",
            "TMPDIR": self.temp.name,
        }
        patcher = mock.patch.dict(os.environ, clean_env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        tempdir_patcher = mock.patch.object(tempfile, "tempdir", self.temp.name)
        tempdir_patcher.start()
        self.addCleanup(tempdir_patcher.stop)
        network = mock.patch.object(
            socket.socket, "connect", side_effect=AssertionError("network forbidden")
        )
        network.start()
        self.addCleanup(network.stop)
        self.assertIsNotNone(
            importlib.util.find_spec("hermes_agent_sync.report_delivery"),
            "Native cron report observer has not been implemented",
        )
        self.api = importlib.import_module("hermes_agent_sync.report_delivery")
        self.assertTrue(
            callable(getattr(self.api, "observe_native_report", None)),
            "Native cron report observation is missing",
        )
        from cron import executions

        self.executions = executions
        self.job_id = "synthetic-sync"
        self.run = executions.create_execution(self.job_id, source="builtin")
        executions.mark_execution_running(self.run["id"])
        self.job = {"id": self.job_id, "name": "Synthetic sync", "execution_id": self.run["id"]}
        self.content = "Sync is blocked pending clarification."
        self.owner = {
            "profile_home": str(self.home),
            "session_id": "fixture-session",
            "lease_id": "fixture-lease",
            "live_session_id": "fixture-live",
        }

    def observe(self, *, for_failure=False):
        return self.api.observe_native_report(
            self.home, self.job, self.content, for_failure=for_failure
        )

    def test_actual_native_delivery_routes_report_to_own_profile_mailbox(self):
        from types import SimpleNamespace

        from cron import scheduler_delivery
        from tools import bot_live_delivery as mailbox
        from tui_gateway import session_notifications as native

        self.job["deliver"] = "bot-chat"
        calls = []

        def fake_submit(rid, sid, session, text, **kwargs):
            calls.append(text)
            kwargs["terminal_callback"]({"status": "settled", "text": "short summary"})
            return True

        session = {
            "session_key": self.owner["session_id"],
            "agent": object(),
            "active_session_lease": SimpleNamespace(
                lease_id=self.owner["lease_id"], released=False
            ),
        }
        replacements = {
            "_session_home": lambda _: self.home,
            "_session_turn_admission": lambda _: contextlib.nullcontext(True),
            "_run_prompt_submit": fake_submit,
        }
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.dict(native._poll_bot_live_delivery_once.__globals__, replacements),
        ):
            self.assertIsNone(scheduler_delivery._deliver_result(self.job, self.content))
            state = self.observe()
            self.assertEqual(state.delivery, "queued")
            self.assertTrue(
                native._poll_bot_live_delivery_once(self.owner["live_session_id"], session)
            )
        self.assertEqual(len(calls), 1)
        self.assertIn(self.content, calls[0])
        self.assertIn("act on anything that needs action", calls[0])
        self.assertEqual(self.observe().delivery, "turn_completed")
        self.assertFalse(self.observe().summary_verified)

    def test_deferred_cli_success_has_no_payload_bound_receipt(self):
        from cron import bot_chat_delivery as deferred
        from cron import scheduler_delivery
        from tools import bot_live_delivery as mailbox

        (self.home / "state.db").touch()
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            scheduler_delivery._deliver_to_bot_chat(self.job, self.content, "")
        self.executions.finish_execution(self.run["id"], success=True)
        key = self.observe().delivery_id

        def fake_turn(argv, env, report_path, timeout):
            return subprocess.CompletedProcess(argv, 0, "arbitrary summary", "")

        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(scheduler_delivery, "_run_bot_chat_turn", side_effect=fake_turn),
        ):
            deferred._drain(self.home / "cron" / "bot_chat_pending")
        self.assertEqual(deferred.read_pending(key)["status"], "settled")
        self.assertEqual(self.observe().delivery, "unknown")

    def test_real_live_mailbox_tracks_run_and_turn_without_claiming_summary_accuracy(self):
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        with mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner):
            error = _deliver_to_bot_chat(self.job, self.content, "")
        self.assertIn("completion unverified", error)
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        state = self.observe()
        self.assertEqual((state.execution, state.delivery), ("completed", "queued"))
        claimed = mailbox.claim_pending_delivery(self.home, self.owner)
        self.assertIsNotNone(claimed)
        self.assertEqual(self.observe().delivery, "claimed")
        mailbox.complete_delivery(
            self.home, claimed["id"], status="settled", reply="I did something else."
        )
        state = self.observe()
        self.assertEqual(state.execution, "completed")
        self.assertEqual(state.delivery, "turn_completed")
        self.assertFalse(state.summary_verified)
        self.assertEqual(state.delivery_id, claimed["id"])

    def test_deferred_mailbox_transfers_to_live_owner_without_replaying(self):
        from cron import bot_chat_delivery as deferred
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        (self.home / "state.db").touch()
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            self.assertIn("completion unverified", _deliver_to_bot_chat(self.job, self.content, ""))
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        state = self.observe()
        self.assertEqual(state.delivery, "queued")
        pending = deferred.read_pending(state.delivery_id)
        self.assertEqual(pending["content"], self.content)
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            deferred._drain(self.home / "cron" / "bot_chat_pending")
        self.assertEqual(deferred.read_pending(state.delivery_id)["status"], "transferred")
        self.assertEqual(self.observe().delivery, "queued")
        claimed = mailbox.claim_pending_delivery(self.home, self.owner)
        self.assertIsNotNone(claimed)
        mailbox.complete_delivery(
            self.home, claimed["id"], status="settled", reply="Blocked; clarification needed."
        )
        self.assertEqual(self.observe().delivery, "turn_completed")
        self.assertIsNone(mailbox.claim_pending_delivery(self.home, self.owner))

    def test_damaged_receipt_leaves_successful_execution_visible_and_delivery_unknown(self):
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        with mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner):
            _deliver_to_bot_chat(self.job, self.content, "")
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        state = self.observe()
        ticket = self.home / "runtime" / "bot_live_delivery" / f"{state.delivery_id}.json"
        ticket.write_text("{broken", encoding="utf-8")
        state = self.observe()
        self.assertEqual((state.execution, state.delivery), ("completed", "unknown"))

    def test_cli_fallback_without_receipt_remains_unknown_despite_host_delivered_status(self):
        from cron import scheduler_delivery
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        calls = []

        def fake_turn(argv, env, report_path, timeout):
            query_path = Path(argv[argv.index("--query-file") + 1])
            calls.append((argv, env["HERMES_HOME"], query_path.read_text()))
            return subprocess.CompletedProcess(argv, 0, "A plausible but unverified summary.", "")

        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(scheduler_delivery, "_run_bot_chat_turn", side_effect=fake_turn),
        ):
            self.assertIsNone(_deliver_to_bot_chat(self.job, self.content, ""))
        self.assertEqual(len(calls), 1)
        argv, target_home, prompt = calls[0]
        self.assertEqual(target_home, str(self.home))
        self.assertEqual(argv[argv.index("-c") + 1], "Bot Chat")
        self.assertIn("act on anything that needs action", prompt)
        self.assertIn(self.content, prompt)
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="delivered")
        self.assertEqual(
            (self.observe().execution, self.observe().delivery), ("completed", "unknown")
        )

    def test_failure_report_receipt_is_bound_to_diagnostic_category_and_failed_execution(self):
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from gateway import warning_notifications
        from tools import bot_live_delivery as mailbox

        self.content = "Execution failed."
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.object(
                warning_notifications, "warning_notifications_enabled", return_value=True
            ),
        ):
            self.assertIn(
                "completion unverified",
                _deliver_to_bot_chat(self.job, self.content, "", for_failure=True),
            )
        self.executions.finish_execution(
            self.run["id"], success=False, error="blocked", delivery_outcome="queued"
        )
        self.assertEqual(
            (self.observe(for_failure=True).execution, self.observe(for_failure=True).delivery),
            ("failed", "queued"),
        )
        self.assertEqual(self.observe().delivery, "unknown")
        claimed = mailbox.claim_pending_delivery(self.home, self.owner)
        self.assertEqual(claimed["notification_category"], "diagnostic")
        mailbox.complete_delivery(
            self.home, claimed["id"], status="settled", reply="Could not run."
        )
        self.assertEqual(self.observe(for_failure=True).delivery, "turn_completed")

    def test_cli_fallback_executes_native_runner_with_local_fake_cli_process(self):
        from cron import scheduler_delivery
        from hermes_cli.quiet_single_query import run_reported_turn
        from tools import bot_live_delivery as mailbox

        fixture = self.home / "fixture_cli.py"
        fixture.write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "query = Path(sys.argv[sys.argv.index('--query-file') + 1]).read_text()\n"
            "Path(os.environ['HERMES_HOME'], 'observed.json').write_text(json.dumps("
            "{'argv': sys.argv[1:], 'query': query, 'home': os.environ['HERMES_HOME']}))\n"
            "print('Synthetic summary')\n",
            encoding="utf-8",
        )
        calls = []

        def run_fixture(argv, env, report_path, timeout):
            calls.append(argv)
            return run_reported_turn(
                [sys.executable, str(fixture), *argv],
                env=env,
                report_path=report_path,
                timeout=timeout,
                cwd=str(self.home),
            )

        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(scheduler_delivery, "_run_bot_chat_turn", side_effect=run_fixture),
        ):
            error = scheduler_delivery._deliver_to_bot_chat(self.job, self.content, "")
        self.assertIsNone(error)
        self.assertEqual(len(calls), 1)
        witnessed = json.loads((self.home / "observed.json").read_text())
        self.assertEqual(witnessed["home"], str(self.home))
        self.assertIn(self.content, witnessed["query"])
        self.assertIn("-Q", witnessed["argv"])
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="delivered")
        self.assertEqual(self.observe().delivery, "unknown")

    def test_unavailable_host_capability_returns_unknown_without_throwing(self):
        original_import = __import__

        def guarded(name, *args, **kwargs):
            if name == "cron.bot_chat_delivery":
                raise ImportError("host API unavailable")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded):
            state = self.observe()
        self.assertEqual((state.execution, state.delivery), ("unknown", "unknown"))

    def test_receipt_for_other_content_is_never_credited(self):
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        with mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner):
            _deliver_to_bot_chat(self.job, self.content, "")
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        self.content = "Different result."
        self.assertEqual(
            (self.observe().execution, self.observe().delivery), ("completed", "unknown")
        )

    def test_native_terminal_failure_and_ambiguous_never_equal_delivered(self):
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        with mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner):
            _deliver_to_bot_chat(self.job, self.content, "")
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        claimed = mailbox.claim_pending_delivery(self.home, self.owner)
        mailbox.complete_delivery(self.home, claimed["id"], status="failed", error="unavailable")
        self.assertEqual(
            (self.observe().execution, self.observe().delivery), ("completed", "failed")
        )

    def test_cli_timeout_does_not_license_duplicate_even_if_host_queues_marker(self):
        from cron import bot_chat_delivery, scheduler_delivery
        from tools import bot_live_delivery as mailbox

        calls = []

        def timeout(*args):
            calls.append(args)
            raise subprocess.TimeoutExpired("synthetic", 1)

        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(scheduler_delivery, "_run_bot_chat_turn", side_effect=timeout),
        ):
            self.assertIn(
                "timed out", scheduler_delivery._deliver_to_bot_chat(self.job, self.content, "")
            )
        self.assertEqual(len(calls), 1)
        markers = bot_chat_delivery._records(self.home / "cron" / "bot_chat_pending")
        self.assertEqual(len(markers), 1)
        self.assertTrue(markers[0][1]["degraded"])
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="failed")
        self.assertEqual(
            (self.observe().execution, self.observe().delivery), ("completed", "unknown")
        )

    def test_damaged_primary_receipt_does_not_hide_deferred_queue(self):
        from cron import bot_chat_delivery as deferred
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        (self.home / "state.db").touch()
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            _deliver_to_bot_chat(self.job, self.content, "")
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        state = self.observe()
        self.assertEqual(state.delivery, "queued")
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            deferred._drain(self.home / "cron" / "bot_chat_pending")
        key = state.delivery_id
        ticket = self.home / "runtime" / "bot_live_delivery" / f"{key}.json"
        ticket.write_text("{broken", encoding="utf-8")
        self.assertEqual(self.observe().delivery, "unknown")
        self.assertEqual(deferred.read_pending(key)["status"], "transferred")

    def test_missing_primary_does_not_make_transferred_deferred_receipt_completed(self):
        from cron import bot_chat_delivery as deferred
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        (self.home / "state.db").touch()
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            _deliver_to_bot_chat(self.job, self.content, "")
        self.executions.finish_execution(self.run["id"], success=True, delivery_outcome="queued")
        key = self.observe().delivery_id
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=self.owner),
        ):
            deferred._drain(self.home / "cron" / "bot_chat_pending")
        (self.home / "runtime" / "bot_live_delivery" / f"{key}.json").unlink()
        self.assertEqual(deferred.read_pending(key)["status"], "transferred")
        self.assertEqual(self.observe().delivery, "unknown")

    def test_observation_does_not_reinvoke_cli_turn_while_uncertain(self):
        """Native's bare CLI helper has no durable duplicate fence for a completed call."""
        from cron import scheduler_delivery
        from tools import bot_live_delivery as mailbox

        calls = []

        def run(*args):
            calls.append(args)
            return subprocess.CompletedProcess(args[0], 0, "summary", "")

        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(scheduler_delivery, "_run_bot_chat_turn", side_effect=run),
        ):
            scheduler_delivery._deliver_to_bot_chat(self.job, self.content, "")
            state = self.observe()
            # Observation performs no resend even when delivery outcome is not in the ledger yet.
            self.assertEqual(state.delivery, "unknown")
        self.assertEqual(len(calls), 1)

    def test_content_redactor_failure_does_not_bind_a_substituted_placeholder(self):
        from agent import redact
        from cron.scheduler_delivery import _deliver_to_bot_chat
        from tools import bot_live_delivery as mailbox

        def broken(*args, **kwargs):
            raise RuntimeError("synthetic redactor failure")

        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.object(redact, "redact_sensitive_text", side_effect=broken),
        ):
            _deliver_to_bot_chat(self.job, self.content, "")
            self.executions.finish_execution(
                self.run["id"], success=True, delivery_outcome="queued"
            )
            self.assertEqual(self.observe().delivery, "unknown")


if __name__ == "__main__":
    unittest.main()
