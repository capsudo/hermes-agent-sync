"""Fail-closed report delivery and opt-in offline probes of installed Hermes."""

import contextlib
import importlib.util
import os
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from native_runtime import available_runtime, runtime_source

_NATIVE_AVAILABLE = (os.environ.get("HERMES_NATIVE_REPORT_PROBES") == "1") and available_runtime()


class ReportDeliveryTests(unittest.TestCase):
    def test_report_delivery_component_exists(self):
        self.assertIsNotNone(
            importlib.util.find_spec("hermes_agent_sync.report_delivery"),
            "a report-only component must exist even when delivery is unavailable",
        )

    def test_delivery_refuses_without_host_side_effects(self):
        from hermes_agent_sync.report_delivery import (
            ReportDeliveryUnavailable,
            deliver_report,
        )

        with self.assertRaises(ReportDeliveryUnavailable):
            deliver_report("synthetic report\n  verbatim\n")

    def test_unavailable_does_not_touch_io_or_start_any_agent(self):
        import builtins
        import socket
        import subprocess
        from unittest import mock

        from hermes_agent_sync.report_delivery import ReportDeliveryUnavailable, deliver_report

        with (
            mock.patch.object(builtins, "open") as opened,
            mock.patch.object(socket, "socket") as sock,
            mock.patch.object(subprocess, "Popen") as child,
        ):
            for report in ("", "unicode Ω\n", "a" * 10000):
                with self.assertRaises(ReportDeliveryUnavailable):
                    deliver_report(report)
            opened.assert_not_called()
            sock.assert_not_called()
            child.assert_not_called()


# These probes run only when explicitly requested on an installed Hermes host.
# They use the actual installed functions, disposable databases and a synthetic
# agent submitter; they do not contact a gateway, provider or network.
@unittest.skipUnless(
    os.environ.get("HERMES_NATIVE_REPORT_PROBES") == "1" and _NATIVE_AVAILABLE,
    "requires installed Hermes (scripts/setup-hermes-tests.py)",
)
class InstalledHermesReportProbes(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="report-probe-")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.a = self.root / "a"
        self.b = self.root / "b"
        self.a.mkdir()
        self.b.mkdir()
        self.env = mock.patch.dict(os.environ, {"HERMES_HOME": str(self.a), "HOME": str(self.root)})
        self.env.start()
        self.addCleanup(self.env.stop)
        # Fail any accidental outbound call; the probes use only native file/db operations.
        self.socket = mock.patch.object(
            socket.socket, "connect", side_effect=AssertionError("network forbidden")
        )
        self.socket.start()
        self.addCleanup(self.socket.stop)
        from hermes_state import SessionDB

        for home in (self.a, self.b):
            db = SessionDB(db_path=home / "state.db")
            db.create_session("bot-session", "tui")
            self.assertTrue(db.set_session_title("bot-session", "Bot Chat"))
            db.close()
        self.owner = {
            "profile_home": str(self.a.resolve()),
            "session_id": "bot-session",
            "lease_id": "lease-a",
            "live_session_id": "live-a",
        }
        self.key = "a" * 32

    def messages(self, home):
        from hermes_state import SessionDB

        db = SessionDB(db_path=home / "state.db")
        try:
            return db.get_messages("bot-session")
        finally:
            db.close()

    def test_direct_mirror_writes_only_bound_profile_but_does_not_guard_live_turn(self):
        from gateway.mirror import mirror_to_session
        from hermes_state import SessionDB

        report = "line one\n  exact Ω\n"
        db = SessionDB(db_path=self.a / "state.db")
        self.assertTrue(db.try_acquire_session_turn_lease("bot-session", "synthetic-owner"))
        # An externally held turn lease does not reject the unowned mirror append.
        try:
            with mock.patch.dict(os.environ, {"HERMES_HOME": str(self.a)}):
                self.assertTrue(
                    mirror_to_session(
                        "tui", "ignored", report, role="user", session_id="bot-session"
                    )
                )
            rows = db.get_messages("bot-session")
            self.assertEqual([(r["role"], r["content"]) for r in rows], [("user", report)])
            self.assertEqual(self.messages(self.b), [])
            # Repeating a successful native mirror duplicates it; there is no report id.
            self.assertTrue(
                mirror_to_session("tui", "ignored", report, role="user", session_id="bot-session")
            )
            self.assertEqual(
                [r["content"] for r in db.get_messages("bot-session")], [report, report]
            )
        finally:
            db.release_session_turn_lease("bot-session", "synthetic-owner")
            db.close()
        self.assertEqual([r["content"] for r in self.messages(self.a)], [report, report])

    def test_native_live_mailbox_runs_agent_and_settled_is_not_literal_delivery(self):
        from tools import bot_live_delivery as mailbox
        from tui_gateway import session_notifications as native

        report = "literal report\n  exact\n"
        queued = mailbox.deliver_to_live_owner(self.a, self.owner, report, delivery_id=self.key)
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(self.messages(self.a), [])
        calls = []

        def synthetic_submit(rid, sid, session, text, **kwargs):
            calls.append((rid, sid, text))
            kwargs["terminal_callback"]({"status": "settled", "text": "short summary"})
            return True

        session = {
            "session_key": "bot-session",
            "agent": object(),
            "active_session_lease": SimpleNamespace(lease_id="lease-a", released=False),
        }
        replacements = {
            "_session_home": lambda _: self.a,
            "_session_turn_admission": lambda _: contextlib.nullcontext(True),
            "_run_prompt_submit": synthetic_submit,
        }
        with (
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
            mock.patch.dict(native._poll_bot_live_delivery_once.__globals__, replacements),
        ):
            self.assertTrue(native._poll_bot_live_delivery_once("live-a", session))
        self.assertEqual(calls, [("__bot_dm__" + self.key, "live-a", report)])
        receipt = mailbox.read_delivery_result(self.a, self.key)
        self.assertEqual(receipt["status"], "settled")
        self.assertEqual(receipt["reply"], "short summary")
        self.assertEqual(self.messages(self.a), [])

    def test_claim_survives_restart_and_owner_change_does_not_replay(self):
        from tools import bot_live_delivery as mailbox

        mailbox.deliver_to_live_owner(self.a, self.owner, "report", delivery_id=self.key)
        claimed = mailbox.claim_pending_delivery(self.a, self.owner)
        self.assertEqual(claimed["status"], "claimed")
        # Re-read the on-disk record as a subsequent worker would after a crash.
        self.assertEqual(mailbox.read_delivery_result(self.a, self.key)["status"], "claimed")
        self.assertIsNone(mailbox.claim_pending_delivery(self.a, self.owner))
        other = dict(self.owner, lease_id="new-lease", live_session_id="new-live")
        self.assertIsNone(mailbox.claim_pending_delivery(self.a, other))
        self.assertEqual(
            mailbox.deliver_to_live_owner(self.a, self.owner, "report", delivery_id=self.key)[
                "status"
            ],
            "claimed",
        )
        with self.assertRaises(ValueError):
            mailbox.deliver_to_live_owner(self.a, self.owner, "other", delivery_id=self.key)
        with self.assertRaises(ValueError):
            mailbox.deliver_to_live_owner(self.b, self.owner, "report", delivery_id=self.key)
        self.assertEqual(self.messages(self.a), [])
        self.assertEqual(self.messages(self.b), [])

    def test_queued_owner_pin_cannot_be_claimed_by_new_lease(self):
        from tools import bot_live_delivery as mailbox

        mailbox.deliver_to_live_owner(self.a, self.owner, "report", delivery_id=self.key)
        replacement = dict(self.owner, lease_id="new-lease", live_session_id="new-live")
        self.assertIsNone(mailbox.claim_pending_delivery(self.a, replacement))
        self.assertEqual(mailbox.read_delivery_result(self.a, self.key)["status"], "queued")
        self.assertEqual(mailbox.claim_pending_delivery(self.a, self.owner)["status"], "claimed")

    def test_native_cron_live_receipt_settled_is_only_agent_turn_completion(self):
        from cron import scheduler_delivery as cron
        from tools import bot_live_delivery as mailbox

        report = "first\n  untouched\n"
        job = {"id": "synthetic-job", "name": "synthetic-name", "execution_id": "run-1"}
        with (
            mock.patch.object(cron, "_redact_cron_payload", side_effect=lambda text, label: text),
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=self.owner),
        ):
            outcome = cron._deliver_to_bot_chat(job, report, "")
            self.assertIn("completion unverified", outcome)
            ticket = job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]
            self.assertEqual(ticket["status"], "queued")
            saved = mailbox.read_delivery_result(self.a, ticket["delivery_id"])
            self.assertIn("summarize for the chat", saved["message"])
            self.assertTrue(saved["message"].endswith(report))
            self.assertNotEqual(saved["message"], report)
            self.assertEqual(self.messages(self.a), [])
            mailbox.claim_pending_delivery(self.a, self.owner)
            mailbox.complete_delivery(
                self.a, ticket["delivery_id"], status="settled", reply="summary"
            )
            self.assertIsNone(cron._deliver_to_bot_chat(job, report, ""))
            self.assertEqual(
                job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["status"], "settled"
            )
            self.assertEqual(self.messages(self.a), [])
            conflict = cron._deliver_to_bot_chat(job, "different", "")
            self.assertIn("unverified", conflict)

    def test_native_unowned_cron_fallback_runs_cli_turn_without_mailbox_receipt(self):
        import subprocess

        from cron import scheduler_delivery as cron
        from tools import bot_live_delivery as mailbox
        from tools.environments import local as env_builder

        calls = []

        def fake_turn(argv, env, report_path, timeout):
            query = Path(argv[argv.index("--query-file") + 1]).read_text()
            calls.append((argv, env["HERMES_HOME"], query))
            return subprocess.CompletedProcess(argv, 0, stdout="a summary", stderr="")

        job = {"id": "cli-job", "name": "cli-job", "execution_id": "run-1"}
        with (
            mock.patch.object(cron, "_redact_cron_payload", side_effect=lambda text, label: text),
            mock.patch.object(mailbox, "find_canonical_live_owner", return_value=None),
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(
                env_builder, "served_profile_child_env", return_value={"HERMES_HOME": str(self.a)}
            ),
            mock.patch.object(cron, "_run_bot_chat_turn", side_effect=fake_turn),
        ):
            self.assertIsNone(cron._deliver_to_bot_chat(job, "literal\n", ""))
        self.assertEqual(len(calls), 1)
        argv, home, query = calls[0]
        self.assertIn("-Q", argv)
        self.assertEqual(home, str(self.a))
        self.assertIn("summarize for the chat", query)
        self.assertTrue(query.endswith("literal\n"))
        self.assertNotIn("_bot_chat_delivery_receipts", job)
        self.assertEqual(self.messages(self.a), [])

    def test_deferred_claimed_record_survives_interruption_without_retry(self):
        from cron import bot_chat_delivery as deferred
        from cron import scheduler_delivery as cron
        from tools import bot_live_delivery as mailbox

        record = deferred.defer(self.key, {"id": "job"}, "report", "", self.a)
        self.assertEqual(record["status"], "queued")
        calls = []

        def interrupted(*args, **kwargs):
            calls.append(1)
            raise SystemExit("synthetic process interruption")

        with (
            mock.patch.object(mailbox, "find_canonical_owner", return_value=None),
            mock.patch.object(cron, "_deliver_to_bot_chat", side_effect=interrupted),
        ):
            with self.assertRaises(SystemExit):
                deferred._drain(deferred._root())
            self.assertEqual(deferred.read_pending(self.key)["status"], "claimed")
            deferred._drain(deferred._root())
        self.assertEqual(calls, [1])
        self.assertEqual(self.messages(self.a), [])

    def test_actual_process_restart_keeps_claimed_mailbox_ticket(self):
        import subprocess
        import sys

        from tools import bot_live_delivery as mailbox

        mailbox.deliver_to_live_owner(self.a, self.owner, "report", delivery_id=self.key)
        self.assertEqual(mailbox.claim_pending_delivery(self.a, self.owner)["status"], "claimed")
        code = (
            "import os; "
            "from tools.bot_live_delivery import read_delivery_result, claim_pending_delivery; "
            "h=os.environ['HERMES_HOME']; owner={'profile_home': h, 'session_id':'bot-session', "
            "'lease_id':'lease-a', 'live_session_id':'live-a'}; "
            "print(read_delivery_result(h, 'a'*32)['status']); "
            "print(claim_pending_delivery(h, owner))"
        )
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.root),
            "HERMES_HOME": str(self.a),
            "TMPDIR": str(self.root),
            "PYTHONPATH": str(runtime_source()),
        }
        completed = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        self.assertEqual(completed.stdout.splitlines(), ["claimed", "None"])
        self.assertEqual(self.messages(self.a), [])

    def test_literal_mirror_does_not_emit_event_or_update_live_history(self):
        from gateway.mirror import mirror_to_session
        from hermes_state import SessionDB
        from tui_gateway import server

        db = SessionDB(db_path=self.a / "state.db")
        db.append_message("bot-session", role="user", content="earlier")
        live = [{"role": "user", "content": "earlier"}]
        try:
            with mock.patch.object(server, "_emit") as emit:
                self.assertTrue(
                    mirror_to_session(
                        "tui", "ignored", "report", role="user", session_id="bot-session"
                    )
                )
                emit.assert_not_called()
            self.assertEqual([item["content"] for item in live], ["earlier"])
            # The separately loaded projection sees the DB row, but the existing
            # in-memory history and connected client received no push from mirror.
            projected = server._live_visible_history({"session_key": "bot-session"}, db, live)
            self.assertEqual([item["content"] for item in projected], ["earlier", "report"])
        finally:
            db.close()

    def test_mirror_explicit_session_id_uses_current_profile_not_owner(self):
        from gateway.mirror import mirror_to_session

        # Both disposable profiles intentionally contain the same session ID.
        with mock.patch.dict(os.environ, {"HERMES_HOME": str(self.b)}):
            self.assertTrue(
                mirror_to_session(
                    "tui", "ignored", "misrouted", role="user", session_id="bot-session"
                )
            )
        self.assertEqual(self.messages(self.a), [])
        self.assertEqual([m["content"] for m in self.messages(self.b)], ["misrouted"])


if __name__ == "__main__":
    unittest.main()
