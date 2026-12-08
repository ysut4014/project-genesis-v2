"""Exercise offline reconciliation across a process exit with a simulated broker."""

import json
import os
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from project_genesis_v2.close_reconciliation import (
    CloseEvidence,
    CloseIdentity,
    PendingClose,
    reconcile_close,
)


def _worker(action: str, journal_path: str, broker_path: str) -> None:
    with closing(sqlite3.connect(journal_path)) as journal, closing(
        sqlite3.connect(broker_path)
    ) as broker:
        if action in {"crash_before_send", "crash_after_send", "crash_before_order_saved"}:
            order_id = None if action == "crash_before_order_saved" else "order-1"
            with journal:
                journal.execute(
                    "INSERT INTO pending_close VALUES (?, ?, ?, ?, ?)",
                    ("demo", "position-1", "request-1", order_id, 10),
                )
            if action != "crash_before_send":
                # Keep every simulated send, even duplicate requests.
                with broker:
                    broker.execute("INSERT INTO sent VALUES (?)", ("request-1",))
            os._exit(23)

        if action != "recover":
            raise ValueError(f"unknown test action: {action}")
        account, position, request, order, units = journal.execute(
            "SELECT account, position, request, order_id, units FROM pending_close"
        ).fetchone()
        pending = PendingClose(CloseIdentity(account, position, request, order), units)
        observed = broker.execute(
            "SELECT account, position, request, order_id, outcome, filled, remaining "
            "FROM observations WHERE request = ?",
            (request,),
        ).fetchone()
        evidence = None
        if observed is not None:
            account, position, request, order, outcome, filled, remaining = observed
            evidence = CloseEvidence(
                CloseIdentity(account, position, request, order),
                True, outcome, filled, remaining,
            )
        print(json.dumps(asdict(reconcile_close(pending, evidence))))


@pytest.fixture
def recovery_process(tmp_path):
    journal_path = tmp_path / "pending.sqlite"
    broker_path = tmp_path / "simulated-broker.sqlite"
    with closing(sqlite3.connect(journal_path)) as journal, closing(
        sqlite3.connect(broker_path)
    ) as broker:
        journal.execute(
            "CREATE TABLE pending_close (account TEXT, position TEXT, "
            "request TEXT PRIMARY KEY, order_id TEXT, units INTEGER)"
        )
        broker.execute("CREATE TABLE sent (request TEXT)")
        broker.execute(
            "CREATE TABLE observations (account TEXT, position TEXT, "
            "request TEXT PRIMARY KEY, order_id TEXT, outcome TEXT, "
            "filled INTEGER, remaining INTEGER)"
        )

    def run(action: str):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        return subprocess.run(
            [sys.executable, __file__, action, str(journal_path), str(broker_path)],
            env=env, capture_output=True, text=True, timeout=15,
        )

    return run, broker_path


@pytest.mark.parametrize(
    ("crash_point", "expected_sends"),
    [("crash_before_send", 0), ("crash_after_send", 1)],
)
def test_restart_without_evidence_keeps_close_on_hold(
    recovery_process, crash_point, expected_sends
):
    run, broker_path = recovery_process
    crashed = run(crash_point)
    assert crashed.returncode == 23, crashed.stderr

    for _ in range(2):
        recovered = run("recover")
        assert recovered.returncode == 0, recovered.stderr
        assert json.loads(recovered.stdout) == {
            "status": "hold",
            "reason": "evidence_unavailable",
            "retry_units": None,
        }
    with closing(sqlite3.connect(broker_path)) as broker:
        assert broker.execute("SELECT COUNT(*) FROM sent").fetchone() == (expected_sends,)


@pytest.mark.parametrize(
    ("outcome", "filled", "remaining", "status", "reason", "retry_units"),
    [
        ("terminal_fill", 10, 0, "closed", "full_close_confirmed", None),
        ("terminal_fill", 4, 6, "retry_candidate", "partial_close_confirmed", 6),
        ("terminal_no_fill", 0, 10, "retry_candidate", "no_fill_confirmed", 10),
        ("terminal_fill", 4, 7, "hold", "quantity_mismatch", None),
    ],
)
def test_restart_reconciles_terminal_evidence_without_sending(
    recovery_process, outcome, filled, remaining, status, reason, retry_units
):
    run, broker_path = recovery_process
    crashed = run("crash_after_send")
    assert crashed.returncode == 23, crashed.stderr

    with closing(sqlite3.connect(broker_path)) as broker, broker:
        broker.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("demo", "position-1", "request-1", "order-1", outcome, filled, remaining),
        )
    recovered = run("recover")
    assert recovered.returncode == 0, recovered.stderr
    assert json.loads(recovered.stdout) == {
        "status": status, "reason": reason, "retry_units": retry_units,
    }
    with closing(sqlite3.connect(broker_path)) as broker:
        assert broker.execute("SELECT request FROM sent").fetchall() == [("request-1",)]


def test_restart_holds_when_sent_order_id_was_not_saved(recovery_process):
    run, broker_path = recovery_process
    crashed = run("crash_before_order_saved")
    assert crashed.returncode == 23, crashed.stderr

    # Even a terminal observation with the same request ID cannot establish
    # the missing order identity for the persisted request.
    with closing(sqlite3.connect(broker_path)) as broker, broker:
        broker.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("demo", "position-1", "request-1", "order-1", "terminal_no_fill", 0, 10),
        )

    for _ in range(2):
        recovered = run("recover")
        assert recovered.returncode == 0, recovered.stderr
        assert json.loads(recovered.stdout) == {
            "status": "hold",
            "reason": "original_order_unknown",
            "retry_units": None,
        }
    with closing(sqlite3.connect(broker_path)) as broker:
        assert broker.execute("SELECT request FROM sent").fetchall() == [("request-1",)]


if __name__ == "__main__":
    _worker(*sys.argv[1:])
