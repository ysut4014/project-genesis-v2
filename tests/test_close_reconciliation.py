from dataclasses import replace
import unittest

from project_genesis_v2.close_reconciliation import (
    CloseDecision, CloseEvidence, CloseIdentity, PendingClose, reconcile_close,
)


IDENTITY = CloseIdentity("demo/server-1", "position-1", "request-2", "order-2")
PENDING = PendingClose(IDENTITY, 10)
PARTIAL = CloseEvidence(IDENTITY, True, "terminal_fill", 4, 6)


class CloseReconciliationTests(unittest.TestCase):
    def test_missing_or_stale_evidence_holds(self):
        self.assertEqual(reconcile_close(PENDING, None), CloseDecision("hold", "evidence_unavailable"))
        self.assertEqual(reconcile_close(PENDING, replace(PARTIAL, fresh=False)),
                         CloseDecision("hold", "evidence_not_fresh"))

    def test_unknown_order_keeps_the_request_pending(self):
        pending = replace(PENDING, identity=replace(IDENTITY, order=None))
        self.assertEqual(reconcile_close(pending, PARTIAL), CloseDecision("hold", "original_order_unknown"))

    def test_evidence_from_another_request_or_position_does_not_match(self):
        for change in (dict(account="other"), dict(position="position-2"),
                       dict(request="request-1"), dict(order="order-1")):
            with self.subTest(change=change):
                evidence = replace(PARTIAL, identity=replace(IDENTITY, **change))
                self.assertEqual(reconcile_close(PENDING, evidence), CloseDecision("hold", "identity_mismatch"))

    def test_partially_filled_active_order_cannot_be_retried(self):
        self.assertEqual(reconcile_close(PENDING, replace(PARTIAL, outcome="active")),
                         CloseDecision("hold", "order_not_terminal"))

    def test_terminal_partial_fill_returns_only_the_confirmed_balance(self):
        self.assertEqual(reconcile_close(PENDING, PARTIAL),
                         CloseDecision("retry_candidate", "partial_close_confirmed", 6))

    def test_terminal_no_fill_returns_the_unchanged_balance(self):
        evidence = replace(PARTIAL, outcome="terminal_no_fill", filled_units=0, remaining_units=10)
        self.assertEqual(reconcile_close(PENDING, evidence),
                         CloseDecision("retry_candidate", "no_fill_confirmed", 10))

    def test_full_close_has_no_retry_quantity(self):
        evidence = replace(PARTIAL, filled_units=10, remaining_units=0)
        self.assertEqual(reconcile_close(PENDING, evidence), CloseDecision("closed", "full_close_confirmed"))

    def test_invalid_quantity_or_terminal_outcome_cannot_release_the_request(self):
        for change in (dict(remaining_units=7), dict(filled_units=-1, remaining_units=11),
                       dict(filled_units=True, remaining_units=9), dict(outcome="terminal_no_fill"),
                       dict(filled_units=0, remaining_units=10)):
            with self.subTest(change=change):
                self.assertEqual(reconcile_close(PENDING, replace(PARTIAL, **change)),
                                 CloseDecision("hold", "quantity_mismatch"))
