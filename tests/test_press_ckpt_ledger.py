"""Unit tests for press_ckpt_ledger SQLite WAL persistence, idempotency, and rollbacks."""

import tempfile
import unittest
from pathlib import Path

from felt_dewater_align.nip_parity_bench.service import default_snapshot
from felt_dewater_align.press_ckpt_ledger.contracts import (
    LedgerValidationError,
    RuleVersionSnapshot,
    VersionConflictError,
)
from felt_dewater_align.press_ckpt_ledger.service import PressCkptLedgerService


class TestPressCkptLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.snap = default_snapshot()
        self.weights = (0.85, -0.35, 0.55, 0.42, 0.65)
        self.ledger = PressCkptLedgerService(":memory:", self.snap, self.weights, 19.5)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        res1 = self.ledger.commit_batch(
            batch_id="b-1",
            idempotency_key="idem-1",
            rule_version="v1.0.0",
            expected_revision=1,
            checkpoint_weights=self.weights,
            checkpoint_bias=19.6,
            step_index=1,
            accum_samples=10,
            accum_digest="dig-a",
            metrics={"loss": 0.1},
        )
        res2 = self.ledger.commit_batch(
            batch_id="b-1",
            idempotency_key="idem-1",
            rule_version="v1.0.0",
            expected_revision=1,
            checkpoint_weights=self.weights,
            checkpoint_bias=19.6,
            step_index=1,
            accum_samples=10,
            accum_digest="dig-a",
            metrics={"loss": 0.1},
        )
        self.assertFalse(res1.deduplicated)
        self.assertTrue(res2.deduplicated)
        self.assertEqual(res1.new_revision, res2.new_revision)

    def test_idempotency_key_conflict_with_different_payload_raises(self) -> None:
        self.ledger.commit_batch(
            batch_id="b-1",
            idempotency_key="idem-1",
            rule_version="v1.0.0",
            expected_revision=1,
            checkpoint_weights=self.weights,
            checkpoint_bias=19.6,
            step_index=1,
            accum_samples=10,
            accum_digest="dig-a",
            metrics={"loss": 0.1},
        )
        with self.assertRaises(LedgerValidationError):
            self.ledger.commit_batch(
                batch_id="b-1",
                idempotency_key="idem-1",
                rule_version="v1.0.0",
                expected_revision=1,
                checkpoint_weights=self.weights,
                checkpoint_bias=99.9,
                step_index=1,
                accum_samples=10,
                accum_digest="dig-b",
                metrics={"loss": 0.2},
            )

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        self.ledger.commit_batch(
            batch_id="b-1",
            idempotency_key="idem-1",
            rule_version="v1.0.0",
            expected_revision=1,
            checkpoint_weights=self.weights,
            checkpoint_bias=19.6,
            step_index=1,
            accum_samples=10,
            accum_digest="dig-a",
            metrics={},
        )
        with self.assertRaises(VersionConflictError):
            self.ledger.commit_batch(
                batch_id="b-2",
                idempotency_key="idem-2",
                rule_version="v1.0.0",
                expected_revision=1,
                checkpoint_weights=self.weights,
                checkpoint_bias=19.7,
                step_index=2,
                accum_samples=20,
                accum_digest="dig-b",
                metrics={},
            )

    def test_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        v2 = RuleVersionSnapshot.from_dict({**self.snap.to_dict(), "rule_version": "v2.0.0"})
        reg_v2 = self.ledger.register_rule_version(v2, expected_revision=1, activate=True)
        self.ledger.commit_batch(
            batch_id="b-v2",
            idempotency_key="idem-v2",
            rule_version="v2.0.0",
            expected_revision=reg_v2.revision,
            checkpoint_weights=(1.0, 1.0, 1.0, 1.0, 1.0),
            checkpoint_bias=21.0,
            step_index=1,
            accum_samples=8,
            accum_digest="dig-v2",
            metrics={},
        )
        rb = self.ledger.rollback_to_version("v1.0.0", expected_revision=reg_v2.revision + 1, reason="drift")
        self.assertEqual(rb.active_snapshot.rule_version, "v1.0.0")
        self.assertEqual(rb.frozen_batch_count, 1)
        self.assertEqual(self.ledger.get_latest_checkpoint().bias, 19.5)
        batches = {b["batch_id"]: b for b in self.ledger.list_batches()}
        self.assertEqual(batches["b-v2"]["status"], "FROZEN_STALE")

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        out = self.ledger.commit_batch(
            batch_id="b-late",
            idempotency_key="idem-late",
            rule_version="v1.0.0",
            expected_revision=1,
            checkpoint_weights=(0.1, 0.2, 0.3, 0.4, 0.5),
            checkpoint_bias=20.2,
            step_index=1,
            accum_samples=10,
            accum_digest="dig-late",
            metrics={},
        )
        entry = self.ledger.retract_batch("b-late", expected_revision=out.new_revision, reason="sensor fault")
        self.assertEqual(entry.status, "RETRACTED")
        self.assertEqual(self.ledger.get_latest_checkpoint().bias, 19.5)

    def test_wal_file_persistence_and_audit_trail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "press.sqlite3"
            store = PressCkptLedgerService(db_file, self.snap, self.weights, 19.5)
            store.commit_batch("b-wal", "idem-wal", "v1.0.0", 1, self.weights, 19.7, 1, 5, "d-wal", {"ok": True})
            store.close()

            reopened = PressCkptLedgerService(db_file, self.snap, self.weights, 19.5)
            self.assertEqual(reopened.get_active_snapshot().revision, 2)
            self.assertGreaterEqual(len(reopened.list_audit_events()), 2)
            reopened.close()


if __name__ == "__main__":
    unittest.main()
