"""SQLite WAL ledger service for rule versions, checkpoints, idempotency, and rollbacks."""

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Sequence

from felt_dewater_align.press_ckpt_ledger.contracts import (
    BatchLedgerEntry,
    CommitOutcome,
    LedgerValidationError,
    ModelCheckpoint,
    RollbackOutcome,
    RuleVersionSnapshot,
    VersionConflictError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _digest_payload(data: dict[str, object]) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PressCkptLedgerService:
    """Transactional checkpoint and rule version ledger backed by SQLite WAL."""

    def __init__(
        self,
        db_path: str | Path,
        initial_snapshot: RuleVersionSnapshot,
        initial_weights: Sequence[float],
        initial_bias: float,
    ) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=3000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()
        self._seed_if_empty(initial_snapshot, initial_weights, initial_bias)

    def _init_schema(self) -> None:
        self._conn.executescript(
            "CREATE TABLE IF NOT EXISTS rule_versions ("
            "rule_version TEXT PRIMARY KEY, base_revision INTEGER NOT NULL, "
            "params_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
            "CREATE TABLE IF NOT EXISTS checkpoints ("
            "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, "
            "revision INTEGER NOT NULL, step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, "
            "bias REAL NOT NULL, accum_samples INTEGER NOT NULL, accum_digest TEXT NOT NULL, "
            "status TEXT NOT NULL, created_at_ms INTEGER NOT NULL, "
            "FOREIGN KEY (rule_version) REFERENCES rule_versions(rule_version));"
            "CREATE TABLE IF NOT EXISTS ledger_meta ("
            "id INTEGER PRIMARY KEY CHECK (id = 1), active_rule_version TEXT NOT NULL, "
            "active_revision INTEGER NOT NULL, latest_checkpoint_id INTEGER NOT NULL);"
            "CREATE TABLE IF NOT EXISTS batch_commits ("
            "batch_id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE, "
            "rule_version TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL, "
            "payload_digest TEXT NOT NULL, metrics_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
            "CREATE TABLE IF NOT EXISTS audit_events ("
            "event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, "
            "rule_version TEXT NOT NULL, revision INTEGER NOT NULL, batch_id TEXT, "
            "detail_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
        )

    def _seed_if_empty(self, snapshot: RuleVersionSnapshot, initial_weights: Sequence[float], initial_bias: float) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            if self._conn.execute("SELECT COUNT(*) AS cnt FROM ledger_meta;").fetchone()["cnt"] > 0:
                self._conn.execute("COMMIT;")
                return
            now_ms = snapshot.created_at_ms or _now_ms()
            self._conn.execute(
                "INSERT INTO rule_versions(rule_version, base_revision, params_json, created_at_ms) VALUES (?, ?, ?, ?);",
                (snapshot.rule_version, snapshot.revision, json.dumps(snapshot.to_dict()), now_ms),
            )
            ckpt_id = self._insert_checkpoint(snapshot.rule_version, snapshot.revision, 0, initial_weights, initial_bias, 0, "seed", now_ms)
            self._conn.execute(
                "INSERT INTO ledger_meta(id, active_rule_version, active_revision, latest_checkpoint_id) VALUES (1, ?, ?, ?);",
                (snapshot.rule_version, snapshot.revision, ckpt_id),
            )
            self._insert_audit("SEED_LEDGER", snapshot.rule_version, snapshot.revision, None, {"checkpoint_id": ckpt_id}, now_ms)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def _insert_checkpoint(
        self, rule_version: str, revision: int, step_index: int,
        weights: Sequence[float], bias: float, accum_samples: int, accum_digest: str, now_ms: int,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO checkpoints(rule_version, revision, step_index, weights_json, bias, "
            "accum_samples, accum_digest, status, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?);",
            (rule_version, revision, int(step_index), json.dumps([float(w) for w in weights]), float(bias), int(accum_samples), accum_digest, now_ms),
        )
        return int(cur.lastrowid)

    def _insert_audit(self, event_type: str, rule_version: str, revision: int, batch_id: str | None, detail: dict[str, object], created_at_ms: int | None = None) -> None:
        self._conn.execute(
            "INSERT INTO audit_events(event_type, rule_version, revision, batch_id, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?);",
            (event_type, rule_version, revision, batch_id, json.dumps(detail, sort_keys=True), created_at_ms or _now_ms()),
        )

    def close(self) -> None:
        self._conn.close()

    def get_active_snapshot(self) -> RuleVersionSnapshot:
        meta = self._conn.execute("SELECT active_rule_version, active_revision FROM ledger_meta WHERE id = 1;").fetchone()
        row = self._conn.execute("SELECT params_json FROM rule_versions WHERE rule_version = ?;", (meta["active_rule_version"],)).fetchone()
        data = json.loads(row["params_json"])
        data["revision"] = int(meta["active_revision"])
        return RuleVersionSnapshot.from_dict(data)

    def get_snapshot(self, rule_version: str) -> RuleVersionSnapshot:
        row = self._conn.execute("SELECT params_json FROM rule_versions WHERE rule_version = ?;", (rule_version,)).fetchone()
        if row is None:
            raise LedgerValidationError(f"Unknown rule_version: {rule_version}")
        return RuleVersionSnapshot.from_dict(json.loads(row["params_json"]))

    def register_rule_version(
        self, snapshot: RuleVersionSnapshot, expected_revision: int, activate: bool = True,
        initial_weights: Sequence[float] | None = None, initial_bias: float | None = None,
    ) -> RuleVersionSnapshot:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            meta = self._conn.execute("SELECT active_revision, latest_checkpoint_id FROM ledger_meta WHERE id = 1;").fetchone()
            if int(meta["active_revision"]) != expected_revision:
                raise VersionConflictError(f"Optimistic lock mismatch: expected {expected_revision}, active is {meta['active_revision']}")
            now_ms = _now_ms()
            new_rev = int(meta["active_revision"]) + 1
            stored = RuleVersionSnapshot.from_dict({**snapshot.to_dict(), "revision": new_rev, "created_at_ms": now_ms})
            self._conn.execute(
                "INSERT OR REPLACE INTO rule_versions(rule_version, base_revision, params_json, created_at_ms) VALUES (?, ?, ?, ?);",
                (stored.rule_version, new_rev, json.dumps(stored.to_dict()), now_ms),
            )
            if activate:
                base_ckpt = self._row_to_ckpt(self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?;", (meta["latest_checkpoint_id"],)).fetchone())
                w = list(initial_weights) if initial_weights is not None else list(base_ckpt.weights)
                b = float(initial_bias) if initial_bias is not None else base_ckpt.bias
                ckpt_id = self._insert_checkpoint(stored.rule_version, new_rev, base_ckpt.step_index, w, b, 0, f"switch:{stored.rule_version}", now_ms)
                self._conn.execute("UPDATE ledger_meta SET active_rule_version = ?, active_revision = ?, latest_checkpoint_id = ? WHERE id = 1;", (stored.rule_version, new_rev, ckpt_id))
            self._insert_audit("REGISTER_RULE_VERSION", stored.rule_version, new_rev, None, {"activate": activate}, now_ms)
            self._conn.execute("COMMIT;")
            return stored
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_latest_checkpoint(self, rule_version: str | None = None) -> ModelCheckpoint:
        if rule_version is None:
            meta = self._conn.execute("SELECT latest_checkpoint_id FROM ledger_meta WHERE id = 1;").fetchone()
            row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?;", (meta["latest_checkpoint_id"],)).fetchone()
        else:
            row = self._conn.execute("SELECT * FROM checkpoints WHERE rule_version = ? AND status = 'ACTIVE' ORDER BY checkpoint_id DESC LIMIT 1;", (rule_version,)).fetchone()
        if row is None:
            raise LedgerValidationError(f"No active checkpoint found for rule_version={rule_version}")
        return self._row_to_ckpt(row)

    def commit_batch(
        self, batch_id: str, idempotency_key: str, rule_version: str, expected_revision: int,
        checkpoint_weights: Sequence[float], checkpoint_bias: float, step_index: int,
        accum_samples: int, accum_digest: str, metrics: dict[str, object], status: str = "COMMITTED",
    ) -> CommitOutcome:
        if not batch_id or not idempotency_key:
            raise LedgerValidationError("batch_id and idempotency_key must be non-empty")
        payload_digest = _digest_payload({
            "batch_id": batch_id, "rule_version": rule_version,
            "weights": [round(float(x), 12) for x in checkpoint_weights],
            "bias": round(float(checkpoint_bias), 12), "accum_digest": accum_digest, "status": status,
        })
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE idempotency_key = ?;", (idempotency_key,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise LedgerValidationError(f"Idempotency key conflict for key={idempotency_key}")
                meta = self._conn.execute("SELECT active_revision, latest_checkpoint_id FROM ledger_meta WHERE id = 1;").fetchone()
                ckpt = self._row_to_ckpt(self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?;", (meta["latest_checkpoint_id"],)).fetchone())
                entry = self._row_to_batch(existing)
                self._conn.execute("COMMIT;")
                return CommitOutcome(batch_entry=entry, checkpoint=ckpt, new_revision=int(meta["active_revision"]), deduplicated=True)

            meta = self._conn.execute("SELECT active_rule_version, active_revision, latest_checkpoint_id FROM ledger_meta WHERE id = 1;").fetchone()
            active_ver, active_rev = str(meta["active_rule_version"]), int(meta["active_revision"])
            if rule_version != active_ver or expected_revision != active_rev:
                self._insert_audit("REJECT_STALE_COMMIT", active_ver, active_rev, batch_id, {"submitted_version": rule_version, "expected_revision": expected_revision})
                self._conn.execute("COMMIT;")
                raise VersionConflictError(f"Stale commit rejected: active=({active_ver}, {active_rev}), submitted=({rule_version}, {expected_revision})")

            now_ms, new_rev = _now_ms(), active_rev + 1
            if status == "COMMITTED":
                ckpt_id = self._insert_checkpoint(rule_version, new_rev, step_index, checkpoint_weights, checkpoint_bias, accum_samples, accum_digest, now_ms)
                self._conn.execute("UPDATE ledger_meta SET active_revision = ?, latest_checkpoint_id = ? WHERE id = 1;", (new_rev, ckpt_id))
            else:
                ckpt_id = int(meta["latest_checkpoint_id"])
                self._conn.execute("UPDATE ledger_meta SET active_revision = ? WHERE id = 1;", (new_rev,))

            self._conn.execute(
                "INSERT INTO batch_commits(batch_id, idempotency_key, rule_version, revision, status, payload_digest, metrics_json, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                (batch_id, idempotency_key, rule_version, new_rev, status, payload_digest, json.dumps(metrics, sort_keys=True), now_ms),
            )
            self._insert_audit(f"BATCH_{status}", rule_version, new_rev, batch_id, metrics, now_ms)
            entry = self._row_to_batch(self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?;", (batch_id,)).fetchone())
            ckpt = self._row_to_ckpt(self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?;", (ckpt_id,)).fetchone())
            self._conn.execute("COMMIT;")
            return CommitOutcome(batch_entry=entry, checkpoint=ckpt, new_revision=new_rev, deduplicated=False)
        except VersionConflictError:
            raise
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def rollback_to_version(self, target_rule_version: str, expected_revision: int, reason: str) -> RollbackOutcome:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            active_rev = int(self._conn.execute("SELECT active_revision FROM ledger_meta WHERE id = 1;").fetchone()["active_revision"])
            if expected_revision != active_rev:
                raise VersionConflictError(f"Rollback optimistic lock mismatch: expected={expected_revision}, active={active_rev}")
            ver_row = self._conn.execute("SELECT params_json FROM rule_versions WHERE rule_version = ?;", (target_rule_version,)).fetchone()
            if ver_row is None:
                raise LedgerValidationError(f"Target rule_version not found: {target_rule_version}")
            ckpt_row = self._conn.execute("SELECT * FROM checkpoints WHERE rule_version = ? AND status = 'ACTIVE' ORDER BY checkpoint_id DESC LIMIT 1;", (target_rule_version,)).fetchone()
            if ckpt_row is None:
                raise LedgerValidationError(f"No valid checkpoint to restore for {target_rule_version}")

            now_ms, new_rev = _now_ms(), active_rev + 1
            cur_b = self._conn.execute("UPDATE batch_commits SET status = 'FROZEN_STALE' WHERE rule_version != ? AND status = 'COMMITTED';", (target_rule_version,))
            cur_c = self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE rule_version != ? AND status = 'ACTIVE';", (target_rule_version,))
            self._conn.execute("UPDATE ledger_meta SET active_rule_version = ?, active_revision = ?, latest_checkpoint_id = ? WHERE id = 1;", (target_rule_version, new_rev, int(ckpt_row["checkpoint_id"])))
            self._insert_audit("POLICY_ROLLBACK", target_rule_version, new_rev, None, {"reason": reason, "frozen_batches": cur_b.rowcount, "frozen_checkpoints": cur_c.rowcount}, now_ms)
            snap_data = json.loads(ver_row["params_json"])
            snap_data["revision"] = new_rev
            self._conn.execute("COMMIT;")
            return RollbackOutcome(RuleVersionSnapshot.from_dict(snap_data), self._row_to_ckpt(ckpt_row), int(cur_b.rowcount), int(cur_c.rowcount), new_rev, reason)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def retract_batch(self, batch_id: str, expected_revision: int, reason: str) -> BatchLedgerEntry:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            meta = self._conn.execute("SELECT active_rule_version, active_revision FROM ledger_meta WHERE id = 1;").fetchone()
            active_rev = int(meta["active_revision"])
            if expected_revision != active_rev:
                raise VersionConflictError(f"Retract lock mismatch: expected={expected_revision}, active={active_rev}")
            row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?;", (batch_id,)).fetchone()
            if row is None:
                raise LedgerValidationError(f"Unknown batch_id for retraction: {batch_id}")
            batch_rev, now_ms, new_rev = int(row["revision"]), _now_ms(), active_rev + 1
            self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE batch_id = ?;", (batch_id,))
            self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE revision >= ? AND status = 'ACTIVE';", (batch_rev,))
            fallback = self._conn.execute("SELECT checkpoint_id FROM checkpoints WHERE status = 'ACTIVE' ORDER BY checkpoint_id DESC LIMIT 1;").fetchone()
            if fallback is not None:
                self._conn.execute("UPDATE ledger_meta SET active_revision = ?, latest_checkpoint_id = ? WHERE id = 1;", (new_rev, int(fallback["checkpoint_id"])))
            else:
                self._conn.execute("UPDATE ledger_meta SET active_revision = ? WHERE id = 1;", (new_rev,))
            self._insert_audit("BATCH_RETRACTED", str(meta["active_rule_version"]), new_rev, batch_id, {"reason": reason, "retracted_revision": batch_rev}, now_ms)
            updated = self._row_to_batch(self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?;", (batch_id,)).fetchone())
            self._conn.execute("COMMIT;")
            return updated
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def list_batches(self, limit: int = 50) -> list[dict[str, object]]:
        rows = self._conn.execute("SELECT * FROM batch_commits ORDER BY created_at_ms DESC, rowid DESC LIMIT ?;", (int(limit),)).fetchall()
        return [
            {
                "batch_id": str(r["batch_id"]), "idempotency_key": str(r["idempotency_key"]),
                "rule_version": str(r["rule_version"]), "revision": int(r["revision"]),
                "status": str(r["status"]), "payload_digest": str(r["payload_digest"]),
                "metrics": json.loads(r["metrics_json"]), "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]

    def list_audit_events(self, limit: int = 50) -> list[dict[str, object]]:
        rows = self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?;", (int(limit),)).fetchall()
        return [
            {
                "event_id": int(r["event_id"]), "event_type": str(r["event_type"]),
                "rule_version": str(r["rule_version"]), "revision": int(r["revision"]),
                "batch_id": r["batch_id"], "detail": json.loads(r["detail_json"]), "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_ckpt(row: sqlite3.Row) -> ModelCheckpoint:
        return ModelCheckpoint(
            int(row["checkpoint_id"]), str(row["rule_version"]), int(row["revision"]), int(row["step_index"]),
            tuple(float(x) for x in json.loads(row["weights_json"])), float(row["bias"]),
            int(row["accum_samples"]), str(row["accum_digest"]), str(row["status"]), int(row["created_at_ms"]),
        )

    @staticmethod
    def _row_to_batch(row: sqlite3.Row) -> BatchLedgerEntry:
        return BatchLedgerEntry(
            str(row["batch_id"]), str(row["idempotency_key"]), str(row["rule_version"]), int(row["revision"]),
            str(row["status"]), str(row["payload_digest"]), json.loads(row["metrics_json"]), int(row["created_at_ms"]),
        )
