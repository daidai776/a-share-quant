"""Append-only, SHA-256 hash-chained audit ledger for event sourcing & compliance verification."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

from config.settings import STORAGE_DIR

AUDIT_LOG_PATH = STORAGE_DIR / "audit" / "audit_chain.jsonl"


def _compute_hash(record_without_hash: dict[str, Any]) -> str:
    canonical = json.dumps(record_without_hash, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLedger:
    """Immutable append-only audit log with SHA-256 chain linking every trading lifecycle event."""

    def __init__(self, path: Path = AUDIT_LOG_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._last_hash = self._load_tail()

    def _load_tail(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, "GENESIS"
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return 0, "GENESIS"
        last = json.loads(lines[-1])
        return int(last["seq"]), str(last["hash"])

    def append(self, event_type: str, payload: dict[str, Any], order_id: str | None = None) -> dict[str, Any]:
        """Append a single immutable event with microsecond local timestamp and hash link."""
        self._seq += 1
        body = {
            "seq": self._seq,
            "ts": datetime.now().astimezone().isoformat(timespec="microseconds"),
            "event_type": event_type,
            "order_id": order_id,
            "payload": payload,
            "prev_hash": self._last_hash,
        }
        digest = _compute_hash(body)
        record = {**body, "hash": digest}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self._last_hash = digest
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def verify_chain(self) -> tuple[bool, str]:
        """Verify cryptographic hash chain continuity and strict sequence ordering."""
        records = self.read_all()
        if not records:
            return True, "Audit log is empty (valid genesis state)."
        prev_hash = "GENESIS"
        expected_seq = 1
        for rec in records:
            if int(rec.get("seq", -1)) != expected_seq:
                return False, f"Sequence break at seq={rec.get('seq')} (expected {expected_seq})."
            if rec.get("prev_hash") != prev_hash:
                return False, f"Broken hash link at seq={expected_seq}."
            body = {k: v for k, v in rec.items() if k != "hash"}
            recalc = _compute_hash(body)
            if recalc != rec.get("hash"):
                return False, f"Tampered record detected at seq={expected_seq}."
            prev_hash = recalc
            expected_seq += 1
        return True, f"Verified {len(records)} immutable audit events (head hash {prev_hash[:12]}...)."

    def verify_risk_before_submit(self) -> tuple[bool, str]:
        """Compliance proof: every order that reached SUBMITTED must have an earlier RISK_CHECK=APPROVED."""
        records = self.read_all()
        approved_seq: dict[str, int] = {}
        submitted_checked = 0
        for rec in records:
            oid = rec.get("order_id")
            if not oid:
                continue
            etype = rec.get("event_type")
            payload = rec.get("payload", {})
            if etype == "RISK_CHECK" and payload.get("approved") is True:
                approved_seq.setdefault(oid, int(rec["seq"]))
            elif etype == "ORDER_STATE" and payload.get("to_state") == "SUBMITTED":
                submitted_checked += 1
                if oid not in approved_seq or approved_seq[oid] >= int(rec["seq"]):
                    return False, f"Compliance violation: order {oid} reached SUBMITTED at seq={rec['seq']} without prior RISK_CHECK approval."
        return True, f"Compliance passed: all {submitted_checked} submitted order(s) have prior RISK_CHECK approval."
