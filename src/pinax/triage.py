"""Gate 1 backend: pending delta computation and revision-bound decisions.

The recommendation is a documented filename heuristic only — it suggests, it
never decides. Decisions are bound to an exact ``(doc_id, revision)`` pair from
the newest crawl snapshot; selections that no longer match the snapshot are
rejected as stale.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .config import TRIAGE_CSV, TRIAGE_FIELDNAMES, EtlError
from .inventory import load_inventory
from .state import (
    append_decisions,
    read_manifest,
    reconcile_manifest,
    state_lock,
    triage_decisions,
    utc_now,
)

RECOMMEND_NEW = "approve — new document"
RECOMMEND_CHANGED = "approve — changed revision; the earlier decision does not transfer"
RECOMMEND_DUP_NAME = "review — same filename appears under another document id"


def pending_delta(root: Path) -> list[dict]:
    """Inventory rows lacking a Gate 1 decision for their exact revision."""
    inventory = load_inventory(root)
    decided = triage_decisions(root)
    previous_ids = {doc_id for doc_id, _ in decided}

    names = Counter(Path(row["path"]).name for row in inventory.iter_rows(named=True))
    rows: list[dict] = []
    for row in inventory.iter_rows(named=True):
        key = (row["id"], row["revision"])
        if key in decided:
            continue
        if row["id"] in previous_ids:
            recommendation = RECOMMEND_CHANGED
        elif names[Path(row["path"]).name] > 1:
            recommendation = RECOMMEND_DUP_NAME
        else:
            recommendation = RECOMMEND_NEW
        rows.append({**row, "recommendation": recommendation})
    return rows


def record_decisions(root: Path, decisions: list[dict]) -> int:
    """Commit Gate 1 decisions after validating them against the live snapshot.

    Each item needs ``doc_id``, ``revision`` and ``decision`` (``approve`` or
    ``ignore``). A repeat of the currently effective decision is an idempotent
    no-op; an override is allowed only while the revision has not been
    extracted; conflicting choices for the same key inside one batch are
    rejected. Validation and writes run under the state lock.
    """
    with state_lock(root):
        inventory = load_inventory(root)
        current = {
            (row["id"], row["revision"])
            for row in inventory.iter_rows(named=True)
        }
        prior = triage_decisions(root)
        manifest = read_manifest(root)
        documents = manifest.get("documents", {})

        requested: dict[tuple[str, str], str] = {}
        for item in decisions:
            doc_id = str(item.get("doc_id", ""))
            revision = str(item.get("revision", ""))
            decision = str(item.get("decision", ""))
            if decision not in {"approve", "ignore"}:
                raise EtlError(f"invalid triage decision {decision!r} for {doc_id}")
            key = (doc_id, revision)
            if key in requested and requested[key] != decision:
                raise EtlError(
                    f"conflicting decisions for {doc_id} revision {revision} "
                    "in one batch"
                )
            requested[key] = decision

        batch: list[dict] = []
        for (doc_id, revision), decision in requested.items():
            if (doc_id, revision) not in current:
                raise EtlError(
                    f"stale selection for {doc_id}: revision is not in the "
                    "latest crawl; re-run `pinax crawl` and re-open "
                    "the triage view"
                )
            previous = prior.get((doc_id, revision))
            if previous == decision:
                continue  # idempotent repeat of the effective decision
            if previous is not None:
                entry = (
                    documents.get(doc_id, {})
                    .get("revisions", {})
                    .get(revision, {})
                )
                if entry.get("sha256") or entry.get("markdown_sha256") or entry.get(
                    "staged"
                ):
                    raise EtlError(
                        f"cannot override the {previous!r} decision for "
                        f"{doc_id}: the revision is already extracted"
                    )
            batch.append(
                {
                    "decided_at": utc_now(),
                    "doc_id": doc_id,
                    "revision": revision,
                    "decision": decision,
                }
            )
        appended = append_decisions(root / TRIAGE_CSV, TRIAGE_FIELDNAMES, batch)
        reconcile_manifest(
            root, inventory_rows=list(inventory.iter_rows(named=True))
        )
    return appended
