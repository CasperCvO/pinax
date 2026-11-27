"""Gate 2 backend: extracted revisions, dedup hints, and ready/superseded.

No automated dedup or verification decides anything here: identical
*normalized Markdown* is surfaced as a *hint*, and every ``ready`` or
``superseded`` outcome is a revision-bound human decision. Marking ``ready``
supersedes any previously ready revision of the same document; marking
``superseded`` requires a target ``(doc_id, revision)`` that is ready and not
being retired in the same batch, which keeps supersession chains acyclic.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .config import REVIEW_CSV, REVIEW_FIELDNAMES, EtlError
from .state import (
    append_decisions,
    read_manifest,
    reconcile_manifest,
    review_decisions,
    state_lock,
    utc_now,
)

_LOCATOR_NOTES = {
    ".docx": "approximate page markers — layout approximation, not visual extraction",
    ".xlsx": "sheet/range locators — text-only in this phase",
    ".pptx": "slide numbers — screening candidates are recommendations, not vision output",
}

_PREVIEW_CHARS = 320


def _locator_note(path: str) -> str:
    return _LOCATOR_NOTES.get(Path(path).suffix.lower(), "page markers")


def _preview(root: Path, entry: dict) -> str:
    staged = entry.get("staged")
    if not staged:
        return ""
    path = root / staged
    if not path.is_file():
        return ""
    text = " ".join(path.read_text(encoding="utf-8").split())
    return text[:_PREVIEW_CHARS]


def list_review_items(root: Path) -> list[dict]:
    """Extracted/ready revisions with screening results and duplicate hints."""
    manifest = read_manifest(root)
    by_markdown: dict[str, list[str]] = defaultdict(list)
    entries: list[tuple[str, str, dict]] = []
    for doc_id, doc in sorted(manifest.get("documents", {}).items()):
        for revision, entry in sorted(doc.get("revisions", {}).items()):
            if entry.get("status") in {"extracted", "ready", "superseded"}:
                entries.append((doc_id, revision, entry))
                digest = entry.get("markdown_sha256")
                if digest:
                    by_markdown[digest].append(f"{doc_id}@{revision}")
    items: list[dict] = []
    for doc_id, revision, entry in entries:
        screening = entry.get("screening") or {}
        digest = entry.get("markdown_sha256")
        self_key = f"{doc_id}@{revision}"
        others = [k for k in by_markdown.get(digest, []) if k != self_key]
        items.append(
            {
                "doc_id": doc_id,
                "revision": revision,
                "path": entry.get("path", ""),
                "status": entry.get("status", ""),
                "recommended_strategy": screening.get("recommended_strategy", ""),
                "candidate_units": screening.get("candidate_units", 0),
                "total_units": screening.get("total_units", 0),
                "vision_ratio": screening.get("vision_ratio", 0.0),
                "candidate_reasons": "; ".join(
                    f"unit {c.get('unit')}: {', '.join(c.get('reasons') or [])}"
                    for c in screening.get("candidates", [])
                ),
                "locator_note": _locator_note(entry.get("path", "")),
                "dedup_hint": (
                    f"identical normalized text as {', '.join(sorted(others))}"
                    if others
                    else ""
                ),
                "preview": _preview(root, entry),
                "staged": entry.get("staged", ""),
            }
        )
    return items


def record_decisions(root: Path, decisions: list[dict]) -> int:
    """Commit Gate 2 decisions bound to exact revisions, under the state lock.

    ``action`` is ``ready`` or ``superseded``. ``superseded`` requires
    ``target_doc_id`` + ``target_revision`` naming a revision that is (and
    stays) ready; cross-document targets are allowed. ``ready`` restores a
    ``superseded`` revision by superseding the currently ready revision of
    the same document. A batch may mark at most one revision per document
    ready, rejects conflicting actions for the same revision, and emits a
    ``superseded`` event for the previously ready revision.
    """
    with state_lock(root):
        manifest = read_manifest(root)
        documents = manifest.get("documents", {})
        reviews = review_decisions(root)

        simulated = {
            (doc_id, rev): (entry or {}).get("status", "")
            for doc_id, doc in documents.items()
            for rev, entry in (doc.get("revisions", {}) or {}).items()
        }
        retiring: set[tuple[str, str]] = set()
        ready_marked: set[str] = set()
        batch: list[dict] = []

        requested: dict[tuple[str, str], tuple[str, str, str]] = {}
        for item in decisions:
            doc_id = str(item.get("doc_id", ""))
            revision = str(item.get("revision", ""))
            choice = (
                str(item.get("action", "")),
                str(item.get("target_doc_id", "") or ""),
                str(item.get("target_revision", "") or ""),
            )
            key = (doc_id, revision)
            if key in requested:
                if requested[key] != choice:
                    raise EtlError(
                        f"conflicting actions for {doc_id} revision "
                        f"{revision} in one submission"
                    )
                continue  # identical repeat inside one submission
            requested[key] = choice

        for key in sorted(requested):
            action, target_doc_id, target_revision = requested[key]
            doc_id, revision = key
            status = simulated.get(key, "")
            prior = reviews.get(key)
            if action == "ready":
                if (
                    prior is not None
                    and prior["decision"] == "ready"
                    and status == "ready"
                ):
                    continue  # idempotent repeat
                if status not in {"extracted", "superseded"}:
                    raise EtlError(
                        f"stale or invalid review selection for {doc_id}: "
                        f"revision {revision} has status {status!r}, "
                        "expected extracted or superseded"
                    )
                if doc_id in ready_marked:
                    raise EtlError(
                        f"only one revision of {doc_id} can be marked ready "
                        "per submission"
                    )
                ready_marked.add(doc_id)
                batch.append(
                    {
                        "decided_at": utc_now(),
                        "doc_id": doc_id,
                        "revision": revision,
                        "decision": "ready",
                        "target_doc_id": "",
                        "target_revision": "",
                    }
                )
                simulated[key] = "ready"
                # Keep one ready revision per document.
                for other_key, other_status in simulated.items():
                    other_doc, other_rev = other_key
                    if (
                        other_doc == doc_id
                        and other_rev != revision
                        and other_status == "ready"
                    ):
                        batch.append(
                            {
                                "decided_at": utc_now(),
                                "doc_id": other_doc,
                                "revision": other_rev,
                                "decision": "superseded",
                                "target_doc_id": doc_id,
                                "target_revision": revision,
                            }
                        )
                        simulated[other_key] = "superseded"
                        retiring.add(other_key)
            elif action == "superseded":
                if (
                    prior is not None
                    and prior["decision"] == "superseded"
                    and (prior.get("target_doc_id") or doc_id) == target_doc_id
                    and prior.get("target_revision") == target_revision
                    and status == "superseded"
                ):
                    continue  # idempotent repeat
                if status not in {"extracted", "ready"}:
                    raise EtlError(
                        f"stale or invalid review selection for {doc_id}: "
                        f"revision {revision} has status {status!r}, "
                        "expected extracted"
                    )
                target_key = (target_doc_id, target_revision)
                if target_key == key:
                    raise EtlError("a revision cannot supersede itself")
                if simulated.get(target_key) != "ready":
                    raise EtlError(
                        f"superseded target {target_doc_id}@{target_revision} "
                        "is not ready"
                    )
                if target_key in retiring:
                    raise EtlError(
                        f"superseded target {target_doc_id}@{target_revision} "
                        "is retired by this same batch"
                    )
                batch.append(
                    {
                        "decided_at": utc_now(),
                        "doc_id": doc_id,
                        "revision": revision,
                        "decision": "superseded",
                        "target_doc_id": target_doc_id,
                        "target_revision": target_revision,
                    }
                )
                simulated[key] = "superseded"
                retiring.add(key)
            else:
                raise EtlError(f"invalid review action {action!r} for {doc_id}")
        # Drop semantic duplicates (a manual supersede can coincide with an
        # automatic retirement), then verify every supersession target still
        # ends ready so nothing retires a referenced replacement.
        seen_rows: set[tuple[str, str, str, str, str]] = set()
        unique_batch: list[dict] = []
        for row in batch:
            semantic = (
                row["doc_id"],
                row["revision"],
                row["decision"],
                row["target_doc_id"],
                row["target_revision"],
            )
            if semantic in seen_rows:
                continue
            seen_rows.add(semantic)
            unique_batch.append(row)
        batch = unique_batch
        for row in batch:
            if row["decision"] == "superseded":
                target = (row["target_doc_id"], row["target_revision"])
                if simulated.get(target) != "ready":
                    raise EtlError(
                        f"superseded target {target[0]}@{target[1]} is not "
                        "ready after applying this batch"
                    )
        appended = append_decisions(root / REVIEW_CSV, REVIEW_FIELDNAMES, batch)
        reconcile_manifest(root)
    return appended
