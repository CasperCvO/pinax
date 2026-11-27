"""Append-only decision logs plus a derived manifest under a single writer.

``data/state/triage.csv`` and ``data/state/review.csv`` are append-only event
logs (sorted per confirmed batch; later rows win). ``data/state/manifest.yml``
is a deterministic YAML view reconciled from those logs plus extraction facts
recorded by the pipeline. All mutations hold an ``fcntl.flock`` on
``data/state/.lock`` and replace files atomically via same-directory temp files.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import yaml

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX hosts
    fcntl = None

from .config import (
    LOCK_PATH,
    MANIFEST_YML,
    REVIEW_CSV,
    STATE_DIR,
    TRIAGE_CSV,
    EtlError,
)

# Statuses recorded by the pipeline itself that reconcile must not overwrite.
_PRESERVED_STATUSES = {"stale", "failed"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@contextmanager
def state_lock(root: Path) -> Iterator[None]:
    """Exclusive cross-process lock on ``data/state/.lock``."""
    if fcntl is None:
        raise EtlError(
            "Pinax requires POSIX file locking (Linux/Fedora)."
        )
    state_dir = root / STATE_DIR
    state_dir.mkdir(parents=True, exist_ok=True)
    with (root / LOCK_PATH).open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def atomic_write(path: Path, text: str) -> None:
    """Write *text* to *path* via a same-directory temp file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv_rows(path: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buffer.getvalue())


def append_decisions(
    path: Path, fieldnames: tuple[str, ...], new_rows: list[dict]
) -> int:
    """Append *new_rows* to *path*, sorted deterministically per batch.

    Returns the number of rows appended. Existing rows keep their order (the
    log stays logically append-only); only the incoming batch is sorted, by
    ``(doc_id, revision)``. Gates already suppress effective repeats, so no
    global dedup happens here.
    """
    existing = read_csv_rows(path)
    batch = sorted(
        new_rows,
        key=lambda row: (str(row.get("doc_id", "")), str(row.get("revision", ""))),
    )
    write_csv_rows(path, fieldnames, existing + batch)
    return len(batch)


def triage_decisions(root: Path) -> dict[tuple[str, str], str]:
    """Effective Gate 1 decisions keyed by (doc_id, revision); later rows win."""
    effective: dict[tuple[str, str], str] = {}
    for row in read_csv_rows(root / TRIAGE_CSV):
        if row.get("decision") in {"approve", "ignore"}:
            effective[(row.get("doc_id", ""), row.get("revision", ""))] = row["decision"]
    return effective


def review_decisions(root: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Effective Gate 2 decisions keyed by (doc_id, revision); later rows win."""
    effective: dict[tuple[str, str], dict[str, str]] = {}
    for row in read_csv_rows(root / REVIEW_CSV):
        if row.get("decision") in {"ready", "superseded"}:
            effective[(row.get("doc_id", ""), row.get("revision", ""))] = row
    return effective


def read_manifest(root: Path) -> dict:
    path = root / MANIFEST_YML
    data: dict = {"version": 1, "documents": {}}
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            data.update(loaded)
    data.setdefault("version", 1)
    data.setdefault("documents", {})
    return data


def write_manifest(root: Path, manifest: dict) -> None:
    atomic_write(
        root / MANIFEST_YML,
        yaml.safe_dump(manifest, sort_keys=True, allow_unicode=True),
    )


def get_revision(manifest: dict, doc_id: str, revision: str) -> dict | None:
    doc = manifest.get("documents", {}).get(doc_id)
    if not doc:
        return None
    return doc.get("revisions", {}).get(revision)


def reconcile_manifest(root: Path, inventory_rows: list[dict] | None = None) -> dict:
    """Rebuild derived revision statuses without losing extraction facts.

    Call under :func:`state_lock`. The manifest tracks only approved,
    reviewed, or previously processed revisions — undecided inventory rows and
    ignored decisions live solely in the CSV log. ``inventory_rows`` (newest
    crawl snapshot) only refreshes path/size metadata on tracked entries.
    """
    manifest = read_manifest(root)
    documents: dict = manifest["documents"]
    triage = triage_decisions(root)
    reviews = review_decisions(root)

    known = {
        (doc_id, rev)
        for doc_id, doc in documents.items()
        for rev, entry in doc.get("revisions", {}).items()
        if _has_extraction_facts(entry)
    }
    keys = (
        known
        | {key for key, decision in triage.items() if decision == "approve"}
        | set(reviews)
    )
    by_key = {(row["id"], row["revision"]): row for row in inventory_rows or []}

    # Drop rows that carry no decision and no recorded extraction facts.
    for doc_id in list(documents):
        revisions = documents[doc_id].get("revisions", {})
        for rev in list(revisions):
            if (doc_id, rev) not in keys and not _has_extraction_facts(revisions[rev]):
                del revisions[rev]
        if not revisions:
            del documents[doc_id]

    for doc_id, revision in keys:
        inv = by_key.get((doc_id, revision))
        doc = documents.setdefault(doc_id, {"source": None, "revisions": {}})
        if doc.get("source") is None and inv is not None:
            doc["source"] = inv["source_id"]
        revisions = doc.setdefault("revisions", {})
        entry = revisions.get(revision) or {}
        if inv is not None:
            entry["path"] = inv["path"]
            entry["size_bytes"] = inv["size_bytes"]
            entry["mtime_utc"] = inv["mtime_utc"]

        previous_status = entry.get("status")
        review = reviews.get((doc_id, revision))
        if review is not None:
            if review["decision"] == "ready":
                status = "ready"
                entry.pop("superseded_by", None)
            else:
                status = "superseded"
                entry["superseded_by"] = {
                    "document": review.get("target_doc_id") or doc_id,
                    "revision": review.get("target_revision", ""),
                }
        elif previous_status in _PRESERVED_STATUSES:
            status = previous_status
        elif _has_extraction_facts(entry):
            status = "extracted"
        elif triage.get((doc_id, revision)) == "approve":
            status = "approved"
        else:
            status = "pending"
        entry["status"] = status
        revisions[revision] = entry

    write_manifest(root, manifest)
    return manifest


def _has_extraction_facts(entry: dict) -> bool:
    return bool(entry.get("sha256") or entry.get("markdown_sha256") or entry.get("staged"))


def record_revision_facts(
    root: Path, doc_id: str, revision: str, facts: dict
) -> None:
    """Merge pipeline-recorded *facts* into one manifest revision entry."""
    manifest = read_manifest(root)
    doc = manifest["documents"].setdefault(doc_id, {"source": None, "revisions": {}})
    entry = doc["revisions"].setdefault(revision, {})
    entry.update(facts)
    for key in [key for key, value in entry.items() if value is None]:
        del entry[key]
    write_manifest(root, manifest)
