"""Single-fetch local extraction of approved revisions.

Each approved (or previously failed) revision is fetched once into a private
``TemporaryDirectory``, validated against its recorded revision token before
and after the fetch, hashed incrementally, screened for visual candidates,
and converted to Markdown with ``vision_mode="off"`` — no API key is used
even if one is present in the environment. Only normalized Markdown leaves
scratch: the leading upstream wikilink, generated sidecar/embedded image
references, and image payloads are removed while page/slide/sheet locators
and native text are preserved. Staged files are named by the *Markdown*
digest, so identical text from different raw bytes deduplicates.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from pdf_to_md import convert_office, convert_pdf, screen_document

from .config import (
    STAGED_DIR,
    EtlError,
    Source,
    load_config,
)
from .inventory import (
    _mtime_iso,
    _normalize_remote_mtime,
    load_inventory,
    revision_token,
)
from .rclone import run_rclone
from .state import (
    atomic_write,
    read_manifest,
    record_revision_facts,
    state_lock,
    utc_now,
)

_SCREENED_SUFFIXES = frozenset({".pdf", ".pptx", ".docx"})

_LEADING_WIKILINK = re.compile(r"^\s*\[\[[^\]]+\]\]\s*$")
_OBSIDIAN_EMBED = re.compile(r"!\[\[[^\]]*\]\]")
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_BLANK_RUNS = re.compile(r"\n{3,}")


class _StaleRevision(EtlError):
    """Source bytes changed since approval; returns the revision to triage."""

    def __init__(self, item_path: str) -> None:
        super().__init__(f"source file changed since approval: {item_path}")


class _TransientError(EtlError):
    """Reachability/response problems; retryable on the next extract run."""


def normalize_markdown(text: str) -> str:
    """Strip provenance wikilinks and image payloads; keep locator comments."""
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and _LEADING_WIKILINK.match(lines[0]):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    body = "\n".join(lines)
    body = _OBSIDIAN_EMBED.sub("", body)
    body = _MARKDOWN_IMAGE.sub("", body)
    body = _BLANK_RUNS.sub("\n\n", body)
    return body.strip() + "\n"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_item_path(item_path: str) -> None:
    """Reject absolute paths and parent traversal in inventory item paths."""
    if not item_path or Path(item_path).is_absolute():
        raise EtlError(f"unsafe inventory path: {item_path!r}")
    if any(part in {"..", ""} for part in Path(item_path).parts):
        raise EtlError(f"unsafe inventory path: {item_path!r}")


def _local_revision(path: Path) -> str:
    stat = path.stat()
    return revision_token(_mtime_iso(stat.st_mtime), stat.st_size)


def _fetch_local(
    source: Source, item_path: str, expected_revision: str, target: Path
) -> None:
    _safe_item_path(item_path)
    root = Path(source.root)
    # Reject symlink components *before* resolving — resolve() would hide them.
    candidate = root
    for part in Path(item_path).parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise EtlError(f"symlink path component refused: {candidate}")
    if not candidate.is_file():
        raise EtlError(f"not a regular file: {candidate}")
    if _local_revision(candidate) != expected_revision:
        raise _StaleRevision(item_path)
    shutil.copyfile(candidate, target)
    if _local_revision(candidate) != expected_revision:
        raise _StaleRevision(item_path)


def _remote_revision(
    source: Source, item_path: str, expected_item_id: str | None
) -> str:
    """Return the live revision token via ``rclone lsjson --stat``.

    Raises :class:`_TransientError` when rclone fails or the response cannot
    be matched to the inventoried item.
    """
    proc = run_rclone(
        "lsjson", "--stat", f"{source.root.rstrip('/')}/{item_path}"
    )
    if proc.returncode != 0:
        raise _TransientError(
            f"rclone lsjson --stat failed for {item_path}: {proc.stderr.strip()}"
        )
    try:
        parsed = json.loads(proc.stdout or "")
    except json.JSONDecodeError as exc:
        raise _TransientError(
            f"rclone lsjson --stat returned invalid JSON for {item_path}"
        ) from exc
    entry = parsed[0] if isinstance(parsed, list) and parsed else parsed
    if not isinstance(entry, dict) or "Size" not in entry or "ModTime" not in entry:
        raise _TransientError(f"rclone lsjson --stat found no item for {item_path}")
    if (
        expected_item_id
        and expected_item_id != item_path
        and str(entry.get("ID")) != expected_item_id
    ):
        raise _TransientError(
            f"rclone item ID mismatch for {item_path}: {entry.get('ID')}"
        )
    return revision_token(
        _normalize_remote_mtime(entry["ModTime"]), int(entry["Size"])
    )


def _fetch_remote(
    source: Source,
    item_path: str,
    expected_revision: str,
    target: Path,
    *,
    expected_item_id: str | None = None,
) -> None:
    _safe_item_path(item_path)
    if _remote_revision(source, item_path, expected_item_id) != expected_revision:
        raise _StaleRevision(item_path)
    proc = run_rclone(
        "copyto",
        f"{source.root.rstrip('/')}/{item_path}",
        str(target),
        timeout=1800,
    )
    if proc.returncode != 0:
        raise _TransientError(
            f"rclone copyto failed for {item_path}: {proc.stderr.strip()}"
        )
    if _remote_revision(source, item_path, expected_item_id) != expected_revision:
        raise _StaleRevision(item_path)


def screen_document_units(source: Path) -> dict:
    """Screen PDF/PPTX/DOCX for visual candidates; other types are not screened."""
    suffix = source.suffix.lower()
    if suffix in _SCREENED_SUFFIXES:
        report = screen_document(source)
        return {
            "total_units": report.total_units,
            "candidate_units": report.candidate_units,
            "vision_ratio": report.vision_ratio,
            "recommended_strategy": report.recommended_strategy,
            "candidates": [
                {
                    "unit": unit.unit_number,
                    "reasons": list(unit.reasons),
                    "needs_full_page": unit.needs_full_page,
                }
                for unit in report.units
                if unit.is_candidate
            ],
        }
    return {"recommended_strategy": "not_screened", "candidates": []}


def extract_to_markdown(source: Path, scratch: Path) -> dict:
    """Screen then convert one fetched file; only normalized text is returned."""
    screening = screen_document_units(source)
    converter = convert_pdf if source.suffix.lower() == ".pdf" else convert_office
    scratch_md = scratch / "converted.md"
    converter(source, scratch_md, vision_mode="off")
    normalized = normalize_markdown(scratch_md.read_text(encoding="utf-8"))
    return {"screening": screening, "markdown": normalized}


def _mark(root: Path, doc_id: str, revision: str, status: str, message: str) -> None:
    with state_lock(root):
        record_revision_facts(
            root, doc_id, revision, {"status": status, "error": message}
        )


def extract_revision(
    root: Path,
    source: Source,
    doc_id: str,
    revision: str,
    entry: dict,
    *,
    item_id: str | None = None,
) -> dict:
    """Fetch, screen, convert, stage, and mark one approved revision."""
    item_path = entry.get("path", "")
    suffix = Path(item_path).suffix.lower()
    with tempfile.TemporaryDirectory(prefix="pinax-") as temp_dir:
        scratch = Path(temp_dir)
        fetched = scratch / f"source{suffix}"
        if source.kind == "local":
            _fetch_local(source, item_path, revision, fetched)
        else:
            _fetch_remote(
                source, item_path, revision, fetched, expected_item_id=item_id
            )
        sha256 = _sha256_file(fetched)
        result = extract_to_markdown(fetched, scratch)
        markdown_sha256 = _sha256_text(result["markdown"])
        staged_rel = (STAGED_DIR / f"{markdown_sha256}.md").as_posix()
        atomic_write(root / staged_rel, result["markdown"])
    facts = {
        "status": "extracted",
        "sha256": sha256,
        "markdown_sha256": markdown_sha256,
        "staged": staged_rel,
        "extracted_at": utc_now(),
        "screening": result["screening"],
        "error": None,  # clear a previous failure now that extraction succeeded
    }
    with state_lock(root):
        record_revision_facts(root, doc_id, revision, facts)
    return {
        "doc_id": doc_id,
        "revision": revision,
        "sha256": sha256,
        "outcome": "extracted",
    }


def run_extraction(root: Path) -> list[dict]:
    """Extract every revision awaiting work: ``approved`` or retryable ``failed``."""
    config = load_config(root)
    sources = {source.id: source for source in config.sources}
    inventory = load_inventory(root)
    current_revisions = {
        row["id"]: row["revision"] for row in inventory.iter_rows(named=True)
    }
    manifest = read_manifest(root)
    results: list[dict] = []
    for doc_id, doc in sorted(manifest.get("documents", {}).items()):
        source = sources.get(doc.get("source") or doc_id.split(":", 1)[0])
        item_id = doc_id.split(":", 1)[1] if ":" in doc_id else doc_id
        for revision, entry in sorted(doc.get("revisions", {}).items()):
            if entry.get("status") not in {"approved", "failed"}:
                continue
            if source is None:
                _mark(root, doc_id, revision, "failed", "source no longer configured")
                results.append({"doc_id": doc_id, "revision": revision, "outcome": "failed"})
                continue
            if current_revisions.get(doc_id) != revision:
                _mark(
                    root,
                    doc_id,
                    revision,
                    "stale",
                    "inventory revision differs from the approved one; "
                    "the new revision needs Gate 1 approval",
                )
                results.append({"doc_id": doc_id, "revision": revision, "outcome": "stale"})
                continue
            try:
                results.append(
                    extract_revision(root, source, doc_id, revision, entry, item_id=item_id)
                )
            except _StaleRevision as exc:
                _mark(root, doc_id, revision, "stale", str(exc))
                results.append({"doc_id": doc_id, "revision": revision, "outcome": "stale"})
            except Exception as exc:  # record per-document failures, keep going
                _mark(root, doc_id, revision, "failed", f"{type(exc).__name__}: {exc}")
                results.append({"doc_id": doc_id, "revision": revision, "outcome": "failed"})
    return results
