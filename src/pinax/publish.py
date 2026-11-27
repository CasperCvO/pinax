"""Ready-only release builder.

Publishes an immutable ``data/processed/etl/releases/<digest>/`` containing
``release.json``, ``extracted/`` (canonical Markdown for ready revisions only),
and ``indices/`` (``catalog.json``, empty ``visuals.json``,
``sections.parquet``), then flips the relative ``data/current`` symlink
atomically. Superseded, ignored, pending, and non-managed content is never
included. The release digest mixes a schema version with the ready set's
document ids, revisions, and Markdown digests, so a rerun with the same set
reuses the existing release. Staged paths from the manifest are validated
against ``STAGED_DIR`` and their content hash is verified before any bytes are
copied.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import polars as pl

from .config import CURRENT_LINK, RELEASES_DIR, STAGED_DIR, EtlError
from .state import read_manifest, state_lock, utc_now

RELEASE_SCHEMA_VERSION = 2

_MARKER_PAGE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->\s*$")
_MARKER_SLIDE = re.compile(r"^<!--\s*Slide number:\s*(\d+)\s*-->\s*$")
_MARKER_SHEET = re.compile(
    r'^<!--\s*sheet:\s*"([^"]+)"\s*range:\s*[A-Z]+\d+:[A-Z]+\d+\s*-->\s*$'
)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE = re.compile(r"^\s*```")
_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")
_STAGED_NAME = re.compile(r"^[0-9a-f]{64}\.md$")

SECTIONS_SCHEMA = {
    "document_id": pl.String,
    "file": pl.String,
    "kind": pl.String,
    "label": pl.String,
    "unit": pl.Int64,
    "start_line": pl.Int64,
    "end_line": pl.Int64,
}


def _sanitize_stem(name: str) -> str:
    stem = Path(name).stem or "document"
    return _SAFE_STEM.sub("_", stem).strip("_") or "document"


def parse_sections(document_id: str, file_rel: str, text: str) -> list[dict]:
    """Locator markers and H1/H2 headings as 1-based inclusive line ranges.

    A page/slide/sheet section runs to the next locator marker or EOF. A
    heading section runs to the next heading of the same or higher level, the
    next locator marker, or EOF — whichever comes first. Headings inside
    fenced code blocks are ignored.
    """
    lines = text.splitlines()
    events: list[dict] = []
    in_fence = False
    for number, line in enumerate(lines, start=1):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if match := _MARKER_PAGE.match(line):
            events.append(
                {"kind": "page", "label": f"page {match.group(1)}",
                 "unit": int(match.group(1)), "start_line": number}
            )
        elif match := _MARKER_SLIDE.match(line):
            events.append(
                {"kind": "slide", "label": f"slide {match.group(1)}",
                 "unit": int(match.group(1)), "start_line": number}
            )
        elif match := _MARKER_SHEET.match(line):
            events.append(
                {"kind": "sheet", "label": match.group(1),
                 "unit": None, "start_line": number}
            )
        elif (match := _HEADING.match(line)) and len(match.group(1)) <= 2:
            events.append(
                {"kind": "heading", "label": match.group(2),
                 "unit": len(match.group(1)), "start_line": number}
            )
    rows: list[dict] = []
    for index, event in enumerate(events):
        if event["kind"] == "heading":
            boundary = len(lines)
            for later in events[index + 1 :]:
                if later["kind"] != "heading" or later["unit"] <= event["unit"]:
                    boundary = later["start_line"] - 1
                    break
            end = boundary
        else:
            boundary = len(lines)
            for later in events[index + 1 :]:
                if later["kind"] != "heading":
                    boundary = later["start_line"] - 1
                    break
            end = boundary
        rows.append(
            {
                "document_id": document_id,
                "file": file_rel,
                "kind": event["kind"],
                "label": event["label"],
                "unit": event["unit"],
                "start_line": event["start_line"],
                "end_line": max(end, event["start_line"]),
            }
        )
    return rows


def _title_of(text: str, fallback: str) -> str:
    """First-content heading wins; blank lines and locator comments skip."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("<!--"):
            continue
        if match := _HEADING.match(line):
            return match.group(2)
        break  # first content line is prose
    return fallback


def _preview_of(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit]


def _validated_staged(root: Path, staged_rel: str) -> Path:
    """Return the staged file only when it is a managed hash-named file."""
    rel = Path(staged_rel or "")
    if rel.parent != STAGED_DIR or not _STAGED_NAME.fullmatch(rel.name):
        raise EtlError(f"staged path is not a managed staged file: {staged_rel!r}")
    staged = root / rel
    if staged.is_symlink() or not staged.is_file():
        raise EtlError(f"staged file missing or not a regular file: {staged_rel}")
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    if digest != rel.stem:
        raise EtlError(
            f"staged file content hash mismatch for {staged_rel}; "
            "re-run `pinax extract`"
        )
    return staged


def ready_entries(root: Path) -> list[dict]:
    """Ready revisions with their staged Markdown paths resolved."""
    manifest = read_manifest(root)
    ready: list[dict] = []
    for doc_id, doc in sorted(manifest.get("documents", {}).items()):
        for revision, entry in sorted(doc.get("revisions", {}).items()):
            if entry.get("status") != "ready":
                continue
            staged = _validated_staged(root, entry.get("staged", ""))
            if (
                entry.get("markdown_sha256")
                and entry["markdown_sha256"] != staged.stem
            ):
                raise EtlError(
                    f"ready revision {doc_id}@{revision} has inconsistent "
                    "markdown digest metadata; re-run `pinax extract`"
                )
            ready.append(
                {
                    "doc_id": doc_id,
                    "source": doc.get("source") or doc_id.split(":", 1)[0],
                    "revision": revision,
                    "path": entry.get("path", ""),
                    "sha256": entry.get("sha256", ""),
                    "markdown_sha256": staged.stem,
                    "mtime_utc": entry.get("mtime_utc", ""),
                    "staged": staged,
                }
            )
    return ready


def _release_name(entry: dict) -> str:
    doc_digest = hashlib.sha256(entry["doc_id"].encode()).hexdigest()[:8]
    md_digest = entry["markdown_sha256"][:12]
    return f"{_sanitize_stem(entry['path'])}--{doc_digest}-{md_digest}.md"


def _release_digest(entries: list[dict], names: dict[str, str]) -> str:
    digest = hashlib.sha256(f"schema:{RELEASE_SCHEMA_VERSION}".encode())
    for entry in entries:
        digest.update(
            "\x00".join(
                [
                    entry["doc_id"],
                    entry["revision"],
                    entry["markdown_sha256"],
                    names[entry["doc_id"]],
                ]
            ).encode("utf-8")
        )
        digest.update(b"\x00")
    return digest.hexdigest()


def _build_release(
    release_dir: Path, digest: str, entries: list[dict], names: dict[str, str]
) -> None:
    extracted_dir = release_dir / "extracted"
    indices_dir = release_dir / "indices"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    indices_dir.mkdir(parents=True, exist_ok=True)

    catalog: list[dict] = []
    section_rows: list[dict] = []
    for entry in entries:
        name = names[entry["doc_id"]]
        file_rel = f"extracted/{name}"
        text = entry["staged"].read_text(encoding="utf-8")
        (extracted_dir / name).write_text(text, encoding="utf-8")
        section_rows.extend(parse_sections(entry["doc_id"], file_rel, text))
        catalog.append(
            {
                "id": entry["doc_id"],
                "path": file_rel,
                "title": _title_of(text, _sanitize_stem(entry["path"])),
                "source": entry["source"],
                "date": entry["mtime_utc"],
                "preview": _preview_of(text),
                "token_estimate": max(1, len(text) // 4),
                "vision_extracted": False,
                "revision": entry["revision"],
                "sha256": entry["sha256"],
                "markdown_sha256": entry["markdown_sha256"],
            }
        )
    catalog.sort(key=lambda item: item["id"])
    (indices_dir / "catalog.json").write_text(
        json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (indices_dir / "visuals.json").write_text("[]\n", encoding="utf-8")
    pl.DataFrame(section_rows, schema=SECTIONS_SCHEMA).write_parquet(
        indices_dir / "sections.parquet"
    )
    release_meta = {
        "schema_version": RELEASE_SCHEMA_VERSION,
        "release_digest": digest,
        "built_at": utc_now(),
        "document_count": len(entries),
        "vision_enabled": any(item["vision_extracted"] for item in catalog),
        "sources": sorted({entry["source"] for entry in entries}),
    }
    (release_dir / "release.json").write_text(
        json.dumps(release_meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _swap_current(root: Path, release_dir: Path) -> None:
    link = root / CURRENT_LINK
    if link.is_symlink():
        resolved = (link.parent / os.readlink(link)).resolve()
        if resolved.parent != (root / RELEASES_DIR).resolve():
            raise EtlError(
                f"{CURRENT_LINK} points outside managed releases: {os.readlink(link)}"
            )
    elif link.exists():
        raise EtlError(
            f"{CURRENT_LINK} exists and is not a managed symlink; move it aside first"
        )
    tmp = link.with_name(f"{link.name}.{os.getpid()}.tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    relative = os.path.relpath(release_dir, link.parent)
    os.symlink(relative, tmp)
    os.replace(tmp, link)


def run_publish(root: Path) -> dict:
    with state_lock(root):
        entries = ready_entries(root)
        if len({entry["doc_id"] for entry in entries}) != len(entries):
            raise EtlError("multiple ready revisions for one document")
        names = {entry["doc_id"]: _release_name(entry) for entry in entries}
        digest = _release_digest(entries, names)
        releases = root / RELEASES_DIR
        release_dir = releases / digest
        if not release_dir.is_dir():
            releases.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                dir=releases, prefix=f".{digest}.", suffix=".staging"
            ) as tmp:
                build_dir = Path(tmp) / "release"
                _build_release(build_dir, digest, entries, names)
                build_dir.rename(release_dir)
        _swap_current(root, release_dir)
        return {
            "digest": digest,
            "documents": len(entries),
            "release": str(release_dir.relative_to(root)),
            "current": str(CURRENT_LINK),
        }
