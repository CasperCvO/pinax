"""Metadata-only source crawl into an ignored Parquet snapshot.

No file bytes are downloaded here. Local sources are walked without following
symlinks; remote sources use ``rclone lsjson --recursive --files-only``. The
snapshot replaces ``data/processed/etl/inventory.parquet`` atomically and only
after every configured source succeeds, so a partial crawl never discards the
previous snapshot.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from .config import (
    ALLOWED_SUFFIXES,
    INVENTORY_PATH,
    EtlConfig,
    EtlError,
    Source,
    load_config,
)
from .rclone import run_rclone
from .state import reconcile_manifest, state_lock, utc_now

INVENTORY_SCHEMA = {
    "id": pl.String,
    "source_id": pl.String,
    "item_id": pl.String,
    "path": pl.String,
    "size_bytes": pl.Int64,
    "mtime_utc": pl.String,
    "revision": pl.String,
    "crawled_at": pl.String,
}


def _mtime_iso(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, tz=UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _normalize_remote_mtime(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(UTC).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def revision_token(mtime_utc: str, size_bytes: int) -> str:
    """Composite revision handle; a path change alone does not create one."""
    return f"{mtime_utc}:{size_bytes}"


def _row(
    source: Source,
    *,
    item_id: str,
    path: str,
    size_bytes: int,
    mtime_utc: str,
    crawled_at: str,
) -> dict:
    return {
        "id": f"{source.id}:{item_id}",
        "source_id": source.id,
        "item_id": item_id,
        "path": path,
        "size_bytes": size_bytes,
        "mtime_utc": mtime_utc,
        "revision": revision_token(mtime_utc, size_bytes),
        "crawled_at": crawled_at,
    }


def crawl_local(source: Source) -> list[dict]:
    """Walk a validated local root, skipping symlinks and other file types."""
    resolved = Path(source.root).resolve()
    crawled_at = utc_now()
    rows: list[dict] = []

    def _raise_walk_error(error: OSError) -> None:
        raise EtlError(f"cannot list local source {resolved}: {error}") from error

    for dirpath, dirnames, filenames in os.walk(
        resolved, followlinks=False, onerror=_raise_walk_error
    ):
        dirnames[:] = [
            name for name in dirnames if not (Path(dirpath) / name).is_symlink()
        ]
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            stat = path.stat()
            relative = path.relative_to(resolved).as_posix()
            rows.append(
                _row(
                    source,
                    item_id=relative,
                    path=relative,
                    size_bytes=stat.st_size,
                    mtime_utc=_mtime_iso(stat.st_mtime),
                    crawled_at=crawled_at,
                )
            )
    return rows


def crawl_rclone(source: Source) -> list[dict]:
    """List a remote via ``rclone lsjson --recursive --files-only``."""
    proc = run_rclone("lsjson", "--recursive", "--files-only", source.root)
    if proc.returncode != 0:
        raise EtlError(
            f"rclone lsjson failed for source {source.id!r}: {proc.stderr.strip()}"
        )
    try:
        entries = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise EtlError(
            f"rclone lsjson returned invalid JSON for source {source.id!r}"
        ) from exc
    crawled_at = utc_now()
    rows: list[dict] = []
    for entry in entries:
        name = entry.get("Path") or entry.get("Name") or ""
        if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        mtime_utc = _normalize_remote_mtime(entry["ModTime"])
        rows.append(
            _row(
                source,
                item_id=str(entry.get("ID") or name),
                path=name,
                size_bytes=int(entry.get("Size") or 0),
                mtime_utc=mtime_utc,
                crawled_at=crawled_at,
            )
        )
    return rows


def crawl_source(source: Source) -> list[dict]:
    if source.kind == "local":
        return crawl_local(source)
    return crawl_rclone(source)


def empty_inventory() -> pl.DataFrame:
    return pl.DataFrame(schema=INVENTORY_SCHEMA)


def load_inventory(root: Path) -> pl.DataFrame:
    path = root / INVENTORY_PATH
    if not path.is_file():
        return empty_inventory()
    return pl.read_parquet(path)


def run_crawl(root: Path) -> int:
    """Crawl every configured source, then atomically replace the snapshot."""
    config: EtlConfig = load_config(root)
    rows: list[dict] = []
    for source in config.sources:
        rows.extend(crawl_source(source))
    target = root / INVENTORY_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with state_lock(root):
        # Swap the snapshot while holding the gate lock so in-flight gate
        # commits cannot validate against a snapshot mid-replacement.
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        pl.DataFrame(rows, schema=INVENTORY_SCHEMA).write_parquet(tmp)
        os.replace(tmp, target)
        reconcile_manifest(root, inventory_rows=rows)
    return len(rows)
