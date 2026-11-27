# Pinax

Local-first, human-gated document ETL engine producing immutable evidence releases.

## Requirements

- **OS:** POSIX / Linux (Fedora-tested; state locking relies on `fcntl.flock` and `data/current` updates via symlink).
- **Python:** `>=3.13`
- **Optional external tools:** `rclone` (only when configuring `kind: rclone` remote sources).

## Workflow

`pinax` separates metadata discovery, human approval gates, single-fetch extraction, review, and publication into six explicit steps (`document-etl` is kept as a CLI alias for `pinax`):

1. `pinax init` — create `data/etl.yml` and `data/state/{triage.csv,manifest.yml}` when missing.
2. `pinax crawl` — metadata-only source crawl into `data/processed/etl/inventory.parquet` (local walk without symlinks; `rclone lsjson --recursive --files-only` for remotes).
3. `pinax triage` — launch Gate 1 Marimo UI to **approve** or **ignore** pending document revisions.
4. `pinax extract` — single-fetch extraction (`vision_mode="off"`) of approved revisions into normalized Markdown under `data/processed/etl/staged/`.
5. `pinax review` — launch Gate 2 Marimo UI to mark extracted revisions **ready** or **superseded**.
6. `pinax publish` — build an immutable ready-only release under `data/processed/etl/releases/<digest>/` and atomically repoint `data/current`.

Interactive Gate UIs (`pinax triage` / `pinax review`) require the `ui` extra (`pip install pinax[ui]` or `uv add "pinax[ui]"`).

### Security & tmpfs policy

Fetch scratch uses Python's `TemporaryDirectory`. When handling sensitive documents whose raw bytes must not touch swap-backed disk, point `TMPDIR` at a `tmpfs` mount before running `pinax extract`. Note that a `SIGKILL` or power loss can leave scratch files behind outside normal `finally` cleanup.

## Evidence Release Contract (`schema_version: 2`)

Each published release directory (`data/processed/etl/releases/<digest>/`, pointed to by `data/current`) contains:

- `release.json`:
  ```json
  {
    "schema_version": 2,
    "release_digest": "<sha256>",
    "built_at": "<iso-utc>",
    "document_count": 0,
    "vision_enabled": false,
    "sources": ["alias1"]
  }
  ```
- `extracted/<stem>--<doc8>-<md12>.md`: normalized Markdown preserving page/slide/sheet locator comments.
- `indices/catalog.json`: sorted per-document metadata (`id`, `path`, `title`, `source`, `date`, `preview`, `token_estimate`, `vision_extracted`, `revision`, `sha256`, `markdown_sha256`).
- `indices/visuals.json`: `[]` while vision extraction is disabled.
- `indices/sections.parquet`: 1-based inclusive line offsets (`document_id`, `file`, `kind`, `label`, `unit`, `start_line`, `end_line`).

## Development

```bash
uv sync --python 3.13
uv run pytest
uv run ruff check .
```
