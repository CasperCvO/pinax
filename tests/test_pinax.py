"""End-to-end tests for the local document ETL workflow.

Each test builds its own scratch project root (``.copier-answers.yml`` or
``data/etl.yml`` marker) so no shared state leaks between cases.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pinax import cli
from pinax import config as cfg
from pinax import extract as ext
from pinax import inventory as inv
from pinax import publish as pub
from pinax import rclone as rc
from pinax import review as rev
from pinax import triage as tri
from pinax.config import EtlError, init_project, load_config
from pinax.extract import run_extraction
from pinax.state import read_csv_rows, read_manifest, record_revision_facts, state_lock


def make_project(tmp_path: Path, config_text: str | None = "sources: []\n") -> Path:
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    (root / ".copier-answers.yml").write_text("_src_path: test\n", encoding="utf-8")
    if config_text is not None:
        (root / "data" / "etl.yml").write_text(config_text, encoding="utf-8")
    return root


def write_pdf(path: Path, text: str = "evidence page") -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def bump_mtime(path: Path, seconds: int = 5) -> None:
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + seconds))


def config_for(source_root: Path, extra: str = "") -> str:
    return (
        "sources:\n"
        "  - id: main\n"
        "    kind: local\n"
        f"    root: {source_root}\n"
        + extra
    )


def revision_of(root: Path, doc_id: str) -> str:
    manifest = read_manifest(root)
    return next(iter(manifest["documents"][doc_id]["revisions"]))


def entry_of(root: Path, doc_id: str, revision: str) -> dict:
    return read_manifest(root)["documents"][doc_id]["revisions"][revision]


def approve_pending(root: Path) -> None:
    pending = tri.pending_delta(root)
    tri.record_decisions(
        root,
        [
            {"doc_id": row["id"], "revision": row["revision"], "decision": "approve"}
            for row in pending
        ],
    )


def pipeline(root: Path) -> str:
    """Crawl, approve everything pending, extract. Returns the doc_id."""
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)
    manifest = read_manifest(root)
    return next(iter(manifest["documents"]))


# --- config -----------------------------------------------------------------


def test_project_root_requires_workspace_marker(tmp_path: Path, monkeypatch) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    with pytest.raises(EtlError, match="workspace root"):
        cfg.project_root()

    with_answers = tmp_path / "with-answers"
    with_answers.mkdir()
    (with_answers / ".copier-answers.yml").write_text("_src_path: test\n", encoding="utf-8")
    monkeypatch.chdir(with_answers)
    assert cfg.project_root() == with_answers

    standalone = tmp_path / "standalone"
    (standalone / "data").mkdir(parents=True)
    (standalone / "data" / "etl.yml").write_text("sources: []\n", encoding="utf-8")
    monkeypatch.chdir(standalone)
    assert cfg.project_root() == standalone


def test_pdf_to_md_pinned_version() -> None:
    assert importlib.metadata.version("pdf-to-md") == "0.5.0"


def test_init_creates_starter_files_only_when_absent(tmp_path: Path) -> None:
    root = make_project(tmp_path, config_text=None)
    created = init_project(root)
    assert (root / "data/etl.yml").read_text() == "sources: []\n"
    assert (root / "data/state/triage.csv").is_file()
    assert (root / "data/state/manifest.yml").is_file()
    assert {p.name for p in created} == {"etl.yml", "triage.csv", "manifest.yml"}
    assert init_project(root) == []


def test_config_rejects_unknown_keys_duplicates_and_bad_roots(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    source_dir = tmp_path / "docs"
    source_dir.mkdir()

    bad_yaml = "sources:\n  - id: a\n    kind: local\n    root: /x\n    vision: true\n"
    (root / "data" / "etl.yml").write_text(bad_yaml)
    with pytest.raises(EtlError, match="invalid"):
        load_config(root)

    dup = config_for(source_dir) + config_for(source_dir).split("sources:\n")[1]
    (root / "data" / "etl.yml").write_text(dup)
    with pytest.raises(EtlError, match="unique"):
        load_config(root)

    (root / "data" / "etl.yml").write_text(
        "sources:\n  - id: a\n    kind: local\n    root: relative/path\n"
    )
    with pytest.raises(EtlError, match="absolute"):
        load_config(root)

    (root / "data" / "etl.yml").write_text(
        f"sources:\n  - id: a\n    kind: local\n    root: {root / 'data'}\n"
    )
    with pytest.raises(EtlError, match="overlap"):
        load_config(root)

    link = tmp_path / "link"
    link.symlink_to(source_dir)
    (root / "data" / "etl.yml").write_text(
        f"sources:\n  - id: a\n    kind: local\n    root: {link}\n"
    )
    with pytest.raises(EtlError, match="symlink"):
        load_config(root)

    (root / "data" / "etl.yml").write_text(
        "sources:\n  - id: a\n    kind: rclone\n    root: -bad:folder\n"
    )
    with pytest.raises(EtlError, match="remote:folder"):
        load_config(root)


# --- crawl ------------------------------------------------------------------


def test_crawl_inventories_allowed_types_and_preserves_snapshot(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    (source_dir / "notes.txt").write_text("not tracked")
    (source_dir / "linked.pdf").symlink_to(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))

    assert inv.run_crawl(root) == 1  # txt excluded, symlink refused
    frame = inv.load_inventory(root)
    row = frame.row(0, named=True)
    assert row["id"] == "main:report.pdf"
    assert row["revision"].count(":") >= 1
    assert row["size_bytes"] > 0
    # Undecided inventory rows never enter the manifest.
    assert read_manifest(root)["documents"] == {}

    import shutil

    shutil.rmtree(source_dir)
    with pytest.raises(EtlError):
        inv.run_crawl(root)
    assert inv.load_inventory(root).height == 1  # failed crawl kept old snapshot


def test_crawl_rclone_uses_lsjson_metadata(tmp_path: Path, monkeypatch) -> None:
    root = make_project(
        tmp_path,
        "sources:\n  - id: sp\n    kind: rclone\n    root: sharepoint:team/docs\n",
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[:4] == ["rclone", "lsjson", "--recursive", "--files-only"]
        assert kwargs["timeout"] == 120
        assert kwargs["stdin"] == subprocess.DEVNULL

        class Result:
            returncode = 0
            stderr = ""
            stdout = json.dumps(
                [
                    {
                        "Path": "deck.pptx",
                        "Name": "deck.pptx",
                        "Size": 1234,
                        "ModTime": "2026-01-01T10:00:00.000000000Z",
                        "ID": "item-9",
                    },
                    {
                        "Path": "skip.tmp",
                        "Name": "skip.tmp",
                        "Size": 1,
                        "ModTime": "2026-01-01T10:00:00Z",
                    },
                ]
            )

        return Result()

    monkeypatch.setattr(rc.subprocess, "run", fake_run)
    assert inv.run_crawl(root) == 1
    row = inv.load_inventory(root).row(0, named=True)
    assert row["id"] == "sp:item-9"
    assert row["path"] == "deck.pptx"
    assert row["mtime_utc"].endswith("Z")
    assert calls == [["rclone", "lsjson", "--recursive", "--files-only", "sharepoint:team/docs"]]


# --- gate 1 -----------------------------------------------------------------


def test_triage_delta_decisions_and_stale_rejection(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    target = source_dir / "report.pdf"
    write_pdf(target)
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)

    pending = tri.pending_delta(root)
    assert len(pending) == 1
    assert pending[0]["recommendation"].startswith("approve")

    old_revision = pending[0]["revision"]
    doc_id = pending[0]["id"]
    assert tri.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": old_revision, "decision": "approve"}],
    ) == 1
    assert tri.pending_delta(root) == []
    # Repeating the effective decision later appends nothing, whatever the time.
    assert (
        tri.record_decisions(
            root,
            [{"doc_id": doc_id, "revision": old_revision, "decision": "approve"}],
        )
        == 0
    )

    # Conflicting choices for the same key inside one batch are rejected.
    with pytest.raises(EtlError, match="conflicting"):
        tri.record_decisions(
            root,
            [
                {"doc_id": doc_id, "revision": old_revision, "decision": "ignore"},
                {"doc_id": doc_id, "revision": old_revision, "decision": "approve"},
            ],
        )

    write_pdf(target, "revised evidence page")  # new revision
    bump_mtime(target)
    inv.run_crawl(root)
    with pytest.raises(EtlError, match="stale"):
        tri.record_decisions(
            root,
            [{"doc_id": doc_id, "revision": old_revision, "decision": "ignore"}],
        )
    delta = tri.pending_delta(root)
    assert len(delta) == 1
    assert delta[0]["recommendation"].startswith("approve")


def test_ignored_rows_stay_out_of_manifest_and_gates(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    row = tri.pending_delta(root)[0]
    tri.record_decisions(
        root,
        [{"doc_id": row["id"], "revision": row["revision"], "decision": "ignore"}],
    )
    # Ignored decisions live only in the CSV log, not the manifest.
    assert read_manifest(root)["documents"] == {}
    assert read_csv_rows(root / "data/state/triage.csv")[-1]["decision"] == "ignore"
    # And an ignored revision cannot be marked ready.
    with pytest.raises(EtlError, match="expected extracted"):
        rev.record_decisions(
            root,
            [{"doc_id": row["id"], "revision": row["revision"], "action": "ready"}],
        )


# --- extract ----------------------------------------------------------------


def test_extract_stages_normalized_markdown_and_is_idempotent(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)

    results = run_extraction(root)
    assert [r["outcome"] for r in results] == ["extracted"]
    doc_id, revision = results[0]["doc_id"], results[0]["revision"]
    entry = entry_of(root, doc_id, revision)
    assert entry["status"] == "extracted"

    staged = root / entry["staged"]
    assert staged.name == f"{entry['markdown_sha256']}.md"
    assert staged.parent.name == "staged"
    text = staged.read_text(encoding="utf-8")
    assert "<!-- page: 1 -->" in text
    assert "[[" not in text and "]]" not in text
    assert "![" not in text and "](" not in text
    screening = entry["screening"]
    assert set(screening) == {
        "total_units",
        "candidate_units",
        "vision_ratio",
        "recommended_strategy",
        "candidates",
    }
    assert isinstance(screening["candidates"], list)

    assert run_extraction(root) == []  # nothing left in approved state


def test_extract_marks_stale_when_source_changes(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    target = source_dir / "report.pdf"
    write_pdf(target)
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)

    write_pdf(target, "changed before extract")
    bump_mtime(target)
    inv.run_crawl(root)
    monkeypatch.chdir(root)
    # The CLI reports non-zero so automation notices the stale revision.
    assert cli.main(["extract"]) == 1
    doc_id = "main:report.pdf"
    manifest = read_manifest(root)
    stale = [
        r for r, e in manifest["documents"][doc_id]["revisions"].items()
        if e["status"] == "stale"
    ]
    assert len(stale) == 1


def test_extract_retries_failed_revision(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)
    doc_id = "main:report.pdf"
    revision = revision_of(root, doc_id)

    def boom(*args, **kwargs):
        raise RuntimeError("simulated outage")

    monkeypatch.setattr(ext, "extract_to_markdown", boom)
    assert run_extraction(root)[0]["outcome"] == "failed"
    assert entry_of(root, doc_id, revision)["status"] == "failed"

    monkeypatch.undo()
    results = run_extraction(root)
    assert results[0]["outcome"] == "extracted"
    entry = entry_of(root, doc_id, revision)
    assert entry["status"] == "extracted"
    assert "error" not in entry


def test_extract_remote_stat_and_copyto_are_mocked(tmp_path: Path, monkeypatch) -> None:
    remote_root = "acct:docs"
    root = make_project(
        tmp_path,
        f"sources:\n  - id: sp\n    kind: rclone\n    root: {remote_root}\n",
    )
    pdf_bytes = tmp_path / "remote.pdf"
    write_pdf(pdf_bytes, "remote evidence")
    size = pdf_bytes.stat().st_size
    mtime = "2026-01-01T10:00:00.000Z"

    lsjson_entry = json.dumps(
        [{"Path": "report.pdf", "Size": size, "ModTime": mtime, "ID": "item-9"}]
    )
    stat_entry = json.dumps(
        {"Path": "report.pdf", "Size": size, "ModTime": mtime, "ID": "item-9"}
    )

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs.get("timeout")))

        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        assert kwargs["stdin"] == subprocess.DEVNULL
        if cmd[:4] == ["rclone", "lsjson", "--recursive", "--files-only"]:
            assert kwargs["timeout"] == 120
            Result.stdout = lsjson_entry
        elif cmd[:3] == ["rclone", "lsjson", "--stat"]:
            assert kwargs["timeout"] == 120
            Result.stdout = stat_entry
        elif cmd[:2] == ["rclone", "copyto"]:
            assert kwargs["timeout"] == 1800
            Path(cmd[-1]).write_bytes(pdf_bytes.read_bytes())
        else:
            raise AssertionError(f"unexpected rclone call: {cmd}")
        return Result()

    monkeypatch.setattr(rc.subprocess, "run", fake_run)

    inv.run_crawl(root)
    approve_pending(root)
    results = run_extraction(root)
    assert results[0]["outcome"] == "extracted"
    doc_id, revision = results[0]["doc_id"], results[0]["revision"]
    entry = entry_of(root, doc_id, revision)
    assert "remote evidence" in (root / entry["staged"]).read_text()


def test_extract_remote_stat_failure_marks_failed_not_stale(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_project(
        tmp_path,
        "sources:\n  - id: sp\n    kind: rclone\n    root: acct:docs\n",
    )
    pdf_bytes = tmp_path / "remote.pdf"
    write_pdf(pdf_bytes)
    entry_json = json.dumps(
        [
            {
                "Path": "report.pdf",
                "Size": pdf_bytes.stat().st_size,
                "ModTime": "2026-01-01T10:00:00.000Z",
            }
        ]
    )

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["stdin"] == subprocess.DEVNULL

        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        if cmd[:4] == ["rclone", "lsjson", "--recursive", "--files-only"]:
            Result.stdout = entry_json
        elif cmd[:3] == ["rclone", "lsjson", "--stat"]:
            Result.returncode = 1
            Result.stderr = "network unreachable"
        else:
            raise AssertionError(f"unexpected rclone call: {cmd}")
        return Result()

    monkeypatch.setattr(rc.subprocess, "run", fake_run)

    inv.run_crawl(root)
    approve_pending(root)
    results = run_extraction(root)
    assert results[0]["outcome"] == "failed"
    doc_id, revision = results[0]["doc_id"], results[0]["revision"]
    assert entry_of(root, doc_id, revision)["status"] == "failed"
    # A failed stat never reaches the download stage.
    assert not any(call[:2] == ["rclone", "copyto"] for call in calls)


def test_remote_missing_id_fails_closed(tmp_path: Path, monkeypatch) -> None:
    root = make_project(
        tmp_path,
        "sources:\n  - id: sp\n    kind: rclone\n    root: acct:docs\n",
    )
    pdf_bytes = tmp_path / "remote.pdf"
    write_pdf(pdf_bytes)
    size = pdf_bytes.stat().st_size
    mtime = "2026-01-01T10:00:00.000Z"
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)

        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        if cmd[:4] == ["rclone", "lsjson", "--recursive", "--files-only"]:
            Result.stdout = json.dumps(
                [{"Path": "report.pdf", "Size": size, "ModTime": mtime, "ID": "item-9"}]
            )
        elif cmd[:3] == ["rclone", "lsjson", "--stat"]:
            Result.stdout = json.dumps(
                {"Path": "report.pdf", "Size": size, "ModTime": mtime}
            )  # no ID -> must fail closed, not KeyError
        else:
            raise AssertionError(f"unexpected rclone call: {cmd}")
        return Result()

    monkeypatch.setattr(rc.subprocess, "run", fake_run)
    inv.run_crawl(root)
    approve_pending(root)
    results = run_extraction(root)
    assert results[0]["outcome"] == "failed"
    assert not any(call[:2] == ["rclone", "copyto"] for call in calls)


def test_run_rclone_missing_executable_and_timeout(
    tmp_path: Path, monkeypatch
) -> None:
    def missing(*args, **kwargs):
        raise FileNotFoundError("rclone")

    monkeypatch.setattr(rc.subprocess, "run", missing)
    with pytest.raises(EtlError, match="install rclone"):
        rc.run_rclone("lsjson", "acct:docs")

    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="rclone", timeout=120)

    monkeypatch.setattr(rc.subprocess, "run", slow)
    with pytest.raises(EtlError, match="timed out"):
        rc.run_rclone("lsjson", "acct:docs")


# --- gate 2 -----------------------------------------------------------------


def test_review_ready_supersede_and_target_validation(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    target = source_dir / "report.pdf"
    write_pdf(target)
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)
    doc_id = "main:report.pdf"
    rev_a = revision_of(root, doc_id)

    # A newer revision goes through the full pipeline; both are extracted.
    write_pdf(target, "second revision evidence")
    bump_mtime(target)
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)
    manifest = read_manifest(root)
    rev_b = next(r for r in manifest["documents"][doc_id]["revisions"] if r != rev_a)
    assert entry_of(root, doc_id, rev_b)["status"] == "extracted"

    # Two ready marks for the same document in one submit are rejected.
    with pytest.raises(EtlError, match="only one revision"):
        rev.record_decisions(
            root,
            [
                {"doc_id": doc_id, "revision": rev_a, "action": "ready"},
                {"doc_id": doc_id, "revision": rev_b, "action": "ready"},
            ],
        )

    assert rev.record_decisions(
        root, [{"doc_id": doc_id, "revision": rev_a, "action": "ready"}]
    ) == 1
    assert entry_of(root, doc_id, rev_a)["status"] == "ready"

    # Supersede requires a valid ready target.
    with pytest.raises(EtlError, match="not ready"):
        rev.record_decisions(
            root,
            [
                {
                    "doc_id": doc_id,
                    "revision": rev_a,
                    "action": "superseded",
                    "target_doc_id": doc_id,
                    "target_revision": "not-a-revision",
                }
            ],
        )

    # Marking the new revision ready supersedes the previously ready one.
    assert rev.record_decisions(
        root, [{"doc_id": doc_id, "revision": rev_b, "action": "ready"}]
    ) == 2  # ready + auto-superseded event for rev_a
    manifest = read_manifest(root)
    assert manifest["documents"][doc_id]["revisions"][rev_b]["status"] == "ready"
    old = manifest["documents"][doc_id]["revisions"][rev_a]
    assert old["status"] == "superseded"
    assert old["superseded_by"]["document"] == doc_id
    assert old["superseded_by"]["revision"] == rev_b


def test_cross_document_duplicate_hint_and_supersession(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "alpha.pdf", "identical body text")
    write_pdf(source_dir / "beta.pdf", "identical body text")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)

    items = rev.list_review_items(root)
    assert len(items) == 2
    hints = {item["doc_id"]: item["dedup_hint"] for item in items}
    assert all("identical normalized text" in hint for hint in hints.values())
    alpha = next(i for i in items if "alpha" in i["doc_id"])
    beta = next(i for i in items if "beta" in i["doc_id"])

    rev.record_decisions(
        root,
        [{"doc_id": alpha["doc_id"], "revision": alpha["revision"], "action": "ready"}],
    )
    rev.record_decisions(
        root,
        [
            {
                "doc_id": beta["doc_id"],
                "revision": beta["revision"],
                "action": "superseded",
                "target_doc_id": alpha["doc_id"],
                "target_revision": alpha["revision"],
            }
        ],
    )
    info = pub.run_publish(root)
    release = root / info["release"]
    extracted = [p.name for p in (release / "extracted").glob("*.md")]
    assert len(extracted) == 1
    assert "alpha" in extracted[0]
    catalog = json.loads((release / "indices" / "catalog.json").read_text())
    assert [item["id"] for item in catalog] == [alpha["doc_id"]]


# --- publish ----------------------------------------------------------------


def test_publish_builds_ready_only_release(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf", "release evidence")
    write_pdf(source_dir / "other.pdf", "unrelated text")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    pending = tri.pending_delta(root)
    keep = next(r for r in pending if r["path"] == "report.pdf")
    other = next(r for r in pending if r["path"] == "other.pdf")
    tri.record_decisions(
        root,
        [
            {"doc_id": keep["id"], "revision": keep["revision"], "decision": "approve"},
            {"doc_id": other["id"], "revision": other["revision"], "decision": "ignore"},
        ],
    )
    run_extraction(root)
    rev.record_decisions(
        root, [{"doc_id": keep["id"], "revision": keep["revision"], "action": "ready"}]
    )

    info = pub.run_publish(root)
    current = root / "data/current"
    assert current.is_symlink()
    release = (current.parent / os.readlink(current)).resolve()
    assert release.name == info["digest"]

    release_meta = json.loads((release / "release.json").read_text(encoding="utf-8"))
    assert set(release_meta) == {
        "schema_version",
        "release_digest",
        "built_at",
        "document_count",
        "vision_enabled",
        "sources",
    }
    assert release_meta["schema_version"] == 2
    assert release_meta["release_digest"] == info["digest"]
    assert release_meta["built_at"].endswith("Z")
    assert release_meta["document_count"] == 1
    assert release_meta["vision_enabled"] is False
    assert release_meta["sources"] == ["main"]

    extracted = list((release / "extracted").glob("*.md"))
    assert len(extracted) == 1
    text = extracted[0].read_text(encoding="utf-8")
    assert "release evidence" in text
    assert "<!-- page: 1 -->" in text
    assert not list((release / "extracted").glob("*_images*"))

    catalog = json.loads((release / "indices" / "catalog.json").read_text())
    assert len(catalog) == 1
    item = catalog[0]
    assert item["id"] == keep["id"]
    assert item["source"] == "main"
    assert item["vision_extracted"] is False
    assert item["token_estimate"] >= 1
    assert item["preview"]
    assert item["path"].startswith("extracted/")

    assert json.loads((release / "indices" / "visuals.json").read_text()) == []

    import polars as pl

    sections = pl.read_parquet(release / "indices" / "sections.parquet")
    assert sections.height >= 1
    page_rows = sections.filter(pl.col("kind") == "page")
    assert page_rows.height == 1
    start = int(page_rows["start_line"][0])
    end = int(page_rows["end_line"][0])
    lines = text.splitlines()
    assert 1 <= start <= end <= len(lines)
    assert "page: 1" in lines[start - 1]

    # Ignored revision never enters the release; rerun reuses existing release & built_at.
    assert all("other" not in p.name for p in extracted)
    assert pub.run_publish(root)["digest"] == info["digest"]
    assert (
        json.loads((release / "release.json").read_text(encoding="utf-8"))["built_at"]
        == release_meta["built_at"]
    )


def test_publish_empty_ready_set_and_multi_source_order(tmp_path: Path) -> None:
    empty_root = make_project(tmp_path / "empty")
    init_project(empty_root)
    info = pub.run_publish(empty_root)
    release = empty_root / info["release"]
    meta = json.loads((release / "release.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == 2
    assert meta["release_digest"] == info["digest"]
    assert meta["document_count"] == 0
    assert meta["vision_enabled"] is False
    assert meta["sources"] == []
    assert json.loads((release / "indices" / "catalog.json").read_text(encoding="utf-8")) == []
    assert json.loads((release / "indices" / "visuals.json").read_text(encoding="utf-8")) == []

    import polars as pl

    sections = pl.read_parquet(release / "indices" / "sections.parquet")
    assert sections.height == 0
    assert sections.schema == pub.SECTIONS_SCHEMA

    # Multi-source publish sorts source aliases alphabetically.
    src_b = tmp_path / "b"
    src_a = tmp_path / "a"
    src_b.mkdir()
    src_a.mkdir()
    write_pdf(src_b / "beta.pdf", "from zeta")
    write_pdf(src_a / "alpha.pdf", "from alpha")
    multi_root = make_project(
        tmp_path / "multi",
        (
            "sources:\n"
            "  - id: zeta\n"
            "    kind: local\n"
            f"    root: {src_b}\n"
            "  - id: alpha\n"
            "    kind: local\n"
            f"    root: {src_a}\n"
        ),
    )
    inv.run_crawl(multi_root)
    approve_pending(multi_root)
    run_extraction(multi_root)
    for item in rev.list_review_items(multi_root):
        rev.record_decisions(
            multi_root,
            [{"doc_id": item["doc_id"], "revision": item["revision"], "action": "ready"}],
        )
    multi_info = pub.run_publish(multi_root)
    multi_meta = json.loads(
        (multi_root / multi_info["release"] / "release.json").read_text(encoding="utf-8")
    )
    assert multi_meta["document_count"] == 2
    assert multi_meta["sources"] == ["alpha", "zeta"]


def test_publish_refuses_unmanaged_current_and_staged(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)
    doc_id = "main:report.pdf"
    rev.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": revision_of(root, doc_id), "action": "ready"}],
    )

    # A manifest pointing at an unmanaged path is refused.
    with state_lock(root):
        record_revision_facts(
            root, doc_id, revision_of(root, doc_id), {"staged": "data/etl.yml"}
        )
    with pytest.raises(EtlError, match="managed staged file"):
        pub.run_publish(root)


def test_publish_refuses_unmanaged_current(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)
    doc_id = "main:report.pdf"
    rev.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": revision_of(root, doc_id), "action": "ready"}],
    )
    (root / "data" / "current").mkdir()
    with pytest.raises(EtlError, match="managed symlink"):
        pub.run_publish(root)


# --- section parsing ---------------------------------------------------------


def test_parse_sections_page_includes_headings_until_next_locator() -> None:
    text = (
        "<!-- page: 1 -->\n"
        "\n"
        "# Overview\n"
        "\n"
        "## Details\n"
        "\n"
        "body text\n"
        "```\n"
        "# not a heading\n"
        "```\n"
        "<!-- page: 2 -->\n"
        "\n"
        "second page\n"
    )
    rows = pub.parse_sections("doc:1", "extracted/d.md", text)
    pages = [row for row in rows if row["kind"] == "page"]
    headings = [row for row in rows if row["kind"] == "heading"]
    assert len(pages) == 2
    assert pages[0]["start_line"] == 1 and pages[0]["end_line"] == 10
    assert pages[1]["start_line"] == 11 and pages[1]["end_line"] == 13
    assert {h["label"] for h in headings} == {"Overview", "Details"}
    h2 = next(h for h in headings if h["label"] == "Details")
    assert h2["start_line"] == 5 and h2["end_line"] == 10
    # Fenced pseudo-heading never produced a section.
    assert all("not a heading" not in h["label"] for h in headings)


# --- release hardening -------------------------------------------------------


def test_title_of_skips_locator_comments() -> None:
    assert (
        pub._title_of("<!-- page: 1 -->\n\n# Report\nbody\n", "fallback")
        == "Report"
    )
    assert (
        pub._title_of(
            "<!-- Slide number: 2 -->\n\n## Agenda\nbody\n", "fallback"
        )
        == "Agenda"
    )
    assert (
        pub._title_of(
            '<!-- sheet: "Q1" range: A1:C9 -->\n\n### Totals\n', "fallback"
        )
        == "Totals"
    )
    # First content line is prose -> filename fallback.
    assert (
        pub._title_of("<!-- page: 1 -->\nprose only\n", "fallback") == "fallback"
    )
    assert pub._title_of("", "fallback") == "fallback"


def test_publish_rejects_duplicate_ready_revisions(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    target = source_dir / "report.pdf"
    write_pdf(target)
    root = make_project(tmp_path, config_for(source_dir))
    doc_id = pipeline(root)
    rev1 = revision_of(root, doc_id)
    rev.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": rev1, "action": "ready"}],
    )
    # Corrupt manifest: a second revision of the same doc marked ready.
    with state_lock(root):
        entry = entry_of(root, doc_id, rev1)
        record_revision_facts(
            root,
            doc_id,
            "2099-01-01T00:00:00Z:1",
            {
                "status": "ready",
                "path": entry["path"],
                "staged": entry["staged"],
                "sha256": entry["sha256"],
                "markdown_sha256": entry["markdown_sha256"],
            },
        )
    with pytest.raises(EtlError, match="multiple ready revisions"):
        pub.run_publish(root)


def test_publish_failure_leaves_no_staging_or_current_change(
    tmp_path: Path, monkeypatch
) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    doc_id = pipeline(root)
    rev.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": revision_of(root, doc_id), "action": "ready"}],
    )

    def boom(*args, **kwargs):
        raise RuntimeError("build exploded")

    monkeypatch.setattr(pub, "_build_release", boom)
    with pytest.raises(RuntimeError, match="build exploded"):
        pub.run_publish(root)

    releases = root / "data/processed/etl/releases"
    leftovers = [p for p in releases.iterdir()] if releases.is_dir() else []
    assert leftovers == []
    assert not (root / "data/current").exists() and not (
        root / "data/current"
    ).is_symlink()


# --- gate 1 recommendations --------------------------------------------------


def test_ignored_then_changed_revision_recommends_changed(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    target = source_dir / "report.pdf"
    write_pdf(target)
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    pending = tri.pending_delta(root)
    doc_id, old_revision = pending[0]["id"], pending[0]["revision"]
    tri.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": old_revision, "decision": "ignore"}],
    )

    bump_mtime(target)
    inv.run_crawl(root)
    pending = tri.pending_delta(root)
    assert len(pending) == 1
    assert pending[0]["revision"] != old_revision
    assert pending[0]["recommendation"] == tri.RECOMMEND_CHANGED
    # The earlier ignore decision does not transfer: extract would refuse.
    manifest = read_manifest(root)
    assert manifest.get("documents", {}) == {}


# --- gate 2 restore ------------------------------------------------------------


def _ready_doc(
    tmp_path: Path, name: str, text: str
) -> tuple[Path, str, str]:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(exist_ok=True)
    write_pdf(source_dir / name, text)
    root = make_project(tmp_path, config_for(source_dir))
    doc_id = pipeline(root)
    revision = revision_of(root, doc_id)
    rev.record_decisions(
        root, [{"doc_id": doc_id, "revision": revision, "action": "ready"}]
    )
    return root, doc_id, revision


def test_restore_superseded_revision(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rev, "utc_now", lambda: "2026-01-02T00:00:00Z")
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    target = source_dir / "report.pdf"
    write_pdf(target, "first revision")
    root = make_project(tmp_path, config_for(source_dir))
    doc_id = pipeline(root)
    rev_a = revision_of(root, doc_id)
    rev.record_decisions(
        root, [{"doc_id": doc_id, "revision": rev_a, "action": "ready"}]
    )

    # A new revision supersedes A.
    write_pdf(target, "second revision")
    bump_mtime(target)
    inv.run_crawl(root)
    pending = tri.pending_delta(root)
    rev_b = pending[0]["revision"]
    tri.record_decisions(
        root,
        [{"doc_id": doc_id, "revision": rev_b, "decision": "approve"}],
    )
    run_extraction(root)
    rev.record_decisions(
        root, [{"doc_id": doc_id, "revision": rev_b, "action": "ready"}]
    )
    entry_a = entry_of(root, doc_id, rev_a)
    assert entry_a["status"] == "superseded"
    assert entry_a["superseded_by"]["revision"] == rev_b

    # Roll back: restore A; B is retired in favour of A.
    appended = rev.record_decisions(
        root, [{"doc_id": doc_id, "revision": rev_a, "action": "ready"}]
    )
    assert appended == 2  # ready A + superseded B
    manifest = read_manifest(root)
    revisions = manifest["documents"][doc_id]["revisions"]
    assert revisions[rev_a]["status"] == "ready"
    assert "superseded_by" not in revisions[rev_a]
    assert revisions[rev_b]["status"] == "superseded"
    assert revisions[rev_b]["superseded_by"]["revision"] == rev_a
    ready = [r for r, e in revisions.items() if e["status"] == "ready"]
    assert ready == [rev_a]

    pub.run_publish(root)
    current = root / "data/current"
    release = (current.parent / os.readlink(current)).resolve()
    published = {
        path.read_text(encoding="utf-8")
        for path in (release / "extracted").glob("*.md")
    }
    assert any("first revision" in text for text in published)
    assert not any("second revision" in text for text in published)

    # Re-clicking the same submission is a no-op.
    assert (
        rev.record_decisions(
            root, [{"doc_id": doc_id, "revision": rev_a, "action": "ready"}]
        )
        == 0
    )


def test_cross_document_restore_keeps_ready_target(tmp_path: Path) -> None:
    root, doc_a, rev_a = _ready_doc(tmp_path, "a.pdf", "alpha evidence")
    source_dir = tmp_path / "docs"
    write_pdf(source_dir / "b.pdf", "bravo evidence")
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)
    doc_b = next(d for d in read_manifest(root)["documents"] if d != doc_a)
    rev_b = revision_of(root, doc_b)
    rev.record_decisions(
        root, [{"doc_id": doc_b, "revision": rev_b, "action": "ready"}]
    )

    # Retire A in favour of B (cross-document supersession), then restore A.
    appended = rev.record_decisions(
        root,
        [
            {
                "doc_id": doc_a,
                "revision": rev_a,
                "action": "superseded",
                "target_doc_id": doc_b,
                "target_revision": rev_b,
            }
        ],
    )
    assert appended == 1
    assert entry_of(root, doc_a, rev_a)["status"] == "superseded"

    rev.record_decisions(
        root, [{"doc_id": doc_a, "revision": rev_a, "action": "ready"}]
    )
    assert entry_of(root, doc_a, rev_a)["status"] == "ready"
    # The independent ready target was never retired by the restore.
    assert entry_of(root, doc_b, rev_b)["status"] == "ready"


# --- manifest pruning and digest integrity ------------------------------------


def test_approve_then_ignore_before_extract_prunes_entry(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "brief.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    pending = tri.pending_delta(root)
    key = (pending[0]["id"], pending[0]["revision"])
    tri.record_decisions(
        root,
        [{"doc_id": key[0], "revision": key[1], "decision": "approve"}],
    )
    assert read_manifest(root)["documents"][key[0]]["revisions"]
    tri.record_decisions(
        root,
        [{"doc_id": key[0], "revision": key[1], "decision": "ignore"}],
    )
    assert read_manifest(root).get("documents", {}) == {}


def test_publish_rejects_inconsistent_markdown_digest(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    write_pdf(source_dir / "report.pdf")
    root = make_project(tmp_path, config_for(source_dir))
    doc_id = pipeline(root)
    revision = revision_of(root, doc_id)

    with state_lock(root):
        record_revision_facts(
            root,
            doc_id,
            revision,
            {
                "status": "ready",
                "markdown_sha256": "0" * 64,  # differs from the staged filename
            },
        )
    with pytest.raises(EtlError, match="inconsistent"):
        pub.run_publish(root)


# --- real screening integration ------------------------------------------------


def test_raster_pdf_screened_as_candidate_and_published_clean(
    tmp_path: Path, monkeypatch
) -> None:
    import io
    import random

    import pymupdf
    from PIL import Image

    def _fail_vision(*_args, **_kwargs):
        raise AssertionError("vision client creation attempted")

    monkeypatch.setattr(
        "pdf_to_md.vision_converter._create_async_client", _fail_vision
    )
    monkeypatch.setattr(
        "pdf_to_md.hybrid_vision._create_async_client", _fail_vision
    )

    rng = random.Random(7)
    img = Image.new("RGB", (320, 320))
    px = img.load()
    for y in range(320):
        for x in range(320):
            px[x, y] = (
                rng.randrange(256),
                rng.randrange(256),
                rng.randrange(256),
            )
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    pdf_path = source_dir / "visual-report.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Quarterly visual evidence")
    page.insert_image(pymupdf.Rect(72, 100, 392, 420), stream=buf.getvalue())
    pdf.save(pdf_path)
    pdf.close()

    root = make_project(tmp_path, config_for(source_dir))
    inv.run_crawl(root)
    approve_pending(root)
    run_extraction(root)

    items = rev.list_review_items(root)
    assert len(items) == 1
    item = items[0]
    assert item["candidate_units"] >= 1
    assert "unit 1:" in item["candidate_reasons"]
    assert item["candidate_reasons"].split(":", 1)[1].strip()
    assert item["recommended_strategy"] in {
        "targeted",
        "hybrid_pages",
        "full_document",
    }

    rev.record_decisions(
        root,
        [
            {
                "doc_id": item["doc_id"],
                "revision": item["revision"],
                "action": "ready",
            }
        ],
    )
    info = pub.run_publish(root)
    current = root / "data/current"
    release = (current.parent / os.readlink(current)).resolve()
    assert release.name == info["digest"]

    release_files = [
        p for p in release.rglob("*") if p.is_file() and not p.is_symlink()
    ]
    assert {p.suffix for p in release_files} <= {".md", ".json", ".parquet"}
    texts = [
        p.read_text(encoding="utf-8")
        for p in (release / "extracted").rglob("*.md")
    ]
    assert all("![" not in text for text in texts)
    catalog = json.loads(
        (release / "indices" / "catalog.json").read_text(encoding="utf-8")
    )
    assert catalog[0]["vision_extracted"] is False
    assert json.loads(
        (release / "indices" / "visuals.json").read_text(encoding="utf-8")
    ) == []


# --- interactive gate apps & CLI ---------------------------------------------


def test_cli_launches_bundled_marimo_apps_and_requires_ui_extra(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    root = make_project(tmp_path)
    monkeypatch.chdir(root)
    captured: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd, env=None, check=False):
        captured.append((cmd, env or {}))

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main(["triage", "--headless", "--port", "2718"]) == 0
    assert cli.main(["review", "--host", "127.0.0.1", "--no-token"]) == 0
    assert len(captured) == 2

    triage_cmd, triage_env = captured[0]
    assert triage_cmd[:4] == [sys.executable, "-m", "marimo", "run"]
    assert triage_cmd[4].endswith("apps/triage.py")
    assert "--headless" in triage_cmd and "2718" in triage_cmd
    assert triage_env["PINAX_PROJECT_ROOT"] == str(root)

    review_cmd, review_env = captured[1]
    assert review_cmd[:4] == [sys.executable, "-m", "marimo", "run"]
    assert review_cmd[4].endswith("apps/review.py")
    assert "--host" in review_cmd and "--no-token" in review_cmd
    assert review_env["PINAX_PROJECT_ROOT"] == str(root)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert cli.main(["triage"]) == 2
    assert "pinax[ui]" in capsys.readouterr().err


def test_bundled_marimo_apps_import_cleanly() -> None:
    import marimo

    from pinax.apps import review as review_app
    from pinax.apps import triage as triage_app

    assert isinstance(triage_app.app, marimo.App)
    assert isinstance(review_app.app, marimo.App)
