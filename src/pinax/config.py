"""Project-root discovery and typed ``data/etl.yml`` source configuration."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ANSWERS_FILE = ".copier-answers.yml"
CONFIG_PATH = Path("data/etl.yml")
STATE_DIR = Path("data/state")
ETL_WORK_DIR = Path("data/processed/etl")
INVENTORY_PATH = ETL_WORK_DIR / "inventory.parquet"
STAGED_DIR = ETL_WORK_DIR / "staged"
RELEASES_DIR = ETL_WORK_DIR / "releases"
CURRENT_LINK = Path("data/current")
TRIAGE_CSV = STATE_DIR / "triage.csv"
REVIEW_CSV = STATE_DIR / "review.csv"
MANIFEST_YML = STATE_DIR / "manifest.yml"
LOCK_PATH = STATE_DIR / ".lock"

ALLOWED_SUFFIXES = frozenset({".pdf", ".pptx", ".docx", ".xlsx"})

STARTER_CONFIG = "sources: []\n"

TRIAGE_FIELDNAMES = ("decided_at", "doc_id", "revision", "decision")
REVIEW_FIELDNAMES = (
    "decided_at",
    "doc_id",
    "revision",
    "decision",
    "target_doc_id",
    "target_revision",
)

_SOURCE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_RCLONE_ROOT = re.compile(r"^[A-Za-z0-9_.-]+:.+")


class EtlError(RuntimeError):
    """Operator-facing failure raised by the document ETL pipeline."""


def project_root() -> Path:
    """Return the workspace root or refuse outside a Pinax project."""
    root = Path.cwd()
    if not (root / ANSWERS_FILE).is_file() and not (root / CONFIG_PATH).is_file():
        raise EtlError(
            f"run pinax from a pinax workspace root "
            f"(neither {ANSWERS_FILE} nor {CONFIG_PATH} found in {root})"
        )
    return root


class Source(BaseModel):
    """One configured document source."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal["local", "rclone"]
    root: str

    @field_validator("id")
    @classmethod
    def _id_is_a_stable_alias(cls, value: str) -> str:
        if not _SOURCE_ID.fullmatch(value):
            raise ValueError("source id must match [a-z0-9][a-z0-9_-]*")
        return value

    @field_validator("root")
    @classmethod
    def _root_is_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source root must not be empty")
        return value

    @model_validator(mode="after")
    def _root_matches_kind(self) -> Source:
        if self.kind == "local":
            if not Path(self.root).is_absolute():
                raise ValueError("local source root must be an absolute path")
        elif self.root.startswith("-") or not _RCLONE_ROOT.fullmatch(self.root):
            raise ValueError("rclone root must look like 'remote:folder'")
        return self


class EtlConfig(BaseModel):
    """Contents of ``data/etl.yml`` (unknown keys are rejected)."""

    model_config = ConfigDict(extra="forbid")

    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_source_ids(self) -> EtlConfig:
        ids = [source.id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("source ids must be unique")
        return self


def validate_source_paths(config: EtlConfig, root: Path) -> None:
    """Reject local roots that are missing, symlinked, or overlap project data."""
    data_dir = (root / "data").resolve()
    for source in config.sources:
        if source.kind != "local":
            continue
        path = Path(source.root)
        components = path
        while components != components.parent:
            if components.is_symlink():
                raise EtlError(
                    f"local source root contains a symlink component: {components}"
                )
            components = components.parent
        resolved = path.resolve()
        if not resolved.is_dir():
            raise EtlError(f"local source root is not a directory: {resolved}")
        if (
            resolved == data_dir
            or resolved.is_relative_to(data_dir)
            or data_dir.is_relative_to(resolved)
        ):
            raise EtlError(
                f"local source root {resolved} must not overlap project data {data_dir}"
            )


def load_config(root: Path) -> EtlConfig:
    path = root / CONFIG_PATH
    if not path.is_file():
        raise EtlError(f"missing {CONFIG_PATH}; run `pinax init` first")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        config = EtlConfig.model_validate(raw)
    except ValidationError as exc:
        raise EtlError(f"invalid {CONFIG_PATH}: {exc}") from exc
    validate_source_paths(config, root)
    return config


def init_project(root: Path) -> list[Path]:
    """Create starter config and state files only when absent."""
    created: list[Path] = []
    config_path = root / CONFIG_PATH
    if not config_path.exists():
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(STARTER_CONFIG, encoding="utf-8")
        created.append(config_path)
    state_dir = root / STATE_DIR
    state_dir.mkdir(parents=True, exist_ok=True)
    triage_path = root / TRIAGE_CSV
    if not triage_path.exists():
        triage_path.write_text(",".join(TRIAGE_FIELDNAMES) + "\n", encoding="utf-8")
        created.append(triage_path)
    manifest_path = root / MANIFEST_YML
    if not manifest_path.exists():
        manifest_path.write_text("version: 1\ndocuments: {}\n", encoding="utf-8")
        created.append(manifest_path)
    return created
