"""Local-first document ETL: inventory, gated extraction, and release publishing."""

from .cli import main
from .publish import RELEASE_SCHEMA_VERSION

__all__ = ["RELEASE_SCHEMA_VERSION", "main"]
