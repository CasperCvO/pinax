"""Shared ``rclone`` subprocess runner.

All remote metadata and transfer calls go through :func:`run_rclone`, which
detaches stdin, captures output as text, and bounds execution time. A missing
executable or a timeout is an operator-facing :class:`EtlError`; non-zero
exit codes and malformed output stay the callers' responsibility so their
existing retry/stale semantics are preserved.
"""

from __future__ import annotations

import subprocess

from .config import EtlError


def run_rclone(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """Run ``rclone <args>`` with stdin detached and a bounded timeout."""
    try:
        return subprocess.run(
            ["rclone", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise EtlError(
            "rclone executable not found; install rclone and ensure it is on PATH"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise EtlError(
            f"rclone {' '.join(args)} timed out after {timeout} seconds"
        ) from exc
