"""``pinax`` command line entry point."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .config import EtlError, project_root


def _add_ui_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", help="Bind host passed to marimo run.")
    parser.add_argument("--port", type=int, help="Port passed to marimo run.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Do not open a browser window automatically.",
    )
    parser.add_argument(
        "--no-token",
        action="store_true",
        help="Disable marimo session token authentication.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pinax",
        description="Local-first document inventory, gated extraction, and release publishing.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "init",
        help="Create data/etl.yml and state files when missing.",
    )
    subparsers.add_parser(
        "crawl",
        help="Metadata-only source crawl into inventory.parquet.",
    )
    triage_parser = subparsers.add_parser(
        "triage",
        help="Launch the Gate 1 Marimo triage app.",
    )
    _add_ui_flags(triage_parser)
    subparsers.add_parser(
        "extract",
        help="Fetch and convert Gate-1-approved revisions.",
    )
    review_parser = subparsers.add_parser(
        "review",
        help="Launch the Gate 2 Marimo review app.",
    )
    _add_ui_flags(review_parser)
    subparsers.add_parser(
        "publish",
        help="Build the immutable ready-only release and repoint data/current.",
    )
    return parser


def _launch_app(root: Path, app_name: str, args: argparse.Namespace) -> int:
    if importlib.util.find_spec("marimo") is None:
        raise EtlError("marimo is required for interactive gates; install with `pinax[ui]`")
    app_path = Path(__file__).resolve().parent / "apps" / f"{app_name}.py"
    if not app_path.is_file():
        raise EtlError(f"missing bundled Marimo app: {app_path}")
    cmd = [sys.executable, "-m", "marimo", "run", str(app_path)]
    if args.host:
        cmd.extend(["--host", args.host])
    if args.port is not None:
        cmd.extend(["--port", str(args.port)])
    if args.headless:
        cmd.append("--headless")
    if args.no_token:
        cmd.append("--no-token")
    env = {**os.environ, "PINAX_PROJECT_ROOT": str(root)}
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = project_root()
        if args.command == "init":
            from .config import init_project

            created = init_project(root)
            if created:
                for path in created:
                    print(f"created {path.relative_to(root)}")
            else:
                print("config and state already present; nothing created")
        elif args.command == "crawl":
            from .inventory import run_crawl

            print(f"inventoried {run_crawl(root)} files")
        elif args.command == "triage":
            return _launch_app(root, "triage", args)
        elif args.command == "extract":
            from .extract import run_extraction

            results = run_extraction(root)
            for result in results:
                print(f"{result['outcome']}: {result['doc_id']} @ {result['revision']}")
            if not results:
                print("no approved revisions awaiting extraction")
            if any(r["outcome"] != "extracted" for r in results):
                print("some revisions need attention", file=sys.stderr)
                return 1
        elif args.command == "review":
            return _launch_app(root, "review", args)
        elif args.command == "publish":
            from .publish import run_publish

            info = run_publish(root)
            print(
                f"published {info['documents']} documents to {info['release']} "
                f"(current -> {info['current']})"
            )
    except EtlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
