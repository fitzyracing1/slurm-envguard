"""Command-line interface: slurm-envguard."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

from . import __version__
from .clean_import import DEFAULT_STRIP_PREFIXES, check_clean_import
from .dotenv import check_dotenv
from .envpath import env_path
from .preflight import preflight


def _path_arg(item: str) -> tuple[str, str | None]:
    """NAME=PATH, NAME=$VAR or NAME (read env var NAME)."""
    if "=" in item:
        name, value = item.split("=", 1)
        if value.startswith("$") and "/" not in value:
            return name, env_path(value[1:])
        return name, value or None
    return item, env_path(item)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slurm-envguard",
        description=(
            "Import-safe cluster environment checks: preflight cache paths, "
            "doctor .env files, and verify clean-env imports."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("preflight", help="check cache/scratch paths and offline HF caches")
    p.add_argument(
        "--path",
        action="append",
        default=[],
        metavar="NAME[=PATH]",
        help="path to check; NAME alone reads env var NAME, NAME=$VAR reads VAR",
    )
    p.add_argument("--min-free-gb", type=float, default=None)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--offline", dest="offline", action="store_true", default=None,
                      help="force offline mode (check the local HF cache)")
    mode.add_argument("--online", dest="offline", action="store_false",
                      help="force online mode (skip HF cache checks)")
    p.add_argument("--hf-hub-cache", default=None)
    p.add_argument("--hf-model", action="append", default=[], metavar="REPO_ID")
    p.add_argument("--hf-dataset", action="append", default=[], metavar="REPO_ID")
    p.add_argument("--no-writable", action="store_true", help="do not require writable paths")
    p.add_argument("--json", action="store_true", help="print the report as JSON")

    d = sub.add_parser("doctor", help="compare .env with a template such as .env_copy")
    d.add_argument("--env", default=".env")
    d.add_argument("--template", default=".env_copy")
    d.add_argument("--no-template", action="store_true", help="only check --require keys")
    d.add_argument("--require", action="append", default=[], metavar="KEY")
    d.add_argument("--strict-extra", action="store_true", help="treat extra keys as errors")
    d.add_argument("--allow-empty", action="store_true", help="empty values are warnings")
    d.add_argument("--warnings-as-errors", action="store_true")
    d.add_argument("--json", action="store_true")

    c = sub.add_parser(
        "check-import",
        help="import a module / run --help in a fresh process with cluster vars blanked",
    )
    c.add_argument("--module", action="append", default=[], metavar="MODULE")
    c.add_argument("--cli", action="append", default=[], metavar="MODULE_OR_SCRIPT")
    c.add_argument("--strip", action="append", default=[], metavar="VAR",
                   help="extra variable to blank (repeatable)")
    c.add_argument("--strip-prefix", action="append", default=None, metavar="PREFIX",
                   help="prefixes to blank (default: " + ", ".join(DEFAULT_STRIP_PREFIXES) + ")")
    c.add_argument("--no-default-prefixes", action="store_true")
    c.add_argument("--cwd", default=None)
    c.add_argument("--pythonpath", action="append", default=[], metavar="DIR")
    c.add_argument("--timeout", type=float, default=30.0)
    c.add_argument("--python", default=None, help="interpreter to run (default: this one)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    if args.command == "preflight":
        paths = dict(_path_arg(item) for item in args.path)
        report = preflight(
            paths,
            min_free_gb=args.min_free_gb,
            offline=args.offline,
            hf_hub_cache=args.hf_hub_cache,
            hf_models=args.hf_model,
            hf_datasets=args.hf_dataset,
            check_writable=not args.no_writable,
        )
        print(json.dumps(report.to_dict(), indent=2) if args.json else report.format())
        return 0 if report.ok else 1

    if args.command == "doctor":
        report = check_dotenv(
            args.env,
            None if args.no_template else args.template,
            args.require or None,
            strict_extra=args.strict_extra,
            empty_is_error=not args.allow_empty,
        )
        print(json.dumps(report.to_dict(), indent=2) if args.json else report.format())
        if not report.ok:
            return 1
        if args.warnings_as_errors and report.warnings:
            return 1
        return 0

    if args.command == "check-import":
        if not args.module and not args.cli:
            parser.error("check-import needs --module and/or --cli")
        prefixes: list[str] = [] if args.no_default_prefixes else list(DEFAULT_STRIP_PREFIXES)
        if args.strip_prefix:
            prefixes += args.strip_prefix
        cwd = args.cwd or os.getcwd()
        ok = True
        outputs = []
        for module in args.module or [None]:
            for cli in args.cli or [None]:
                if module is None and cli is None:
                    continue
                rep = check_clean_import(
                    module,
                    cli,
                    strip_vars=args.strip,
                    strip_prefixes=prefixes,
                    cwd=cwd,
                    pythonpath=args.pythonpath or None,
                    timeout=args.timeout,
                    python=args.python,
                )
                outputs.append(rep.format())
                ok = ok and rep.ok
        print("\n".join(outputs))
        return 0 if ok else 1

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
