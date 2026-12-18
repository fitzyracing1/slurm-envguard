"""Clean-environment import and ``--help`` check for CI."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_STRIP_PREFIXES: tuple[str, ...] = ("HF_", "SLURM_", "WANDB_", "CUDA_")


@dataclasses.dataclass
class CleanImportResult:
    label: str
    command: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


@dataclasses.dataclass
class CleanImportReport:
    stripped: list[str]
    results: list[CleanImportResult] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(r.ok for r in self.results)

    def format(self) -> str:
        lines = [
            "clean-env check: cleared "
            + (", ".join(self.stripped) if self.stripped else "(no matching variables)")
        ]
        for r in self.results:
            status = "OK  " if r.ok else "FAIL"
            code = "timeout" if r.timed_out else f"exit {r.returncode}"
            lines.append(f"[{status}] {r.label} ({code})")
            if not r.ok:
                tail = (r.stderr or r.stdout).strip().splitlines()[-15:]
                lines.extend("    " + t for t in tail)
        lines.append("clean-env check passed" if self.ok else "clean-env check failed")
        return "\n".join(lines)


def _dotenv_keys(directory: Path) -> set[str]:
    """Keys a .env in directory would load (.env_copy is not loaded)."""
    from .dotenv import parse_dotenv

    keys: set[str] = set()
    f = directory / ".env"
    if f.is_file():
        try:
            values, _ = parse_dotenv(f.read_text(encoding="utf-8"))
            keys.update(values)
        except OSError:
            pass
    return keys


def build_clean_env(
    strip_vars: Sequence[str] = (),
    strip_prefixes: Sequence[str] = DEFAULT_STRIP_PREFIXES,
    *,
    cwd: str | os.PathLike | None = None,
    pythonpath: str | os.PathLike | Sequence[str | os.PathLike] | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Return an environment with cluster variables unset or blanked.

    Variables are removed, so os.getenv(var) returns None exactly as on a
    fresh machine. The exception is a variable that a .env file in cwd would
    load: python-dotenv's load_dotenv() does not override a variable that is
    already set, so such a variable is set to the empty string instead, which
    stops the .env from leaking a real value. env_path treats blank and unset
    the same.
    """
    env = dict(os.environ if base_env is None else base_env)
    prefixes = tuple(strip_prefixes)
    explicit = set(strip_vars)
    workdir = Path(cwd) if cwd else Path.cwd()
    dotenv_keys = _dotenv_keys(workdir)
    candidates = set(env) | dotenv_keys | explicit
    stripped = sorted(
        k for k in candidates if k in explicit or (prefixes and k.startswith(prefixes))
    )
    for key in stripped:
        if key in dotenv_keys:
            env[key] = ""
        else:
            env.pop(key, None)
    if pythonpath is not None:
        if isinstance(pythonpath, (str, os.PathLike)):
            parts = [os.fspath(pythonpath)]
        else:
            parts = [os.fspath(p) for p in pythonpath]
        existing = env.get("PYTHONPATH")
        if existing:
            parts.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env, stripped


def _run(
    label: str, cmd: list[str], env: dict[str, str], cwd: str | None, timeout: float
) -> CleanImportResult:
    try:
        proc = subprocess.run(
            cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        return CleanImportResult(
            label,
            cmd,
            None,
            exc.stdout if isinstance(exc.stdout, str) else "",
            exc.stderr if isinstance(exc.stderr, str) else "",
            timed_out=True,
        )
    return CleanImportResult(label, cmd, proc.returncode, proc.stdout, proc.stderr)


def check_clean_import(
    module: str | None = None,
    cli_module: str | None = None,
    strip_vars: Sequence[str] = (),
    strip_prefixes: Sequence[str] = DEFAULT_STRIP_PREFIXES,
    *,
    cwd: str | os.PathLike | None = None,
    pythonpath: str | os.PathLike | Sequence[str | os.PathLike] | None = None,
    timeout: float = 30.0,
    python: str | None = None,
    cli_args: Sequence[str] = ("--help",),
) -> CleanImportReport:
    """Import ``module`` and/or run ``cli_module --help`` in a fresh, clean process.

    ``cli_module`` may be a module name (run with ``python -m``) or a path to a
    ``.py`` script. ``python`` defaults to the current interpreter, so the
    check uses the same environment the package is installed in.
    """
    if not module and not cli_module:
        raise ValueError("check_clean_import needs module and/or cli_module")
    exe = python or sys.executable
    env, stripped = build_clean_env(
        strip_vars, strip_prefixes, cwd=cwd, pythonpath=pythonpath
    )
    workdir = os.fspath(cwd) if cwd else None
    report = CleanImportReport(stripped=stripped)
    if module:
        code = f"import importlib; importlib.import_module({module!r})"
        report.results.append(
            _run(f"import {module}", [exe, "-c", code], env, workdir, timeout)
        )
    if cli_module:
        if cli_module.endswith(".py") or os.sep in cli_module:
            cmd = [exe, cli_module, *cli_args]
        else:
            cmd = [exe, "-m", cli_module, *cli_args]
        label = f"{cli_module} {' '.join(cli_args)}".strip()
        report.results.append(_run(label, cmd, env, workdir, timeout))
    return report
