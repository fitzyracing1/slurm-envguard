"""SLURM / Hugging Face cache preflight checks."""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

_TRUE = {"1", "true", "yes", "on", "y"}


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUE


@dataclasses.dataclass
class Check:
    """One preflight check result."""

    name: str
    status: str  # "ok", "warn" or "error"
    detail: str

    @property
    def ok(self) -> bool:
        return self.status != "error"


class PreflightError(RuntimeError):
    """Raised by :func:`preflight` when ``raise_on_error=True`` and checks fail."""

    def __init__(self, report: "PreflightReport") -> None:
        super().__init__(report.format())
        self.report = report


@dataclasses.dataclass
class PreflightReport:
    checks: list[Check] = dataclasses.field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == "error"]

    @property
    def warnings(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == "warn"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, name: str, status: str, detail: str) -> None:
        self.checks.append(Check(name, status, detail))

    def format(self) -> str:
        marks = {"ok": "OK  ", "warn": "WARN", "error": "FAIL"}
        lines = [f"[{marks[c.status]}] {c.name}: {c.detail}" for c in self.checks]
        summary = (
            "preflight passed"
            if self.ok
            else f"preflight failed ({len(self.errors)} error(s))"
        )
        if self.warnings:
            summary += f", {len(self.warnings)} warning(s)"
        lines.append(summary)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [dataclasses.asdict(c) for c in self.checks],
            "errors": self.errors,
            "warnings": self.warnings,
        }


def hf_repo_dir(repo_id: str, repo_type: str = "model") -> str:
    """Cache folder name Hugging Face uses for a repo, e.g. ``models--org--name``."""
    prefix = {"model": "models", "dataset": "datasets", "space": "spaces"}[repo_type]
    return prefix + "--" + repo_id.strip().strip("/").replace("/", "--")


def default_hf_hub_cache() -> str:
    """Resolve the HF hub cache the same way huggingface_hub does."""
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(var, "").strip()
        if val:
            return os.path.expanduser(val)
    home = os.environ.get("HF_HOME", "").strip()
    if home:
        return os.path.join(os.path.expanduser(home), "hub")
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = os.path.expanduser(xdg) if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "huggingface", "hub")


def _nearest_existing(path: Path) -> Path | None:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return None


def _check_path(
    report: PreflightReport,
    name: str,
    raw: str | None,
    *,
    min_free_gb: float | None,
    check_writable: bool,
) -> None:
    if raw is None or not str(raw).strip():
        report.add(name, "error", "path is not set")
        return
    path = Path(os.path.expanduser(str(raw).strip()))
    if path.exists():
        if not path.is_dir():
            report.add(name, "error", f"{path} exists but is not a directory")
            return
        if check_writable and not os.access(path, os.W_OK | os.X_OK):
            report.add(name, "error", f"{path} is not writable")
            return
        detail = f"{path} exists" + (" and is writable" if check_writable else "")
        status = "ok"
    else:
        anchor = _nearest_existing(path.parent)
        if anchor is None or not anchor.is_dir():
            report.add(name, "error", f"{path} does not exist and no parent directory exists")
            return
        if check_writable and not os.access(anchor, os.W_OK | os.X_OK):
            report.add(
                name,
                "error",
                f"{path} does not exist and parent {anchor} is not writable",
            )
            return
        detail = f"{path} does not exist yet; can be created under {anchor}"
        status = "warn"
    if min_free_gb is not None:
        anchor = _nearest_existing(path)
        try:
            free_gb = shutil.disk_usage(anchor).free / 1e9 if anchor else 0.0
        except OSError as exc:
            report.add(name, "error", f"could not read disk usage for {path}: {exc}")
            return
        if free_gb < min_free_gb:
            report.add(
                name,
                "error",
                f"{detail}; only {free_gb:.2f} GB free, need {min_free_gb:g} GB",
            )
            return
        detail += f"; {free_gb:.2f} GB free"
    report.add(name, status, detail)


def _check_cached_repo(
    report: PreflightReport, cache: Path, repo_id: str, repo_type: str
) -> None:
    folder = cache / hf_repo_dir(repo_id, repo_type)
    label = f"offline {repo_type} {repo_id}"
    snapshots = folder / "snapshots"
    if not folder.is_dir():
        report.add(label, "error", f"not cached: {folder} is missing")
    elif not snapshots.is_dir() or not any(snapshots.iterdir()):
        report.add(label, "error", f"not cached: {snapshots} is missing or empty")
    else:
        report.add(label, "ok", f"cached in {folder}")


def preflight(
    paths: Mapping[str, str | os.PathLike | None] | None = None,
    *,
    min_free_gb: float | None = None,
    offline: bool | None = None,
    hf_hub_cache: str | os.PathLike | None = None,
    hf_models: Sequence[str] = (),
    hf_datasets: Sequence[str] = (),
    check_writable: bool = True,
    raise_on_error: bool = False,
) -> PreflightReport:
    """Check cache/scratch paths and offline Hugging Face caches before a job runs.

    * ``paths``: ``{label: path}``. Each must be set, and either exist as a
      writable directory or be creatable under a writable parent (warning).
    * ``min_free_gb``: minimum free space on the filesystem holding each path.
    * ``offline``: ``True``/``False`` forces the mode; ``None`` reads
      ``HF_HUB_OFFLINE``. In offline mode every repo in ``hf_models`` and
      ``hf_datasets`` must be present in the hub cache with a non-empty
      ``snapshots/`` directory.
    * ``hf_hub_cache``: hub cache directory; by default resolved from
      ``HF_HUB_CACHE``, ``HF_HOME`` or ``~/.cache/huggingface/hub``.
    """
    report = PreflightReport()
    for name, raw in (paths or {}).items():
        _check_path(
            report,
            name,
            None if raw is None else os.fspath(raw),
            min_free_gb=min_free_gb,
            check_writable=check_writable,
        )

    if offline is None:
        is_offline = _truthy(os.environ.get("HF_HUB_OFFLINE"))
        source = "HF_HUB_OFFLINE"
    else:
        is_offline = bool(offline)
        source = "argument"
    report.add("offline mode", "ok", f"{'on' if is_offline else 'off'} ({source})")

    repos = [("model", r) for r in hf_models] + [("dataset", r) for r in hf_datasets]
    if repos:
        if not is_offline:
            report.add(
                "hf cache",
                "ok",
                f"online: skipping cache check for {len(repos)} repo(s)",
            )
        else:
            cache = Path(
                os.path.expanduser(os.fspath(hf_hub_cache))
                if hf_hub_cache
                else default_hf_hub_cache()
            )
            if not cache.is_dir():
                report.add("hf hub cache", "error", f"{cache} does not exist")
            else:
                report.add("hf hub cache", "ok", str(cache))
            for repo_type, repo_id in repos:
                _check_cached_repo(report, cache, repo_id, repo_type)

    if raise_on_error and not report.ok:
        raise PreflightError(report)
    return report
