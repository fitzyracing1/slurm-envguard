"""A small ``.env`` parser and a ``.env`` vs template (``.env_copy``) doctor."""

from __future__ import annotations

import dataclasses
import difflib
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

_LINE = re.compile(
    r"""^\s*(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_.]*)\s*(?:=|:\s)\s*(?P<value>.*?)\s*$"""
)
_KEY_ONLY = re.compile(r"^\s*(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_.]*)\s*$")


def _unquote(value: str) -> str:
    value = value.strip()
    if value[:1] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        while quote == '"' and end > 0 and value[end - 1] == "\\":
            end = value.find(quote, end + 1)
        if end > 0:
            inner = value[1:end]
            if quote == '"':
                inner = (
                    inner.replace("\\n", "\n")
                    .replace('\\"', '"')
                    .replace("\\\\", "\\")
                )
            return inner
    # strip inline comments on unquoted values: KEY=value # comment
    match = re.search(r"\s+#", value)
    if match:
        value = value[: match.start()]
    return value.strip()


def parse_dotenv(text: str) -> tuple[dict[str, str], list[str]]:
    """Parse ``.env`` text.

    Returns ``(values, problems)``. Supports ``export KEY=value``, single and
    double quotes, ``#`` comments and blank lines. Later duplicates win.
    """
    values: dict[str, str] = {}
    problems: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(line)
        if match:
            values[match.group("key")] = _unquote(match.group("value"))
            continue
        if _KEY_ONLY.match(line):
            problems.append(f"line {lineno}: {stripped!r} has no '=' and no value")
            continue
        problems.append(f"line {lineno}: cannot parse {stripped!r}")
    return values, problems


def read_dotenv(path: str | os.PathLike) -> tuple[dict[str, str], list[str]]:
    return parse_dotenv(Path(path).read_text(encoding="utf-8"))


@dataclasses.dataclass
class DotenvIssue:
    kind: str  # missing | empty | typo | extra | duplicate_template | parse | file
    key: str | None
    message: str
    severity: str  # "error" or "warning"


@dataclasses.dataclass
class DotenvReport:
    env_file: str
    template_file: str | None
    env_values: dict[str, str] = dataclasses.field(default_factory=dict)
    template_keys: list[str] = dataclasses.field(default_factory=list)
    missing: list[str] = dataclasses.field(default_factory=list)
    empty: list[str] = dataclasses.field(default_factory=list)
    extra: list[str] = dataclasses.field(default_factory=list)
    typos: dict[str, str] = dataclasses.field(default_factory=dict)  # extra key -> template key
    issues: list[DotenvIssue] = dataclasses.field(default_factory=list)

    @property
    def errors(self) -> list[DotenvIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[DotenvIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def format(self) -> str:
        head = f"doctor: {self.env_file}"
        if self.template_file:
            head += f" vs {self.template_file}"
        lines = [head]
        for issue in self.issues:
            tag = "ERROR" if issue.severity == "error" else "WARN "
            lines.append(f"[{tag}] {issue.message}")
        if self.ok:
            lines.append(
                "doctor passed"
                + (f" ({len(self.warnings)} warning(s))" if self.warnings else "")
            )
        else:
            lines.append(
                f"doctor failed ({len(self.errors)} error(s), {len(self.warnings)} warning(s))"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "env_file": self.env_file,
            "template_file": self.template_file,
            "missing": self.missing,
            "empty": self.empty,
            "extra": self.extra,
            "typos": self.typos,
            "issues": [dataclasses.asdict(i) for i in self.issues],
        }


def check_dotenv(
    env_file: str | os.PathLike = ".env",
    template_file: str | os.PathLike | None = ".env_copy",
    required_keys: Iterable[str] | None = None,
    *,
    strict_extra: bool = False,
    empty_is_error: bool = True,
) -> DotenvReport:
    """Compare ``env_file`` with a template and flag configuration problems.

    * missing: key in the template (or ``required_keys``) but not in ``env_file``
      -> error. If a similar extra key exists it is reported as a likely typo.
    * empty: key present with an empty value -> error (warning if
      ``empty_is_error=False``).
    * extra: key in ``env_file`` but not in the template -> warning (error if
      ``strict_extra=True``), with a "did you mean" hint when it looks like a typo.
    """
    env_path = Path(env_file)
    report = DotenvReport(
        env_file=str(env_file),
        template_file=str(template_file) if template_file else None,
    )
    required = list(required_keys or [])

    template: dict[str, str] = {}
    if template_file:
        tpath = Path(template_file)
        if tpath.is_file():
            template, tproblems = read_dotenv(tpath)
            for p in tproblems:
                report.issues.append(
                    DotenvIssue("parse", None, f"{template_file}: {p}", "warning")
                )
        else:
            report.issues.append(
                DotenvIssue("file", None, f"template {template_file} not found", "warning")
            )
            report.template_file = None
    report.template_keys = list(template)

    if not env_path.is_file():
        hint = f"; copy {template_file} to {env_file} and fill it in" if template_file else ""
        report.issues.append(
            DotenvIssue("file", None, f"{env_file} not found{hint}", "error")
        )
        report.missing = list(dict.fromkeys(list(template) + required))
        return report

    env, problems = read_dotenv(env_path)
    report.env_values = env
    for p in problems:
        report.issues.append(DotenvIssue("parse", None, f"{env_file}: {p}", "error"))

    expected = list(dict.fromkeys(list(template) + required))
    report.missing = [k for k in expected if k not in env]
    report.empty = [k for k in expected if k in env and not env[k].strip()]
    # Keys that are in .env but empty, even if not expected, are still worth flagging
    # only when they are expected or required; extra empty keys are covered by extra.
    report.extra = [k for k in env if k not in expected] if (template or required) else []
    if not template and not required:
        report.empty = [k for k in env if not env[k].strip()]

    for key in report.extra:
        close = difflib.get_close_matches(key, report.missing, n=1, cutoff=0.75)
        if close:
            report.typos[key] = close[0]

    for key in report.missing:
        typo = next((e for e, t in report.typos.items() if t == key), None)
        msg = f"{key} is missing from {env_file}"
        if typo:
            msg += f" (found {typo}, probably a typo)"
        report.issues.append(DotenvIssue("missing", key, msg, "error"))
    for key in report.empty:
        report.issues.append(
            DotenvIssue(
                "empty",
                key,
                f"{key} is set but empty in {env_file}",
                "error" if empty_is_error else "warning",
            )
        )
    for key in report.extra:
        if key in report.typos:
            msg = f"{key} looks like a typo of {report.typos[key]}"
            report.issues.append(DotenvIssue("typo", key, msg, "warning"))
        else:
            report.issues.append(
                DotenvIssue(
                    "extra",
                    key,
                    f"{key} is in {env_file} but not in {template_file or 'the required keys'}",
                    "error" if strict_extra else "warning",
                )
            )
    return report


def dotenv_values_equal(a: Mapping[str, str], b: Mapping[str, str]) -> bool:
    return dict(a) == dict(b)
