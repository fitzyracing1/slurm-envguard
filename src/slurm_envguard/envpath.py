"""Lazy, import-safe environment paths and profile validation."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from typing import Any


def env_value(var: str, default: str | None = None) -> str | None:
    """Return the value of ``var``, or ``default`` when it is unset or blank.

    Surrounding whitespace is stripped. Never raises.
    """
    raw = os.environ.get(var)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def env_path(var: str, *parts: str, default: str | None = None) -> str | None:
    """Join ``parts`` under the directory named by environment variable ``var``.

    Safe to call at import time: when ``var`` is unset or blank, returns
    ``default`` (``None`` by default) instead of raising ``TypeError`` the way
    ``os.path.join(os.getenv(var), ...)`` does. A leading ``~`` is expanded.
    """
    base = env_value(var)
    if base is None:
        return default
    return os.path.join(os.path.expanduser(base), *parts)


class EnvPath:
    """A path under an environment variable, resolved each time it is read.

    Useful when a ``.env`` file is loaded *after* the config module is imported:
    ``str(path)`` and ``os.fspath(path)`` read the environment at that moment.
    """

    __slots__ = ("var", "parts", "default")

    def __init__(self, var: str, *parts: str, default: str | None = None) -> None:
        self.var = var
        self.parts = tuple(parts)
        self.default = default

    def resolve(self) -> str | None:
        return env_path(self.var, *self.parts, default=self.default)

    @property
    def is_resolved(self) -> bool:
        return self.resolve() is not None

    def __fspath__(self) -> str:
        value = self.resolve()
        if value is None:
            raise TypeError(
                f"{self.var} is not set, so this path cannot be used as a file path"
            )
        return value

    def __str__(self) -> str:
        return self.__fspath__()

    def __repr__(self) -> str:
        extra = "".join(f", {p!r}" for p in self.parts)
        return f"EnvPath({self.var!r}{extra}) -> {self.resolve()!r}"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EnvPath):
            return (self.var, self.parts, self.default) == (
                other.var,
                other.parts,
                other.default,
            )
        if isinstance(other, str) or other is None:
            return self.resolve() == other
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]


class MissingEnvConfigError(ValueError):
    """A selected profile needs environment variables that are not set."""

    def __init__(
        self,
        message: str,
        *,
        profile: str,
        missing_vars: Sequence[str] = (),
        unresolved_fields: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.profile = profile
        self.missing_vars = list(missing_vars)
        self.unresolved_fields = list(unresolved_fields)


def _get_field(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _has_field(config: Any, name: str) -> bool:
    if isinstance(config, Mapping):
        return name in config
    return hasattr(config, name)


def _is_unresolved(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, EnvPath):
        return not value.is_resolved
    if isinstance(value, (str, os.PathLike)):
        return not str(os.fspath(value)).strip()
    return False


def _normalize_required(
    required_fields: Mapping[str, str | None] | Sequence[str],
) -> list[tuple[str, str | None]]:
    if isinstance(required_fields, Mapping):
        return [(field, var) for field, var in required_fields.items()]
    if isinstance(required_fields, str):
        return [(required_fields, None)]
    return [(field, None) for field in required_fields]


def validate_profile(
    profile_name: str,
    config: Any,
    required_fields: Mapping[str, str | None] | Sequence[str],
    *,
    kind: str = "SLURM profile",
    env_file: str = ".env",
    check_exists: bool = False,
) -> None:
    """Check that a selected profile has every required path resolved.

    ``config`` may be a dataclass, any object, or a mapping. ``required_fields``
    is either a sequence of field names or a mapping of field name to the
    environment variable it comes from, e.g.
    ``{"hf_home": "HF_CACHE_REMOTE", "activate_env": "ACTIVATE_ENV"}``.

    A field counts as unresolved when it is ``None``, blank, an unresolved
    :class:`EnvPath`, or (with ``check_exists=True``) a path that does not
    exist. Every problem is reported at once in one
    :class:`MissingEnvConfigError`, a subclass of ``ValueError``. Call this
    only when the profile is actually selected, so imports stay safe.
    """
    unresolved: list[str] = []
    missing_vars: list[str] = []
    not_found: list[str] = []
    for field, var in _normalize_required(required_fields):
        value = _get_field(config, field)
        bad = not _has_field(config, field) or _is_unresolved(value)
        if not bad and check_exists:
            path = value.resolve() if isinstance(value, EnvPath) else os.fspath(value)
            if not os.path.exists(os.path.expanduser(str(path))):
                bad = True
                not_found.append(field)
        if bad:
            unresolved.append(field)
            if var and var not in missing_vars:
                missing_vars.append(var)
    if not unresolved:
        return
    subject = f"{kind} '{profile_name}'" if kind else f"'{profile_name}'"
    if missing_vars:
        need = (
            f"needs {', '.join(missing_vars)} to be set "
            f"(in the environment or in {env_file})"
        )
    else:
        need = (
            "has required settings that are not set "
            f"(check the environment or {env_file})"
        )
    message = f"{subject} {need}; unresolved: {', '.join(unresolved)}"
    if not_found:
        message += f"; not found on disk: {', '.join(not_found)}"
    raise MissingEnvConfigError(
        message,
        profile=profile_name,
        missing_vars=missing_vars,
        unresolved_fields=unresolved,
    )


@dataclasses.dataclass(frozen=True)
class ProfileSpec:
    """Declarative description of which fields a profile needs, and from where."""

    name: str
    required: Mapping[str, str | None] | Sequence[str]
    kind: str = "SLURM profile"

    def validate(self, config: Any, *, check_exists: bool = False) -> None:
        validate_profile(
            self.name,
            config,
            self.required,
            kind=self.kind,
            check_exists=check_exists,
        )

    def unresolved_fields(self, config: Any) -> list[str]:
        out = []
        for field, _ in _normalize_required(self.required):
            if not _has_field(config, field) or _is_unresolved(_get_field(config, field)):
                out.append(field)
        return out

    def is_valid(self, config: Any) -> bool:
        return not self.unresolved_fields(config)
