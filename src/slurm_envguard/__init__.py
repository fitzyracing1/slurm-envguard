"""slurm-envguard: import-safe cluster environment checks for ML and SLURM repos.

Four features:

1. env_path / EnvPath: build paths from environment variables at import time
   without crashing when the variable is unset or blank, plus validate_profile
   to check required paths only when a profile is actually selected.
2. preflight: check cache/scratch paths and, in offline mode, that the
   requested Hugging Face models and datasets are already cached.
3. check_dotenv: compare .env against a template such as .env_copy and flag
   missing, empty, extra or misspelled keys.
4. check_clean_import: import a module and run --help in a fresh subprocess
   with cluster variables blanked, for CI.
"""

from .clean_import import (
    DEFAULT_STRIP_PREFIXES,
    CleanImportReport,
    CleanImportResult,
    build_clean_env,
    check_clean_import,
)
from .dotenv import DotenvIssue, DotenvReport, check_dotenv, parse_dotenv, read_dotenv
from .envpath import (
    EnvPath,
    MissingEnvConfigError,
    ProfileSpec,
    env_path,
    env_value,
    validate_profile,
)
from .preflight import (
    Check,
    PreflightError,
    PreflightReport,
    default_hf_hub_cache,
    hf_repo_dir,
    preflight,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_STRIP_PREFIXES",
    "Check",
    "CleanImportReport",
    "CleanImportResult",
    "DotenvIssue",
    "DotenvReport",
    "EnvPath",
    "MissingEnvConfigError",
    "PreflightError",
    "PreflightReport",
    "ProfileSpec",
    "__version__",
    "build_clean_env",
    "check_clean_import",
    "check_dotenv",
    "default_hf_hub_cache",
    "env_path",
    "env_value",
    "hf_repo_dir",
    "parse_dotenv",
    "preflight",
    "read_dotenv",
    "validate_profile",
]
