# slurm-envguard

Import-safe cluster environment checks for ML, SLURM and Hugging Face repos.
Pure Python standard library, no runtime dependencies, Python >= 3.10.

It generalizes the fix from
[AMALIA-LLM/amalia-lm-eval#3](https://github.com/AMALIA-LLM/amalia-lm-eval/pull/3),
where `os.path.join(os.getenv("HF_CACHE_REMOTE"), ...)` ran at import time and
crashed every CLI call, even `--help`, with
`TypeError: expected str, bytes or os.PathLike object, not NoneType` whenever
`HF_CACHE_REMOTE` was unset.

## Installation

```bash
pip install slurm-envguard
# or from a checkout:
pip install .
```

## The four features

### 1. Lazy env paths and profile validation

```python
from dataclasses import dataclass
from slurm_envguard import env_path, validate_profile

@dataclass(frozen=True)
class MarenostrumConfig:
    # Safe at import time: None when HF_CACHE_REMOTE is unset or blank.
    hf_home: str | None = env_path("HF_CACHE_REMOTE", "huggingface")
    hf_hub_cache: str | None = env_path("HF_CACHE_REMOTE", "huggingface/hub")

# Only when the profile is actually selected:
validate_profile(
    "marenostrum",
    MarenostrumConfig(),
    {"hf_home": "HF_CACHE_REMOTE", "hf_hub_cache": "HF_CACHE_REMOTE"},
)
```

If fields are unresolved this raises `MissingEnvConfigError` (a `ValueError`)
that lists every missing variable and field at once:

```
SLURM profile 'marenostrum' needs HF_CACHE_REMOTE to be set (in the environment or in .env); unresolved: hf_home, hf_hub_cache
```

`required_fields` can also be a plain list of field names. `EnvPath(var, *parts)`
is a lazy alternative that re-reads the environment when used, and
`ProfileSpec(name, required)` bundles a profile's requirements.

### 2. SLURM / Hugging Face cache preflight

```python
from slurm_envguard import preflight

report = preflight(
    {"HF_CACHE_REMOTE": env_path("HF_CACHE_REMOTE"), "out": "/scratch/outputs"},
    min_free_gb=20,
    hf_models=["amalia-llm/AMALIA-9B"],
    hf_datasets=["org/dataset"],
)
print(report.format())
if not report.ok:
    raise SystemExit(1)
```

Each path must be set and either exist as a writable directory or be creatable
under a writable parent (a warning). `min_free_gb` is checked with
`shutil.disk_usage`. In offline mode (`offline=True`, or `offline=None` and
`HF_HUB_OFFLINE` truthy) each model/dataset must be in the hub cache as
`models--org--name` / `datasets--org--name` with a non-empty `snapshots/`.

### 3. `.env` vs `.env_copy` doctor

```python
from slurm_envguard import check_dotenv

report = check_dotenv(".env", ".env_copy", required_keys=["HF_CACHE_REMOTE"])
print(report.format())
```

Flags missing keys, empty values, extra keys, unparsable lines, and likely
typos (via `difflib.get_close_matches`). Uses a small built-in `.env` parser.

### 4. Clean-env import and `--help` check for CI

```python
from slurm_envguard import check_clean_import

report = check_clean_import(module="configs.slurm", cli_module="scripts.cli")
assert report.ok, report.format()
```

Runs a fresh Python subprocess with `HF_*`, `SLURM_*`, `WANDB_*` and `CUDA_*`
variables removed. A variable that a `.env` in the working directory would
reload is blanked instead, because `load_dotenv()` does not override a variable
that is already set.

## CLI reference

```
slurm-envguard --help
slurm-envguard --version

slurm-envguard preflight [--path NAME[=PATH|\$VAR]]... [--min-free-gb N]
                         [--offline | --online] [--hf-hub-cache DIR]
                         [--hf-model REPO_ID]... [--hf-dataset REPO_ID]...
                         [--no-writable] [--json]

slurm-envguard doctor [--env .env] [--template .env_copy] [--no-template]
                      [--require KEY]... [--strict-extra] [--allow-empty]
                      [--warnings-as-errors] [--json]

slurm-envguard check-import [--module MODULE]... [--cli MODULE_OR_SCRIPT]...
                            [--strip VAR]... [--strip-prefix PREFIX]...
                            [--no-default-prefixes] [--cwd DIR]
                            [--pythonpath DIR]... [--timeout SEC] [--python EXE]
```

Exit code is `0` on success, `1` when checks fail, `2` on usage errors.

GitHub Actions:

```yaml
- run: pip install slurm-envguard
- run: slurm-envguard check-import --module configs.slurm --cli scripts.cli
```

## amalia-lm-eval example

See [examples/amalia_lm_eval.md](examples/amalia_lm_eval.md) for the drop-in
replacement of the PR #3 helper in `AMALIA-LLM/amalia-lm-eval`.

## Development

```bash
pip install -e . pytest
python -m pytest -q
python -m unittest discover -s tests
```

## License

MIT (c) 2026 Joshua Almeida
