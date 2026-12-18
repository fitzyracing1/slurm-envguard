# Using slurm-envguard in AMALIA-LLM/amalia-lm-eval

This shows how `AMALIA-LLM/amalia-lm-eval` could get the fix from merged PR #3
(`fix: don't crash on import when HF_CACHE_REMOTE is unset`) from
`slurm-envguard` instead of its own helper. Nothing here has been opened as a
PR. It is a proposal for the maintainers to consider.

## 1. Add the dependency (`pyproject.toml`)

```toml
dependencies = [
    # ... existing dependencies ...
    "slurm-envguard>=0.1.0",
]
```

Or in a requirements file: `slurm-envguard>=0.1.0`. It has no dependencies of
its own and supports Python >= 3.10 (amalia requires >= 3.12).

## 2. `configs/slurm.py`

Replace the private `_remote_hf_cache` helper with `env_path`:

```python
from dataclasses import dataclass
from typing import Any
import os
import dotenv

from slurm_envguard import env_path

# load the env variables from a .env file
dotenv.load_dotenv()


@dataclass(frozen=True)
class MarenostrumConfig:
    ...
    hf_home: str | None = env_path("HF_CACHE_REMOTE", "huggingface")
    hf_hub_cache: str | None = env_path("HF_CACHE_REMOTE", "huggingface/hub")
    hf_assets_cache: str | None = env_path("HF_CACHE_REMOTE", "huggingface/assets")
    hf_datasets_cache: str | None = env_path("HF_CACHE_REMOTE", "huggingface/datasets")
    hf_hub_offline: bool = True
```

`env_path` returns `None` when `HF_CACHE_REMOTE` is unset or blank, so importing
`configs.slurm` never raises, exactly like `_remote_hf_cache`.

## 3. `scripts/cli.py` (`_apply_slurm_defaults`)

Only `marenostrum` defines the HF cache fields, so look up the requirements per
profile (a field that does not exist on a profile counts as unresolved):

```python
from slurm_envguard import MissingEnvConfigError, validate_profile

PROFILE_REQUIREMENTS = {
    "marenostrum": {
        "hf_home": "HF_CACHE_REMOTE",
        "hf_hub_cache": "HF_CACHE_REMOTE",
        "hf_assets_cache": "HF_CACHE_REMOTE",
        "hf_datasets_cache": "HF_CACHE_REMOTE",
    },
}


def _apply_slurm_defaults(config: EvalConfig) -> None:
    ...
    selected_config = SLURM_CONFIGS[config.slurm_config]
    logging.info(f"Selected config: {selected_config}")

    required = PROFILE_REQUIREMENTS.get(config.slurm_config)
    if required:
        try:
            validate_profile(config.slurm_config, selected_config, required)
        except MissingEnvConfigError as exc:
            # amalia's own test looks for "ValueError" in the traceback, and
            # MissingEnvConfigError prints under its own class name.
            raise ValueError(str(exc)) from None

    for key, value in asdict(selected_config).items():
        setattr(config, key, value)
```

`validate_profile` raises `MissingEnvConfigError`, a subclass of `ValueError`. It is
re-raised as a plain `ValueError` above so the traceback keeps saying `ValueError`,
as amalia's `tests/test_slurm_config_import.py` expects. The message is
the same message PR #3 produces:

```
SLURM profile 'marenostrum' needs HF_CACHE_REMOTE to be set (in the environment or in .env); unresolved: hf_home, hf_hub_cache, hf_assets_cache, hf_datasets_cache
```

Profiles without those fields (`sardine`, `sardine-h100`, `nova`) are unaffected.

## 4. CI check (GitHub Actions)

```yaml
- name: CLI works without cluster env vars
  run: slurm-envguard check-import --module configs.slurm --cli scripts.cli --strip HF_CACHE_REMOTE
```

This runs `import configs.slurm` and `python -m scripts.cli --help` in a fresh
process with `HF_*`, `SLURM_*`, `WANDB_*`, `CUDA_*` and `HF_CACHE_REMOTE`
removed (or blanked if a `.env` in the repo would reload them).

## 5. Optional extras the dependency adds

```bash
# Before submitting a job: are the cache dirs present/writable, is there space,
# and (offline on Marenostrum) are the model and dataset already cached?
slurm-envguard preflight --path HF_CACHE_REMOTE --min-free-gb 20 \
    --hf-hub-cache "$HF_CACHE_REMOTE/huggingface/hub" --hf-model amalia-llm/AMALIA-9B

# Did someone copy .env_copy to .env and fill it in correctly?
slurm-envguard doctor --env .env --template .env_copy --require HF_CACHE_REMOTE
```

The verified diff of this change against amalia-lm-eval `main` (7b23916) is in
[amalia_lm_eval_dropin.patch](amalia_lm_eval_dropin.patch). With it applied,
amalia's 3 tests in `tests/test_slurm_config_import.py` pass.
