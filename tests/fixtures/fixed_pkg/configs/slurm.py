# Mimics amalia-lm-eval configs/slurm.py AFTER PR #3, using slurm-envguard.
from dataclasses import dataclass

from slurm_envguard import env_path


@dataclass(frozen=True)
class MarenostrumConfig:
    hf_home: str | None = env_path("HF_CACHE_REMOTE", "huggingface")
    hf_hub_cache: str | None = env_path("HF_CACHE_REMOTE", "huggingface/hub")
