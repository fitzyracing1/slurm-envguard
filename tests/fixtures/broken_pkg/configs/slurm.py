# Mimics amalia-lm-eval configs/slurm.py BEFORE PR #3.
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class MarenostrumConfig:
    hf_home: str = os.path.join(os.getenv("HF_CACHE_REMOTE"), "huggingface")
