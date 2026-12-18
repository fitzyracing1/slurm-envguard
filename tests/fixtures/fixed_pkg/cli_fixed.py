import argparse

from configs import slurm
from slurm_envguard import validate_profile

parser = argparse.ArgumentParser()
parser.add_argument("--profile", default=None)
args = parser.parse_args()
if args.profile == "marenostrum":
    validate_profile(
        "marenostrum",
        slurm.MarenostrumConfig(),
        {"hf_home": "HF_CACHE_REMOTE", "hf_hub_cache": "HF_CACHE_REMOTE"},
    )
