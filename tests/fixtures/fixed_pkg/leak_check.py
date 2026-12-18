# Loads .env like amalia does; passes only if HF_CACHE_REMOTE stays blank.
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # minimal stand-in for python-dotenv: never overrides an existing variable
    with open(".env") as fh:
        for line in fh:
            k, _, v = line.strip().partition("=")
            if k and k not in os.environ:
                os.environ[k] = v
assert not os.environ.get("HF_CACHE_REMOTE"), os.environ.get("HF_CACHE_REMOTE")
