"""Read published v9 specialty parameters without importing the generator."""
from functools import lru_cache
import json

from ot_ppo import config


@lru_cache(maxsize=1)
def load_ne_runtime():
    with config.NE_V9_RUNTIME_FILE.open(encoding="utf-8") as handle:
        return json.load(handle)
