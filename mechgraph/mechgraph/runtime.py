"""Runtime feature-cache location supplied by the public search entry point."""
from pathlib import Path
from .config import SETTINGS


def cache_directory():
    path = SETTINGS.get("cache_dir")
    if not path:
        raise RuntimeError("Use MechGraphSearcher.fit() to establish a runtime directory")
    return Path(path)
