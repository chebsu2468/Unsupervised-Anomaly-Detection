"""Persistence for fitted models (detectors + ensemble + thresholds)."""
import pickle
from pathlib import Path
from typing import Optional

CACHE_VERSION = 3
MODEL_FILE = "hvac_models.pkl"


def cache_path(model_dir: str) -> Path:
    return Path(model_dir) / MODEL_FILE


def save(model_dir: str, payload: dict) -> Path:
    """Save payload dict to disk. Caller must include at minimum:
    version, train_date, detectors, ensemble, threshold_mgr.
    """
    path = cache_path(model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load(model_dir: str) -> Optional[dict]:
    """Load payload from disk; returns None if missing or version mismatch."""
    path = cache_path(model_dir)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        if payload.get("version") != CACHE_VERSION:
            return None
        return payload
    except Exception:
        return None


def exists(model_dir: str) -> bool:
    return cache_path(model_dir).exists()
