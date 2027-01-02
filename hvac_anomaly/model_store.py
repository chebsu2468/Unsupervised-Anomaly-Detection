"""Persistence for fitted models (detectors + ensemble + thresholds)."""
import pickle
from pathlib import Path
from typing import List, Optional

CACHE_VERSION = 3
MODEL_FILE = "hvac_models.pkl"


def cache_path(model_dir: str, filename: Optional[str] = None) -> Path:
    return Path(model_dir) / (filename or MODEL_FILE)


def save(model_dir: str, payload: dict,
         filename: Optional[str] = None) -> Path:
    path = cache_path(model_dir, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load(model_dir: str, filename: Optional[str] = None) -> Optional[dict]:
    path = cache_path(model_dir, filename)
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


def exists(model_dir: str, filename: Optional[str] = None) -> bool:
    return cache_path(model_dir, filename).exists()


def list_models(model_dir: str) -> List[dict]:
    root = Path(model_dir)
    if not root.exists():
        return []
    out = []
    for p in sorted(root.glob("*.pkl")):
        info = {
            "name": p.name, "path": str(p),
            "size": p.stat().st_size, "mtime": p.stat().st_mtime,
            "train_date": "", "validated": False, "threshold": None,
            "normalization": None,
        }
        try:
            with open(p, "rb") as fh:
                payload = pickle.load(fh)
            info["train_date"] = str(payload.get("train_date", "") or "")
            ti = payload.get("tuning_info", {}) or {}
            info["validated"] = bool(ti.get("labeled_mode", False))
            info["threshold"] = ti.get("threshold")
            pre_cfg = payload.get("preprocessor_config") or {}
            info["normalization"] = (
                ti.get("best_normalization")
                or pre_cfg.get("normalization")
            )
        except Exception:
            pass
        out.append(info)
    return out
