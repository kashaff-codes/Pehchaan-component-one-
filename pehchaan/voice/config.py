"""Load configs/voice.yaml and resolve paths."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "voice.yaml"


class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v


@lru_cache(maxsize=1)
def load(path: str | None = None) -> Cfg:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = Cfg(yaml.safe_load(f))
    data_root = Path(os.environ.get("PEHCHAAN_DATA", cfg["paths"]["data_root"]))
    p = cfg["paths"]
    p["data_root"] = str(data_root)
    p["asvspoof5"] = str(data_root / p["asvspoof5"])
    p["lums_urdu"] = str(data_root / p["lums_urdu"])
    p["work"] = str(data_root / p["work"])
    p["results"] = str(REPO_ROOT / p["results"])
    p["models"] = str(REPO_ROOT / p["models"])
    if os.environ.get("PEHCHAAN_QUICK"):
        # smoke-test mode (e.g. a quick Colab check): tiny subsets, one short epoch per network
        cfg["subset"].update(train=2000, dev=800, eval=1500, urdu=600)
        for m in ("aasist", "xlsr"):
            cfg["models"][m].update(epochs=1, max_minutes=1.5)
        cfg["models"]["lfcc_rf"]["n_estimators"] = min(cfg["models"]["lfcc_rf"].get("n_estimators", 300), 100)
    return cfg


def path(key: str) -> Path:
    q = Path(load()["paths"][key])
    q.mkdir(parents=True, exist_ok=True)
    return q
