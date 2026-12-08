"""Hand data from one phase to the next.

Each phase saves what the next phase needs into the dataset's `work/` folder
(git-ignored, rebuilt by running the phases in order) with pickle, the standard
library's serializer (joblib is not available on this machine).
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ML = Path(__file__).resolve().parents[2]
ROOT = ML.parent


def setup() -> None:
    """Make `common.*` (ml/common) and `pipelines.common.*` importable from a phase script,
    and run from the project root so relative data paths resolve the same way."""
    import os

    os.chdir(ROOT)
    for p in (str(ML), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def save(dataset_dir: Path, name: str, obj) -> Path:
    out = Path(dataset_dir) / "work" / f"{name}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def load(dataset_dir: Path, name: str):
    p = Path(dataset_dir) / "work" / f"{name}.pkl"
    if not p.exists():
        raise SystemExit(f"{p} not found: run the earlier phase first.")
    with open(p, "rb") as f:
        return pickle.load(f)


def save_json(path: Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    return path
