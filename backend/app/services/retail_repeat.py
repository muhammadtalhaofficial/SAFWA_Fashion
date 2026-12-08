"""Online Retail II repeat-purchase model: serves the summary written by
ml/pipelines/buy_again_online_retail/phase11_deployment.py."""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[3] / "ml" / "pipelines" / "buy_again_online_retail" / "artifacts" / "repeat_model.json"


def summary() -> dict:
    if not ARTIFACT.exists():
        return {"status": "unavailable"}
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))
