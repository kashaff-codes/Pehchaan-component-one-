"""Pehchaan output contract, shared by every modality (face, voice).

This is the ONLY piece the voice module shares with the face module: labels, fixed
wording, band logic, hashing and the JSON fields. Keep it modality-agnostic.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from typing import Any

PKT = timezone(timedelta(hours=5), name="PKT")

LABEL_SIGNS = "signs_consistent_with_ai_generation"
LABEL_INCONCLUSIVE = "inconclusive"
LABEL_NO_SIGNS = "no_signs_detected"

STATEMENTS = {
    LABEL_SIGNS: "Signs consistent with AI generation were detected. This is a screening result, not proof.",
    LABEL_INCONCLUSIVE: "The result is inconclusive. A person should review it before any action is taken.",
    LABEL_NO_SIGNS: "No signs of AI generation were detected. This does not prove the content is real.",
}

ACTIONS = {
    LABEL_SIGNS: "Hold the transaction and verify the person on a number already saved.",
    LABEL_INCONCLUSIVE: "Send for human review. No automatic decision.",
    LABEL_NO_SIGNS: "Proceed with normal care.",
}


@dataclass(frozen=True)
class Bands:
    low: float = 0.30
    high: float = 0.70

    def __post_init__(self):
        if not (0.0 <= self.low <= self.high <= 1.0):
            raise ValueError(f"invalid bands low={self.low} high={self.high}")

    def label(self, score: float) -> str:
        if score >= self.high:
            return LABEL_SIGNS
        if score < self.low:
            return LABEL_NO_SIGNS
        return LABEL_INCONCLUSIVE


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_pkt_iso() -> str:
    return datetime.now(PKT).isoformat(timespec="seconds")


@dataclass
class Segment:
    start_s: float
    end_s: float
    score: float


@dataclass
class Result:
    modality: str
    score: float
    label: str
    statement: str
    sha256: str
    model_version: str
    timestamp: str
    duration_s: float | None = None
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.duration_s is None:
            d.pop("duration_s")
        if not self.segments and self.modality != "audio":
            d.pop("segments")
        # round for display; the evidence is the hash + model version, not float noise
        d["score"] = round(float(self.score), 4)
        for s in d.get("segments", []):
            s["score"] = round(float(s["score"]), 4)
            s["start_s"] = round(float(s["start_s"]), 2)
            s["end_s"] = round(float(s["end_s"]), 2)
        return d


def make_result(*, modality: str, score: float, bands: Bands, sha256: str, model_version: str,
                duration_s: float | None = None, segments: list[Segment] | None = None) -> Result:
    label = bands.label(score)
    return Result(modality=modality, score=float(score), label=label, statement=STATEMENTS[label],
                  sha256=sha256, model_version=model_version, timestamp=now_pkt_iso(),
                  duration_s=duration_s, segments=segments or [])
