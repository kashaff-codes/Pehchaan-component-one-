"""Send real files through the real API (FastAPI TestClient) and save one response for the report.

    python scripts/api_smoke.py <audio file> [<audio file> ...]
Writes results/api_example.json (first file's response) and prints every response.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from pehchaan.api.app import app  # noqa: E402

c = TestClient(app)
print(c.get("/health").json())
print(json.dumps(c.get("/v1/voice/model-info").json(), indent=2)[:800])
first = None
for f in sys.argv[1:]:
    p = Path(f)
    r = c.post("/v1/voice/check", files={"file": (p.name, p.read_bytes())})
    print(p.name, r.status_code, json.dumps(r.json(), indent=2))
    if first is None and r.status_code == 200:
        first = r.json()
bad = c.post("/v1/voice/check", files={"file": ("x.wav", b"not audio" * 50)})
print("garbage file ->", bad.status_code, bad.json())
if first:
    out = Path(__file__).resolve().parents[1] / "results" / "api_example.json"
    out.write_text(json.dumps(first, indent=2))
    print("wrote", out)
