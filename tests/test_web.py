"""The web page and its assets are served by the API, and the page talks only to the API's own endpoints."""
from fastapi.testclient import TestClient

from pehchaan.api.app import app

c = TestClient(app)


def test_page_and_assets_served():
    r = c.get("/")
    assert r.status_code == 200 and "Pehchaan voice check" in r.text
    assert "screening result, not proof" in r.text
    for path in ("/static/app.css", "/static/app.js", "/static/tokens.css", "/static/base.css"):
        assert c.get(path).status_code == 200, path


def test_page_uses_api_endpoints():
    js = c.get("/static/app.js").text
    assert "/v1/voice/check" in js and "/v1/voice/model-info" in js
