"""API hardening: auth, lockout, rate limit, size caps, headers. Behaviour of the middleware only."""
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.security import SlidingWindow

KEY = "k" * 24


def make(tmp_path, **kw):
    d = tmp_path / "d"
    return create_app(db_path=d / "audit.db", evidence_dir=d / "ev", artifact_dir=d / "art",
                      private_key_path=tmp_path / "keys" / "k.pem", anchor_path=tmp_path / "anchor" / "a.json", **kw)


def test_requests_without_a_key_are_rejected_and_health_stays_public(tmp_path):
    with TestClient(make(tmp_path, api_key=KEY)) as c:
        assert c.get("/health").json()["auth"] == "required"
        r = c.get("/api/v1/evidence")
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
        assert c.get("/api/v1/evidence", headers={"X-API-Key": "wrong" * 5}).status_code == 401
        assert c.get("/api/v1/evidence", headers={"X-API-Key": KEY}).status_code == 200
        assert c.get("/api/v1/evidence", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
        h = {"X-API-Key": KEY}
        assert c.get("/docs").status_code == 401           # unauthenticated probes learn nothing
        assert c.get("/docs", headers=h).status_code == 404 and c.get("/openapi.json", headers=h).status_code == 404


def test_every_data_route_requires_the_key(tmp_path):
    with TestClient(make(tmp_path, api_key=KEY)) as c:
        for method, path in [("get", "/api/v1/evidence"), ("post", "/api/v1/evidence"),
                             ("get", "/api/v1/evidence/EVD-x/verify"), ("post", "/api/v1/evidence/EVD-x/analyze"),
                             ("get", "/api/v1/evidence/EVD-x/findings"), ("post", "/api/v1/correlations"),
                             ("get", "/api/v1/correlations/COR-x"), ("get", "/api/v1/audit/verify")]:
            assert getattr(c, method)(path).status_code == 401, path


def test_repeated_bad_keys_lock_the_client_out_even_for_the_right_key(tmp_path):
    with TestClient(make(tmp_path, api_key=KEY)) as c:
        for _ in range(10):
            assert c.get("/api/v1/evidence", headers={"X-API-Key": "bad" * 8}).status_code == 401
        r = c.get("/api/v1/evidence", headers={"X-API-Key": KEY})
        assert r.status_code == 429 and r.headers["retry-after"] == "60"


def test_rate_limit_applies_after_authentication(tmp_path):
    with TestClient(make(tmp_path, api_key=KEY, rate_limit_per_min=5)) as c:
        codes = [c.get("/api/v1/evidence", headers={"X-API-Key": KEY}).status_code for _ in range(7)]
        assert codes[:5] == [200] * 5 and codes[5:] == [429, 429]
        assert c.get("/health").status_code == 200       # health is not limited


def test_security_headers_and_cors_headers_on_errors(tmp_path):
    with TestClient(make(tmp_path, api_key=KEY)) as c:
        r = c.get("/api/v1/evidence", headers={"Origin": "http://localhost:5173"})
        assert r.status_code == 401
        assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
        assert "default-src 'none'" in r.headers["content-security-policy"]
        pre = c.options("/api/v1/evidence", headers={"Origin": "http://localhost:5173",
                                                     "Access-Control-Request-Method": "POST",
                                                     "Access-Control-Request-Headers": "x-api-key"})
        assert pre.status_code == 200 and "x-api-key" in pre.headers["access-control-allow-headers"].lower()


def test_oversized_bodies_are_refused_before_processing(tmp_path):
    with TestClient(make(tmp_path, api_key=KEY, max_upload_bytes=1000)) as c:
        h = {"X-API-Key": KEY}
        assert c.post("/api/v1/evidence", headers={**h, "Content-Length": "999999"}, content=b"x").status_code in (400, 413)
        big = c.post("/api/v1/correlations", headers={**h, "Content-Type": "application/json"}, content=b" " * 1_100_000)
        assert big.status_code == 413


def test_short_keys_are_refused_and_no_key_means_open_local_mode(tmp_path):
    with pytest.raises(ValueError, match="at least 16"):
        make(tmp_path, api_key="short")
    with TestClient(make(tmp_path)) as c:
        assert c.get("/health").json()["auth"] == "disabled" and c.get("/api/v1/evidence").status_code == 200


def test_sliding_window_expires():
    t = [0.0]
    w = SlidingWindow(2, 10, clock=lambda: t[0])
    assert w.allow("a") and w.allow("a") and not w.allow("a")
    t[0] = 11
    assert w.allow("a")
