"""Tests for partA/eta_app.py."""
import re
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eta_app  # noqa: E402

URL = "/v1/models/eta:predict"

BASE = {"distance_km": 12.5, "n_stops": 4, "hour": 14, "weekday": 2,
        "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}


def row(**overrides):
    return {**BASE, **overrides}


@pytest.fixture()
def client():
    return TestClient(eta_app.app, raise_server_exceptions=False)


def expected(rows):
    X = pd.DataFrame(rows)[eta_app.FEATURE_COLUMNS]
    return [round(float(v), 1) for v in eta_app.model.predict(X)]


def assert_validation_error(r):
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert isinstance(body["details"], list) and body["details"]
    for d in body["details"]:
        assert set(d) >= {"field", "msg"}
    assert body["request_id"] == r.headers["X-Request-ID"]
    return body


def test_valid_single_request(client):
    r = client.post(URL, json={"instances": [BASE]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert body["predictions"] == expected([BASE])
    p = body["predictions"][0]
    assert isinstance(p, float) and p == round(p, 1) and p > 0
    assert body["request_id"] == r.headers["X-Request-ID"]


def test_batch_order_preserved(client):
    rows = [row(distance_km=d, n_stops=s) for d, s in [(150, 3), (1, 1), (60, 12), (5, 2), (100, 20)]]
    r = client.post(URL, json={"instances": rows})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert preds == expected(rows)
    singles = [client.post(URL, json={"instances": [x]}).json()["predictions"][0] for x in rows]
    assert preds == singles
    assert preds != sorted(preds)


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}
    assert r.headers.get("X-Request-ID")


@pytest.mark.parametrize("field,value", [
    ("distance_km", 0.05), ("distance_km", 500.1), ("n_stops", 0), ("n_stops", 61),
    ("hour", 24), ("hour", -1), ("weekday", 7), ("traffic_index", 1.2), ("rain", 2),
    ("weight_kg", 0), ("weight_kg", 1000.5),
])
def test_out_of_range_rejected(client, field, value):
    body = assert_validation_error(client.post(URL, json={"instances": [row(**{field: value})]}))
    assert any(field in d["field"] for d in body["details"])


def test_missing_field_rejected(client):
    bad = dict(BASE)
    del bad["traffic_index"]
    body = assert_validation_error(client.post(URL, json={"instances": [bad]}))
    assert any("traffic_index" in d["field"] for d in body["details"])


def test_wrong_type_rejected(client):
    body = assert_validation_error(client.post(URL, json={"instances": [row(hour="noon")]}))
    assert any("hour" in d["field"] for d in body["details"])


def test_malformed_body_rejected(client):
    assert_validation_error(client.post(URL, json={"rows": [BASE]}))
    assert_validation_error(client.post(URL, content=b"{not json",
                                        headers={"content-type": "application/json"}))


def test_cross_field_rule_infeasible(client):
    r = client.post(URL, json={"instances": [BASE, row(distance_km=151, n_stops=21)]})
    body = assert_validation_error(r)
    assert "infeasible" in r.text
    assert any(d["field"].startswith("instances.1") for d in body["details"])
    ok = [row(distance_km=150, n_stops=21), row(distance_km=151, n_stops=20), row(distance_km=400, n_stops=5)]
    assert client.post(URL, json={"instances": ok}).status_code == 200


def test_batch_size_limits(client):
    assert_validation_error(client.post(URL, json={"instances": []}))
    r = client.post(URL, json={"instances": [BASE] * 500})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 500
    assert_validation_error(client.post(URL, json={"instances": [BASE] * 501}))


def test_request_id_echoed(client):
    rid = "client-supplied-123"
    r = client.post(URL, json={"instances": [BASE]}, headers={"X-Request-ID": rid})
    assert r.headers["X-Request-ID"] == rid and r.json()["request_id"] == rid


def test_request_id_generated_and_unique(client):
    r1 = client.post(URL, json={"instances": [BASE]})
    r2 = client.post(URL, json={"instances": [BASE]})
    ids = [r1.headers["X-Request-ID"], r2.headers["X-Request-ID"]]
    for rid, r in zip(ids, (r1, r2)):
        uuid.UUID(rid)
        assert r.json()["request_id"] == rid
    assert ids[0] != ids[1]


def test_request_id_on_error(client):
    r = client.post(URL, json={"instances": [row(hour=99)]}, headers={"X-Request-ID": "err-42"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-42" and r.json()["request_id"] == "err-42"
    r = client.post(URL, json={"instances": [row(hour=99)]})
    uuid.UUID(r.headers["X-Request-ID"])
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


def _counter(text, path, status):
    m = re.search(rf'eta_requests_total\{{path="{re.escape(path)}",status="{status}"\}} (\d+)', text)
    return int(m.group(1)) if m else 0


def test_metrics_output(client):
    before = client.get("/metrics").text
    client.post(URL, json={"instances": [BASE]})
    client.post(URL, json={"instances": [row(rain=5)]})
    client.get("/metrics")
    client.get("/metrics")
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert _counter(text, URL, 200) == _counter(before, URL, 200) + 1
    assert _counter(text, URL, 422) == _counter(before, URL, 422) + 1
    assert 'path="/metrics"' not in text
    assert "# TYPE eta_request_latency_seconds histogram" in text
    buckets = re.findall(r'eta_request_latency_seconds_bucket\{le="([^"]+)"\} (\d+)', text)
    assert len(buckets) >= 5 and buckets[-1][0] == "+Inf"
    counts = [int(c) for _, c in buckets]
    assert counts == sorted(counts)
    total = int(re.search(r"eta_request_latency_seconds_count (\d+)", text).group(1))
    assert counts[-1] == total
    assert re.search(r"eta_request_latency_seconds_sum [0-9.]+", text)


def test_generic_500_when_model_raises(client, monkeypatch):
    class Exploding:
        def predict(self, X):
            raise RuntimeError("SECRET-internal-detail /opt/model.joblib")

    monkeypatch.setattr(eta_app, "model", Exploding())
    r = client.post(URL, json={"instances": [BASE]}, headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "SECRET" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert r.json()["error"] == "internal_error"
    assert r.headers["X-Request-ID"] == "boom-1" and r.json()["request_id"] == "boom-1"
    assert _counter(client.get("/metrics").text, URL, 500) >= 1
