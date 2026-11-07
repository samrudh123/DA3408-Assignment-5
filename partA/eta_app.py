"""SwiftParcel ETA REST service (Part A)."""
from __future__ import annotations

import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_MODEL_PATH = "data/eta_v1.joblib"


def _resolve_model_path(raw: str) -> Path:
    """Resolve ETA_MODEL relative to the CWD first, then relative to the repository root
    (the parent of partA/), so the app works whether it is started from the repo root or
    from inside partA/."""
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / p if (repo_root / p).exists() else p


MODEL_PATH = _resolve_model_path(os.environ.get("ETA_MODEL", DEFAULT_MODEL_PATH))
_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]
FEATURE_COLUMNS: List[str] = list(_bundle["feature_columns"])
MODEL_VERSION: str = str(_bundle["version"])

MAX_BATCH = 500
PREDICT_PATH = "/v1/models/eta:predict"


class Delivery(BaseModel):
    distance_km: float = Field(..., ge=0.1, le=500)
    n_stops: int = Field(..., ge=1, le=60)
    hour: int = Field(..., ge=0, le=23)
    weekday: int = Field(..., ge=0, le=6)
    traffic_index: float = Field(..., ge=0, le=1)
    rain: int = Field(..., ge=0, le=1)
    weight_kg: float = Field(..., gt=0, le=1000)

    @model_validator(mode="after")
    def _feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError(
                f"infeasible delivery: distance_km={self.distance_km} > 150 together with "
                f"n_stops={self.n_stops} > 20"
            )
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    instances: List[Delivery] = Field(..., min_length=1, max_length=MAX_BATCH)


LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 2.5)


class Metrics:
    def __init__(self, buckets=LATENCY_BUCKETS):
        self._lock = threading.Lock()
        self.buckets = tuple(buckets)
        self.reset()

    def reset(self):
        with self._lock:
            self.requests = {}
            self.bucket_counts = [0] * len(self.buckets)
            self.overflow = 0
            self.lat_sum = 0.0
            self.lat_count = 0

    def observe(self, path: str, status: int, seconds: float):
        with self._lock:
            key = (path, str(status))
            self.requests[key] = self.requests.get(key, 0) + 1
            self.lat_sum += seconds
            self.lat_count += 1
            for i, le in enumerate(self.buckets):
                if seconds <= le:
                    self.bucket_counts[i] += 1
                    break
            else:
                self.overflow += 1

    def render(self) -> str:
        with self._lock:
            out = [
                "# HELP eta_requests_total Total HTTP requests handled, by path and status.",
                "# TYPE eta_requests_total counter",
            ]
            for (path, status), n in sorted(self.requests.items()):
                out.append(f'eta_requests_total{{path="{path}",status="{status}"}} {n}')
            out += [
                "# HELP eta_request_latency_seconds Request latency in seconds.",
                "# TYPE eta_request_latency_seconds histogram",
            ]
            cum = 0
            for le, n in zip(self.buckets, self.bucket_counts):
                cum += n
                out.append(f'eta_request_latency_seconds_bucket{{le="{le}"}} {cum}')
            out.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {self.lat_count}')
            out.append(f"eta_request_latency_seconds_sum {self.lat_sum:.6f}")
            out.append(f"eta_request_latency_seconds_count {self.lat_count}")
            return "\n".join(out) + "\n"


METRICS = Metrics()

app = FastAPI(title="SwiftParcel ETA service", version=MODEL_VERSION)


def _error(status: int, request_id: str, body: dict) -> JSONResponse:
    return JSONResponse(status_code=status, content={**body, "request_id": request_id})


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        response = _error(500, rid, {"error": "internal_error"})
    elapsed = time.perf_counter() - t0
    response.headers["X-Request-ID"] = rid
    if request.url.path != "/metrics":
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "unmatched"
        METRICS.observe(path, response.status_code, elapsed)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        loc = [str(x) for x in e.get("loc", ()) if x != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": e.get("msg", "invalid value")})
    rid = getattr(request.state, "request_id", None) or str(uuid.uuid4())
    return _error(422, rid, {"error": "validation_failed", "details": details})


@app.post(PREDICT_PATH)
def predict(req: PredictRequest, request: Request):
    rid = request.state.request_id
    X = pd.DataFrame([inst.model_dump() for inst in req.instances], columns=FEATURE_COLUMNS)
    try:
        raw = model.predict(X)
        preds = [round(float(v), 1) for v in raw]
        if len(preds) != len(req.instances) or not all(math.isfinite(v) for v in preds):
            raise ValueError("model returned an unexpected output")
    except Exception:
        # Generic message only -- stack traces and model internals stay in the server logs.
        return _error(500, rid, {"error": "internal_error", "message": "prediction failed"})
    return {"predictions": preds, "model_version": MODEL_VERSION, "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(METRICS.render(), media_type="text/plain; version=0.0.4")
