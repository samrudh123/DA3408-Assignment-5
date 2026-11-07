"""Ray Serve ETA service with a sticky customer-level canary (Part C)."""
import hashlib
import os
import time
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, Field, model_validator
from ray import serve

REPO = Path(__file__).resolve().parent.parent
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
CANARY_SALT = "swiftparcel/eta/canary-v2"     # fixed per experiment -> same buckets across restarts
CPU_PER_REPLICA = 0.25

CANDIDATE_AUTOSCALING = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,
    "upscale_delay_s": 10,
    "downscale_delay_s": 60,
    "look_back_period_s": 15,
}


def bucket(customer_id: str, salt: str = CANARY_SALT) -> float:
    """Stable, uniform value in [0, 1) for a customer id. Uses SHA-256 (not Python's hash(),
    which is salted per process), so every replica, restart and machine agrees."""
    digest = hashlib.sha256(f"{salt}:{customer_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0 ** 64


def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    """Candidate iff bucket < weight. Monotone in weight: raising the weight only moves
    customers prod -> candidate, never back."""
    return "v2" if beta or bucket(customer_id) < weight else "v1"


def _replica_name() -> str:
    try:
        rid = serve.get_replica_context().replica_id
        return f"{rid.deployment_id.name}#{rid.unique_id}"
    except Exception:
        return f"pid-{os.getpid()}"


@serve.deployment(ray_actor_options={"num_cpus": CPU_PER_REPLICA}, max_ongoing_requests=8)
class EtaModel:
    def __init__(self, bundle_path: str, extra_work_ms: float = 0.0):
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])
        self.extra_work_s = max(0.0, float(extra_work_ms)) / 1000.0
        self.name = _replica_name()

    async def predict(self, rows: List[dict]) -> dict:
        # CPU-bound and deliberately run on the replica's event loop: one request at a time per
        # replica, so ongoing-request counts reflect real load for the autoscaler.
        X = pd.DataFrame(rows, columns=self.features)
        preds = [round(float(v), 1) for v in self.model.predict(X)]
        if self.extra_work_s:
            end = time.perf_counter() + self.extra_work_s
            while time.perf_counter() < end:
                pass
        return {"predictions": preds, "model_version": self.version, "served_by": self.name}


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
            raise ValueError("infeasible delivery: distance_km > 150 and n_stops > 20")
        return self


class CanaryRequest(BaseModel):
    customer_id: str = Field(..., min_length=1, max_length=128)
    instances: List[Delivery] = Field(..., min_length=1, max_length=500)


api = FastAPI(title="SwiftParcel ETA (Ray Serve canary)")


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": CPU_PER_REPLICA})
@serve.ingress(api)
class Router:
    def __init__(self, prod, candidate):
        self.arms = {"v1": prod, "v2": candidate}
        self.weight = 0.0
        self.name = _replica_name()

    async def reconfigure(self, config: dict):
        """user_config hook: the canary weight is configuration, validated here, not code."""
        w = float(config.get("weight", 0.0))
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"weight must be in [0, 1], got {w}")
        self.weight = w

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: CanaryRequest, x_beta: Optional[str] = Header(default=None)):
        beta = (x_beta or "").strip() == "1"
        arm = choose_arm(req.customer_id, self.weight, beta)
        out = await self.arms[arm].predict.remote([i.model_dump() for i in req.instances])
        return {**out, "arm": arm, "customer_id": req.customer_id, "router": self.name}

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight, "router": self.name}


def build(weight: float = 0.1, extra_work_ms: float = 0.0, model_dir: str | None = None):
    """Return the Serve application. weight = share of *customers* routed to v2."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    d = Path(model_dir or os.environ.get("ETA_MODEL_DIR") or REPO / "data").resolve()
    prod = EtaModel.options(name="EtaProd", num_replicas=2).bind(str(d / "eta_v1.joblib"), extra_work_ms)
    cand = EtaModel.options(name="EtaCandidate", autoscaling_config=CANDIDATE_AUTOSCALING).bind(
        str(d / "eta_v2.joblib"), extra_work_ms)
    return Router.options(user_config={"weight": float(weight)}).bind(prod, cand)
