"""Release-gate smoke test for the ETA service (Part D)."""
import argparse
import math
import sys
import time
from urllib.parse import urlsplit, urlunsplit

import requests

BASE = {"distance_km": 20.0, "n_stops": 5, "hour": 14, "weekday": 2,
        "traffic_index": 0.5, "rain": 0, "weight_kg": 10.0}
MAX_PLAUSIBLE_MIN = 24 * 60


class Smoke:
    def __init__(self, a):
        self.a, self.s = a, requests.Session()
        if a.beta:
            self.s.headers["X-Beta"] = "1"
        self.results = []

    def post(self, instances):
        return self.s.post(self.a.url, json={"customer_id": self.a.customer_id, "instances": instances},
                           timeout=self.a.timeout)

    def predict(self, instances):
        r = self.post(instances)
        if r.status_code != 200:
            raise AssertionError(f"HTTP {r.status_code}: {r.text[:120]}")
        body = r.json()
        preds = body.get("predictions")
        if not isinstance(preds, list) or len(preds) != len(instances):
            raise AssertionError(f"bad predictions field: {str(preds)[:120]}")
        return preds, body

    def check(self, name, fn):
        try:
            ok, info = fn()
        except Exception as e:
            ok, info = False, f"{type(e).__name__}: {e}"
        self.results.append((name, ok, info))
        print(f"[{'PASS' if ok else 'FAIL'}] {name:15s} {info}", flush=True)

    def health(self):
        p = urlsplit(self.a.url)
        r = self.s.get(urlunsplit((p.scheme, p.netloc, "/healthz", "", "")), timeout=self.a.timeout)
        return r.status_code == 200 and r.json().get("status") == "ok", f"HTTP {r.status_code} {r.text[:80]}"

    def contract(self):
        preds, _ = self.predict([BASE])
        p = preds[0]
        ok = isinstance(p, (int, float)) and math.isfinite(p) and 0 < p < MAX_PLAUSIBLE_MIN
        return ok, f"eta={p} min"

    def version(self):
        _, body = self.predict([BASE])
        got = body.get("model_version")
        return got == self.a.expect_version, f"model_version={got!r} expected={self.a.expect_version!r}"

    def batch_order(self):
        rows = [{**BASE, "distance_km": d, "n_stops": s} for d, s in [(80, 3), (2, 1), (40, 12), (10, 2), (120, 8)]]
        batch, _ = self.predict(rows)
        singles = [self.predict([r])[0][0] for r in rows]
        return batch == singles, f"batch={batch}"

    def _monotone(self, field, values):
        preds, _ = self.predict([{**BASE, field: v} for v in values])
        drops = [(values[i], values[i + 1]) for i in range(len(preds) - 1)
                 if preds[i + 1] < preds[i] - self.a.tolerance]
        return not drops, f"{field}={values} -> {preds}" + (f" DECREASES at {drops}" if drops else "")

    def invalid_rejected(self):
        bad = {"hour=25": [{**BASE, "hour": 25}],
               "infeasible": [{**BASE, "distance_km": 200, "n_stops": 25}],
               "missing field": [{k: v for k, v in BASE.items() if k != "rain"}]}
        codes = {k: self.post(v).status_code for k, v in bad.items()}
        return all(c == 422 for c in codes.values()), f"status codes {codes}"

    def latency(self):
        lat = []
        for i in range(self.a.n_latency + 5):
            row = {**BASE, "distance_km": 5 + (i % 50) * 2.0}
            t0 = time.perf_counter()
            self.predict([row])
            if i >= 5:
                lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        return p95 <= self.a.max_p95_ms, f"p95={p95:.1f} ms over {len(lat)} requests (limit {self.a.max_p95_ms} ms)"

    def run(self):
        self.check("health", self.health)
        self.check("contract", self.contract)
        self.check("version", self.version)
        self.check("batch-order", self.batch_order)
        self.check("sanity-dist", lambda: self._monotone("distance_km", [5, 10, 20, 40, 80, 120]))
        self.check("sanity-traffic", lambda: self._monotone("traffic_index", [0.0, 0.25, 0.5, 0.75, 1.0]))
        self.check("sanity-stops", lambda: self._monotone("n_stops", [1, 3, 5, 10, 20]))
        self.check("reject-422", self.invalid_rejected)
        self.check("latency", self.latency)
        failed = [n for n, ok, _ in self.results if not ok]
        print(f"\nRESULT: {'PASS' if not failed else 'FAIL'} "
              f"({len(self.results) - len(failed)}/{len(self.results)} checks passed)"
              + (f" failed: {failed}" if failed else ""))
        return 0 if not failed else 1


def main():
    ap = argparse.ArgumentParser(description="Smoke test / release gate for the ETA service")
    ap.add_argument("--url", required=True, help="full predict URL, e.g. http://127.0.0.1:8000/v1/models/eta:predict")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--n-latency", type=int, default=50)
    ap.add_argument("--tolerance", type=float, default=0.0, help="allowed ETA decrease (min) in sanity checks")
    ap.add_argument("--customer-id", default="smoke-test")
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1 (Ray canary: force the candidate)")
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    try:
        requests.get(a.url, timeout=a.timeout)
    except requests.RequestException as e:
        print(f"[FAIL] endpoint unreachable: {e}")
        sys.exit(1)
    sys.exit(Smoke(a).run())


if __name__ == "__main__":
    main()
