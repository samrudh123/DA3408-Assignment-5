"""Deploy eta_ray on a 2-CPU Ray and verify the sticky canary (Part C2)."""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import ray  # noqa: E402
from ray import serve  # noqa: E402

from eta_ray import CANDIDATE_AUTOSCALING, CPU_PER_REPLICA, FEATURES, build  # noqa: E402

APP = "eta"
N_CUSTOMERS, WEIGHT, TOL = 1000, 0.2, 0.04


def banner(t):
    print(f"\n=== {t} " + "=" * max(0, 70 - len(t)), flush=True)


class Client:
    def __init__(self, url, rows):
        self.url, self.rows = url, rows
        self._local = __import__("threading").local()

    def _session(self):
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def call(self, cid, i=0, beta=False):
        headers = {"X-Beta": "1"} if beta else {}
        body = {"customer_id": cid, "instances": [self.rows[i % len(self.rows)]]}
        for attempt in range(5):
            try:
                r = self._session().post(self.url, json=body, headers=headers, timeout=30)
                if r.status_code == 200:
                    return r.json()
            except requests.RequestException:
                pass
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"request for {cid} failed: {r.status_code} {r.text[:200]}")

    def arms(self, ids, beta=False, workers=8):
        with cf.ThreadPoolExecutor(workers) as ex:
            outs = list(ex.map(lambda p: self.call(p[1], p[0], beta), enumerate(ids)))
        return {cid: o for cid, o in zip(ids, outs)}


def deploy(weight, **kw):
    t0 = time.time()
    serve.run(build(weight=weight, **kw), name=APP, route_prefix="/",
              logging_config={"log_level": "WARNING", "enable_access_log": False})
    print(f"deployed build(weight={weight}{', ' + str(kw) if kw else ''}) in {time.time() - t0:.1f}s")


def show_status():
    st = serve.status().applications[APP]
    for name, d in st.deployments.items():
        print(f"  {name:13s} status={d.status.value if hasattr(d.status, 'value') else d.status} "
              f"replicas={dict(d.replica_states)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--autoscale-demo", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/v1/models/eta:predict"
    rows = json.loads(pd.read_csv(REPO / "data" / "eta_fresh.csv")[FEATURES].head(200).to_json(orient="records"))
    client = Client(url, rows)
    ids = [f"cust-{i:05d}" for i in range(N_CUSTOMERS)]

    ray.init(num_cpus=2, include_dashboard=False, logging_level="ERROR", log_to_driver=False,
             runtime_env={"env_vars": {"PYTHONPATH": str(HERE)}})
    serve.start(http_options={"host": "127.0.0.1", "port": a.port})
    try:
        banner("Setup")
        print("ray cluster resources:", {k: v for k, v in ray.cluster_resources().items() if k == "CPU"})
        print(f"CPU reservation: router 1x{CPU_PER_REPLICA} + prod 2x{CPU_PER_REPLICA} + candidate "
              f"<= {CANDIDATE_AUTOSCALING['max_replicas']}x{CPU_PER_REPLICA} = "
              f"{CPU_PER_REPLICA * (1 + 2 + CANDIDATE_AUTOSCALING['max_replicas']):.2f} CPU (<= 2)")
        print("candidate autoscaling_config:", CANDIDATE_AUTOSCALING)
        deploy(WEIGHT)
        show_status()
        print("available CPU after deploy:", ray.available_resources().get("CPU"))

        banner(f"(a) share of {N_CUSTOMERS} customers on the candidate, weight={WEIGHT}")
        first = client.arms(ids)
        arm1 = {c: o["arm"] for c, o in first.items()}
        share = sum(v == "v2" for v in arm1.values()) / N_CUSTOMERS
        consistent = all(o["model_version"] == o["arm"] for o in first.values())
        print(f"arms: {dict(collections.Counter(arm1.values()))}  share_v2={share:.3f}  "
              f"allowed=[{WEIGHT - TOL:.2f}, {WEIGHT + TOL:.2f}]")
        print("model replicas that answered:", dict(collections.Counter(o["served_by"] for o in first.values())))
        assert abs(share - WEIGHT) <= TOL, f"share {share} outside {WEIGHT}+-{TOL}"
        assert consistent, "model_version does not match arm"
        print("PASS (a)")

        banner("(b) 200 customers, second call -> same arm")
        sample = ids[:200]
        second = client.arms(sample)
        changed = [c for c in sample if second[c]["arm"] != arm1[c]]
        print(f"200 customers re-queried: {len(changed)} changed arm; "
              f"arms on 2nd call: {dict(collections.Counter(second[c]['arm'] for c in sample))}")
        assert not changed, f"arm changed for {changed[:5]}"
        print("PASS (b)")

        banner("(c) delete + redeploy the identical app, then re-query")
        old_router = first[ids[0]]["router"]
        serve.delete(APP)
        print("application deleted; replicas gone:", APP not in serve.status().applications)
        deploy(WEIGHT)
        after = client.arms(ids)
        new_routers = {o["router"] for o in after.values()}
        changed = [c for c in ids if after[c]["arm"] != arm1[c]]
        print(f"router before: {old_router}  router(s) after: {sorted(new_routers)}")
        print(f"{N_CUSTOMERS} customers after redeploy: {len(changed)} changed arm")
        assert old_router not in new_routers, "expected fresh replicas after redeploy"
        assert not changed, f"arm changed after redeploy for {changed[:5]}"
        print("PASS (c)")

        banner("(d) raise weight 0.2 -> 0.5 (in-place update)")
        deploy(0.5)
        raised = client.arms(ids)
        arm2 = {c: o["arm"] for c, o in raised.items()}
        back = [c for c in ids if arm1[c] == "v2" and arm2[c] == "v1"]
        moved = [c for c in ids if arm1[c] == "v1" and arm2[c] == "v2"]
        share2 = sum(v == "v2" for v in arm2.values()) / N_CUSTOMERS
        print(f"share_v2: {share:.3f} -> {share2:.3f}   v1->v2: {len(moved)}   v2->v1: {len(back)}")
        print("transition matrix:", dict(collections.Counter((arm1[c], arm2[c]) for c in ids)))
        assert not back, f"{len(back)} candidate customers moved back to prod"
        assert abs(share2 - 0.5) <= TOL, f"share {share2} outside 0.5+-{TOL}"
        print("PASS (d)")

        banner("(e) X-Beta: 1 forces the candidate (50 requests from prod-arm customers)")
        prod_customers = [c for c in ids if arm2[c] == "v1"][:50]
        forced = client.arms(prod_customers, beta=True)
        control = client.arms(prod_customers, beta=False)
        n_forced = sum(o["arm"] == "v2" and o["model_version"] == "v2" for o in forced.values())
        n_control = sum(o["arm"] == "v1" for o in control.values())
        print(f"with X-Beta: 1 -> {n_forced}/50 on v2;  same customers without header -> {n_control}/50 on v1")
        assert len(prod_customers) == 50 and n_forced == 50 and n_control == 50
        print("PASS (e)")

        if a.autoscale_demo:
            banner("(f, informational) candidate autoscaling under load, extra_work_ms=20")
            deploy(0.2, extra_work_ms=20.0)
            stop = time.time() + 40
            def hammer(k):
                n = 0
                while time.time() < stop:
                    client.call(f"load-{k}", n, beta=True); n += 1
                return n
            with cf.ThreadPoolExecutor(8) as ex:
                futs = [ex.submit(hammer, k) for k in range(8)]
                for t in range(4):
                    time.sleep(10)
                    print(f"t={10 * (t + 1)}s", end=""); show_status()
                total = sum(f.result() for f in futs)
            print(f"{total} requests sent with X-Beta: 1 at concurrency 8")

        banner("ALL CHECKS PASSED")
    finally:
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
