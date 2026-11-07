"""MLflow registry, promotion gate and shadow comparison (Part B)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
MODEL_NAME = "eta-model"
EXPERIMENT = "swiftparcel-eta"
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
RUSH_HOURS = (7, 8, 9, 16, 17, 18, 19)
ALIASES = {"prod": "v1", "candidate": "v2"}


def _tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{REPO / 'mlflow.db'}"


def _setup():
    mlflow.set_tracking_uri(_tracking_uri())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(REPO / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.MlflowClient()


class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps an eta_data bundle {model, feature_columns, version}.
    predict() returns a DataFrame with columns eta_minutes (1 decimal) and model_version."""

    def load_context(self, context):
        import joblib
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.features]
        eta = np.round(np.asarray(self.model.predict(X), dtype=float), 1)
        return pd.DataFrame({"eta_minutes": eta, "model_version": [self.version] * len(eta)})


def _pinned_requirements():
    pkgs = ["mlflow", "scikit-learn", "pandas", "numpy", "joblib", "cloudpickle"]
    return [f"{p}=={_pkg_version(p)}" for p in pkgs]


def _registry_table(client) -> pd.DataFrame:
    rows = []
    for found in client.search_model_versions(f"name='{MODEL_NAME}'"):
        mv = client.get_model_version(MODEL_NAME, found.version)    # search() omits aliases
        rows.append({"registry_version": int(mv.version),
                     "aliases": ",".join(sorted(mv.aliases)) or "-",
                     "bundle_version": mv.tags.get("bundle_version", "?"),
                     "run_id": mv.run_id[:8]})
    return pd.DataFrame(rows).sort_values("registry_version").reset_index(drop=True)


def register(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Log v1 and v2 as pyfunc models (signature, input example, pinned pip requirements),
    register them as `eta-model` and point the aliases prod -> v1, candidate -> v2."""
    import joblib
    from mlflow.models import infer_signature

    data_dir = Path(data_dir)
    client = _setup()
    fresh = pd.read_csv(data_dir / "eta_fresh.csv")
    example = fresh[FEATURES].head(3)
    for alias, ver in ALIASES.items():
        bundle_path = data_dir / f"eta_{ver}.joblib"
        bundle = joblib.load(bundle_path)
        out = pd.DataFrame({"eta_minutes": np.round(bundle["model"].predict(example), 1),
                            "model_version": ver})
        signature = infer_signature(example, out)
        mae = float(np.mean(np.abs(bundle["model"].predict(fresh[FEATURES]) - fresh.eta_minutes)))
        with mlflow.start_run(run_name=f"eta-{ver}"):
            mlflow.log_params({"bundle_version": ver, "estimator": type(bundle["model"]).__name__})
            mlflow.log_metric("fresh_mae", mae)
            info = mlflow.pyfunc.log_model(
                name="eta_pyfunc",
                python_model=EtaPyfunc(),
                artifacts={"bundle": str(bundle_path)},
                code_paths=[__file__],
                signature=signature,
                input_example=example,
                pip_requirements=_pinned_requirements(),
                registered_model_name=MODEL_NAME,
            )
        mv = str(info.registered_model_version)
        client.set_model_version_tag(MODEL_NAME, mv, "bundle_version", ver)
        client.set_registered_model_alias(MODEL_NAME, alias, mv)
        print(f"registered {MODEL_NAME} version {mv} (bundle {ver}, fresh MAE {mae:.2f}) -> @{alias}")
    table = _registry_table(client)
    print(table.to_string(index=False))
    return table


_EPS = 1e-9   # tolerance so that a value exactly on a threshold is treated as "on" it


def decide(prod: dict, cand: dict, min_rel_gain: float = 0.03, max_p95_ms: float = 10.0,
           max_slice_regression: float = 0.05) -> dict:
    """Pure promotion decision. prod / cand: {"mae", "mae_rush", "mae_rain", "p95_ms"}.

    Promote only if ALL hold:
      * overall MAE gain  (prod.mae - cand.mae) / prod.mae  >= min_rel_gain
      * cand.p95_ms <= max_p95_ms
      * each slice (rush, rain): cand <= prod * (1 + max_slice_regression)
        i.e. the slice MAE may not get worse by more than max_slice_regression (relative).
    Boundaries are inclusive (a value exactly on the threshold passes).
    No I/O, no randomness, inputs are not mutated.
    """
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"] if prod["mae"] > 0 else 0.0

    def slice_change(key):
        return (cand[key] - prod[key]) / prod[key] if prod[key] > 0 else (0.0 if cand[key] <= 0 else float("inf"))

    rush_change, rain_change = slice_change("mae_rush"), slice_change("mae_rain")
    criteria = {
        "mae_gain": rel_gain >= min_rel_gain - _EPS,
        "latency_p95": cand["p95_ms"] <= max_p95_ms + _EPS,
        "rush_slice": rush_change <= max_slice_regression + _EPS,
        "rain_slice": rain_change <= max_slice_regression + _EPS,
    }
    return {
        "criteria": criteria,
        "promote": all(criteria.values()),
        "details": {
            "rel_mae_gain": round(rel_gain, 4), "min_rel_gain": min_rel_gain,
            "cand_p95_ms": cand["p95_ms"], "max_p95_ms": max_p95_ms,
            "rush_rel_change": round(rush_change, 4), "rain_rel_change": round(rain_change, 4),
            "max_slice_regression": max_slice_regression,
        },
    }


def _evaluate(model, df: pd.DataFrame, n_latency: int = 200) -> dict:
    X, y = df[FEATURES], df["eta_minutes"].to_numpy()
    err = np.abs(model.predict(X)["eta_minutes"].to_numpy() - y)
    rush = df["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (df["rain"] == 1).to_numpy()
    rows = [X.iloc[[i]] for i in range(n_latency)]       # pre-sliced: time only the predict call
    for r in rows[:10]:
        model.predict(r)
    lat = []
    for r in rows:
        t0 = time.perf_counter()
        model.predict(r)
        lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": round(float(err.mean()), 4), "mae_rush": round(float(err[rush].mean()), 4),
            "mae_rain": round(float(err[rain].mean()), 4),
            "p95_ms": round(float(np.percentile(lat, 95)), 3),
            "n_rows": int(len(df)), "n_rush": int(rush.sum()), "n_rain": int(rain.sum())}


def promotion_gate(**thresholds) -> dict:
    """Load @prod and @candidate from the registry, evaluate both on FRESH data
    (eta_data.make_data(2000, seed=99)), measure single-row p95 over 200 predictions, decide."""
    sys.path.insert(0, str(REPO))
    from eta_data import make_data

    _setup()
    fresh = make_data(2000, seed=99)
    metrics = {}
    for alias in ("prod", "candidate"):
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
        metrics[alias] = _evaluate(model, fresh)
        metrics[alias]["model_version"] = str(model.predict(fresh[FEATURES].head(1))["model_version"].iloc[0])
    decision = decide(metrics["prod"], metrics["candidate"], **thresholds)
    return {"thresholds": thresholds or "defaults", "prod": metrics["prod"],
            "candidate": metrics["candidate"], **decision}


def shadow(prod_url: str, cand_url: str, csv: Path | str = DATA_DIR / "eta_fresh.csv", n: int = 200) -> dict:
    import requests

    rows = json.loads(pd.read_csv(csv)[FEATURES].head(n).to_json(orient="records"))
    sessions = {"prod": requests.Session(), "candidate": requests.Session()}
    urls = {"prod": prod_url, "candidate": cand_url}
    preds = {"prod": [], "candidate": []}
    lat = {"prod": [], "candidate": []}
    versions = {"prod": set(), "candidate": set()}
    for i, row in enumerate(rows):
        body = {"dataframe_records": [row]}
        order = ("prod", "candidate") if i % 2 == 0 else ("candidate", "prod")
        for arm in order:
            t0 = time.perf_counter()
            r = sessions[arm].post(urls[arm], json=body, timeout=10)
            lat[arm].append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            out = r.json()["predictions"][0]
            preds[arm].append(out["eta_minutes"])
            versions[arm].add(out["model_version"])
    diff = np.abs(np.array(preds["prod"]) - np.array(preds["candidate"]))
    return {
        "n_requests_per_server": len(rows),
        "served_versions": {k: sorted(v) for k, v in versions.items()},
        "mean_abs_diff_min": round(float(diff.mean()), 3),
        "median_abs_diff_min": round(float(np.median(diff)), 3),
        "max_abs_diff_min": round(float(diff.max()), 3),
        "pct_diff_gt_10min": round(100.0 * float((diff > 10).mean()), 2),
        "p50_ms": {k: round(float(np.percentile(v, 50)), 2) for k, v in lat.items()},
        "p95_ms": {k: round(float(np.percentile(v, 95)), 2) for k, v in lat.items()},
        "mean_eta_min": {k: round(float(np.mean(v)), 2) for k, v in preds.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    sub.add_parser("table")
    g = sub.add_parser("gate")
    g.add_argument("--min-rel-gain", type=float)
    g.add_argument("--max-p95-ms", type=float)
    g.add_argument("--max-slice-regression", type=float)
    s = sub.add_parser("shadow")
    s.add_argument("--prod-url", default="http://127.0.0.1:5101/invocations")
    s.add_argument("--cand-url", default="http://127.0.0.1:5102/invocations")
    s.add_argument("--n", type=int, default=200)
    a = ap.parse_args()

    if a.cmd == "register":
        register()
    elif a.cmd == "table":
        print(_registry_table(_setup()).to_string(index=False))
    elif a.cmd == "gate":
        th = {k: v for k, v in {"min_rel_gain": a.min_rel_gain, "max_p95_ms": a.max_p95_ms,
                                "max_slice_regression": a.max_slice_regression}.items() if v is not None}
        print(json.dumps(promotion_gate(**th), indent=2))
    elif a.cmd == "shadow":
        print(json.dumps(shadow(a.prod_url, a.cand_url, n=a.n), indent=2))


if __name__ == "__main__":
    main()
