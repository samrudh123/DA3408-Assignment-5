# DA3408 Assignment 5 — SwiftParcel ETA service (Module 4)

Serving a delivery-time (ETA) regression model four ways: FastAPI REST service (Part A),
MLflow registry + promotion gate + shadow test (Part B), Ray Serve sticky canary (Part C) and a
release-gate smoke test (Part D). All answers, tables and the machine description are in
[Report.pdf](Report.pdf). Use of AI assistance is described in
[AI_DISCLOSURE.md](AI_DISCLOSURE.md).

```
Report.pdf  AI_DISCLOSURE.md
eta_data.py  load_test.py  requirements.txt          # starter files (given)
partA/  eta_app.py  test_eta_app.py  serve.py  loadtest_*.json
partB/  eta_mlflow.py  test_gate.py  gate_output.txt  shadow_output.txt
partC/  eta_ray.py  verify_ray.py  verify_output.txt
partD/  smoke_eta.py  smoke_output.txt
```

## Setup (run every command from the repository root)

    python -m venv .venv && source .venv/bin/activate        # Python 3.10+ (tested on 3.12)
    pip install -r requirements.txt
    python eta_data.py            # writes data/eta_train.csv, data/eta_fresh.csv, data/eta_v1.joblib, data/eta_v2.joblib
    python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

## Part A — REST service

Endpoints: `POST /v1/models/eta:predict` with `{"instances": [{7 features}, ...]}` →
`{"predictions", "model_version", "request_id"}`; `GET /healthz`; `GET /metrics` (Prometheus text).

    pytest -q partA/test_eta_app.py
    uvicorn --app-dir partA eta_app:app --port 8000                       # v1 (default ETA_MODEL=data/eta_v1.joblib)
    ETA_MODEL=data/eta_v2.joblib uvicorn --app-dir partA eta_app:app --port 8000   # v2

    # A3 load test (server above running, v1)
    python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
           --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_results.json
    python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv \
           --concurrency 1 --duration 4 --batch 100 --out partA/loadtest_batch100.json

    # A3 capacity change: 2 worker processes (see Report.pdf for why not plain `uvicorn --workers 2`)
    python partA/serve.py --workers 2 --port 8000

## Part B — MLflow

    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    pytest -q partB/test_gate.py
    python partB/eta_mlflow.py register                      # eta-model v1 @prod, v2 @candidate
    python partB/eta_mlflow.py gate                          | tee    partB/gate_output.txt
    python partB/eta_mlflow.py gate --min-rel-gain 0.60      | tee -a partB/gate_output.txt

    mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local &
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local &
    python partB/eta_mlflow.py shadow                        | tee partB/shadow_output.txt

`register` is meant to run once on a fresh `mlflow.db`; running it again adds versions 3 and 4
and moves the aliases to them.

## Part C — Ray Serve sticky canary

`build(weight=0.1, extra_work_ms=0.0)` returns the Serve app. `POST /v1/models/eta:predict` takes
`{"customer_id": "...", "instances": [...]}` and returns the model output plus `"arm"`; the header
`X-Beta: 1` forces the candidate (v2).

    python partC/verify_ray.py                     | tee partC/verify_output.txt
    python partC/verify_ray.py --autoscale-demo    # also shows the candidate scaling out under load

`verify_ray.py` starts its own 2-CPU local Ray, serves on port 8000 and shuts everything down at
the end (port 8000 must be free).

## Part D — release gate

    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v2 --beta   # Ray: force v2

Exit code 0 = all checks pass, 1 = at least one failed (or the endpoint is unreachable).

Generated files (`data/`, `mlflow.db`, `mlartifacts/`) are not committed; `eta_data.py` and the
commands above regenerate them.
