# AI Disclosure

**Tool used:** Claude Code, run in my own terminal on my laptop.

## What I used AI help for

- **Understanding and writing the FastAPI code.** This covers the Part A service (`partA/eta_app.py`: request
  validation with pydantic, the cross-field rule, the request-id middleware, the custom 422 handler, the
  Prometheus `/metrics` endpoint, the generic 500), its test suite (`partA/test_eta_app.py`, written with
  FastAPI's `TestClient`) and the FastAPI ingress router used inside Ray Serve in Part C (`partC/eta_ray.py`).
- **The rest of the code and the report.** The assistant also helped write the MLflow scripts (Part B), the
  Ray Serve scripts (Part C), the smoke test (Part D), the launcher `partA/serve.py`, and the first draft of
  `Report.pdf`. It also helped diagnose the ~40 ms TCP_NODELAY latency problem described in A3.

## How the results were produced and checked

- Every number in the report comes from commands run on my own machine (described in `Report.pdf`). None of
  them are estimated or copied from anywhere else.
- I then ran all the commands myself to test the results of every app, following `README.md`: data
  generation, both pytest suites, the FastAPI server with the load generator, MLflow register/gate/shadow,
  the Ray Serve verification script and the smoke test.

## Responsibility

I have read and understood all of the submitted code and the report, and I take responsibility for them.
Ideas reused from the Module 4 lecture notebooks are cited in the *Sources* section of the report.
