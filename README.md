> **Note:** This repository is a short, self-contained example of the kind of work I do in the
> private repositories of the companies I have worked for. It is not production code and it
> contains no proprietary code, data or models. Paths, datasets and endpoints are placeholders:
> point them to your own data before running anything.

# ray-serve-mlops-platform

A small but complete **model-serving platform**: any model registered in **MLflow** is served by
**Ray Serve**, every inference is **tracked in Postgres**, and the whole thing is **monitored with
Prometheus and Grafana** behind a **Traefik** reverse proxy. One `docker compose up`.

```mermaid
flowchart LR
    C[client] -->|api.localhost| T[Traefik]
    T --> G[Gateway<br/>FastAPI ingress]
    subgraph Ray Serve
        G -->|handle| M[ModelServer<br/>autoscaling, dynamic batching]
        G -.->|fire & forget| K[InferenceTracker<br/>batched inserts]
    end
    M -->|models:/name@alias| F[(MLflow registry)]
    F --> S[(MinIO / S3<br/>artifacts)]
    K --> P[(Postgres<br/>inference log)]
    R[Prometheus] -->|scrape :8080| M
    R --> D[Grafana]
```

## What it shows

- **Ray Serve** application built from three deployments, configured from `serve_config.yaml`:
  autoscaling replicas, `@serve.batch` dynamic batching, deployment handles.
- **MLflow model registry** as the single source of truth: the served model is a `models:/` URI
  (`models:/demo-classifier@production`). Any `pyfunc` flavour works (sklearn, PyTorch, custom).
- **Hot reconfiguration** without downtime: `POST /reconfigure` (or `scripts/reconfigure.py`)
  updates the deployment `user_config` through the Ray dashboard REST API; Ray rolls the change to
  every replica and each one loads the new model in `reconfigure()`.
- **Inference tracking**: request id, model version, latency, batch size, status and an input hash
  for every call, written in batches to Postgres so the hot path never waits for the database.
- **Observability**: custom Ray metrics (request counter, latency histogram, model-version gauge)
  plus the built-in Serve metrics, scraped by Prometheus and shown in a provisioned Grafana
  dashboard.
- **Load testing** with Locust; **CI** with ruff and pytest; pre-commit hooks.

## Quick start

```bash
cp .env.example .env                 # fill in passwords (left empty on purpose)
docker compose up -d --build
uv run --extra demo python scripts/register_demo_model.py   # trains a toy model, alias "production"
uv run python scripts/reconfigure.py --model-uri "models:/demo-classifier@production"

curl -s http://api.localhost/predict -H 'content-type: application/json' \
     -d '{"instances": [{"f0": 0.1, "f1": -1.2, "f2": 0.3, "f3": 2.0}]}'
```

| URL | Service |
|---|---|
| http://api.localhost | inference API (`/predict`, `/model`, `/health`, `/reconfigure`) |
| http://mlflow.localhost | MLflow UI and registry |
| http://grafana.localhost | Grafana (dashboard "Model serving") |
| http://ray.localhost | Ray dashboard |
| http://minio.localhost | MinIO console |

`*.localhost` names resolve to 127.0.0.1 in browsers and with systemd-resolved; elsewhere add
them to `/etc/hosts`.

To serve your own model, register it in MLflow (`mlflow.<flavour>.log_model(...,
registered_model_name=...)`) and point the deployment to it with `scripts/reconfigure.py`.

## Load test

```bash
uv run --extra loadtest locust -f loadtest/locustfile.py --host http://api.localhost
```

Watch latency percentiles and replica count change in Grafana while the test runs.

## Layout

```
src/mlserve/
├── app.py          # deployments (Gateway, ModelServer, InferenceTracker) + build_app
├── registry.py     # MLflow URI resolution (alias/version -> concrete version)
├── tracking.py     # inference log table and batched inserts (SQLAlchemy)
├── reconfigure.py  # update a deployment's user_config via the Ray dashboard REST API
└── schemas.py      # request/response models
serve_config.yaml   # Ray Serve config (autoscaling, batching, initial model)
docker/             # images for Ray Serve and MLflow
monitoring/         # Prometheus scrape config, Grafana provisioning and dashboard
```
