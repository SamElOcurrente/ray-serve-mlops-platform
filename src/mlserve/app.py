from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from ray import serve
from ray.serve.handle import DeploymentHandle
from ray.util import metrics

from .reconfigure import update_user_config
from .registry import resolve_version
from .schemas import PredictRequest, PredictResponse, ReconfigureRequest
from .tracking import input_hash, insert_records, make_engine

logger = logging.getLogger("ray.serve")
api = FastAPI(title="Model serving platform")

APP_NAME = os.environ.get("SERVE_APP_NAME", "mlserve")


@serve.deployment(ray_actor_options={"num_cpus": 1})
class ModelServer:
    """Loads a model from the MLflow registry; the model URI comes from user_config."""

    def __init__(self):
        self.model = None
        self.model_uri: str | None = None
        self.model_version: str | None = None
        self.last_error: str | None = None
        self.batch_size = metrics.Histogram(
            "mlserve_batch_size",
            "Instances per model call",
            boundaries=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        )
        self.loaded = metrics.Gauge(
            "mlserve_model_version", "Served registry version", tag_keys=("model_uri",)
        )

    def reconfigure(self, config: dict[str, Any]) -> None:
        uri = config.get("model_uri") or ""
        if not uri or uri == self.model_uri:
            return
        logger.info("loading %s", uri)
        try:  # load first: if it fails, keep serving the previous model (or none yet)
            model = mlflow.pyfunc.load_model(uri)
            version = resolve_version(uri)
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{uri}: {e}"
            logger.exception("could not load %s, keeping %s", uri, self.model_uri)
            return
        self.model, self.model_uri, self.model_version = model, uri, version
        self.last_error = None
        self.loaded.set(float(self.model_version or 0), tags={"model_uri": uri})
        logger.info("serving %s (version %s)", uri, self.model_version)

    @serve.batch(max_batch_size=64, batch_wait_timeout_s=0.01)
    async def _predict(self, requests: list[list[dict[str, Any]]]) -> list[list[Any]]:
        sizes = [len(r) for r in requests]
        frame = pd.DataFrame([row for r in requests for row in r])
        self.batch_size.observe(len(frame))
        preds = np.asarray(self.model.predict(frame)).tolist()
        out, i = [], 0
        for n in sizes:
            out.append(preds[i : i + n])
            i += n
        return out

    async def __call__(self, instances: list[dict[str, Any]]) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("no model loaded yet")
        return {
            "predictions": await self._predict(instances),
            "model_uri": self.model_uri,
            "model_version": self.model_version,
        }

    def info(self) -> dict[str, Any]:
        return {
            "model_uri": self.model_uri,
            "model_version": self.model_version,
            "last_error": self.last_error,
        }


@serve.deployment(ray_actor_options={"num_cpus": 0.25})
class InferenceTracker:
    """Writes inference records to Postgres in batches, off the request path."""

    def __init__(self, db_url: str):
        self.engine = make_engine(db_url)

    @serve.batch(max_batch_size=200, batch_wait_timeout_s=1.0)
    async def log(self, records: list[dict[str, Any]]) -> list[None]:
        try:
            insert_records(self.engine, records)
        except Exception:  # tracking must never break serving
            logger.exception("could not write %d inference records", len(records))
        return [None] * len(records)


@serve.deployment(ray_actor_options={"num_cpus": 0.5})
@serve.ingress(api)
class Gateway:
    def __init__(self, model: DeploymentHandle, tracker: DeploymentHandle):
        self.model = model
        self.tracker = tracker
        self.requests = metrics.Counter(
            "mlserve_requests", "Prediction requests", tag_keys=("status",)
        )
        self.latency = metrics.Histogram(
            "mlserve_latency_ms",
            "End-to-end prediction latency",
            boundaries=[5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000],
        )
        self.dashboard = os.environ.get("RAY_DASHBOARD_URL", "http://127.0.0.1:8265")
        self.admin_token = os.environ.get("ADMIN_TOKEN", "")

    @api.get("/health")
    async def health(self) -> dict:
        return {"status": "ok"}

    @api.get("/model")
    async def model_info(self) -> dict:
        return await self.model.info.remote()

    @api.post("/predict", response_model=PredictResponse)
    async def predict(self, req: PredictRequest) -> PredictResponse:
        request_id, start = str(uuid.uuid4()), time.perf_counter()
        record = {
            "request_id": request_id,
            "n_instances": len(req.instances),
            "input_hash": input_hash(req.instances),
        }
        try:
            result = await self.model.remote(req.instances)
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            self.requests.inc(tags={"status": "error"})
            self.tracker.log.remote(
                {
                    **record,
                    "status": "error",
                    "latency_ms": latency,
                    "model_uri": "unknown",
                    "error": str(e)[:1000],
                }
            )
            raise HTTPException(503, f"prediction failed: {e}") from e
        latency = (time.perf_counter() - start) * 1000
        self.requests.inc(tags={"status": "ok"})
        self.latency.observe(latency)
        self.tracker.log.remote(
            {
                **record,
                "status": "ok",
                "latency_ms": latency,
                "model_uri": result["model_uri"],
                "model_version": result["model_version"],
            }
        )
        return PredictResponse(request_id=request_id, latency_ms=latency, **result)

    @api.post("/reconfigure")
    async def reconfigure(
        self, req: ReconfigureRequest, x_admin_token: str = Header(default="")
    ) -> dict:
        if not self.admin_token or x_admin_token != self.admin_token:
            raise HTTPException(401, "invalid admin token")
        entry = update_user_config(
            self.dashboard, APP_NAME, "ModelServer", {"model_uri": req.model_uri}
        )
        return {"status": "rolling out", "deployment": entry}


def build_app(args: dict[str, str]):
    model = ModelServer.options(
        user_config={"model_uri": args.get("model_uri", os.environ.get("MODEL_URI", ""))}
    ).bind()
    tracker = InferenceTracker.bind(args.get("tracking_db_url", os.environ["TRACKING_DB_URL"]))
    return Gateway.bind(model, tracker)
