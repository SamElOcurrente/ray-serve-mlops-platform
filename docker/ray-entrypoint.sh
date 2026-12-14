#!/usr/bin/env bash
set -euo pipefail
ray start --head --dashboard-host 0.0.0.0 --metrics-export-port 8080 --disable-usage-stats
# Wait for MLflow so the first model load can work (if no model is registered yet, the app
# still starts and answers 503 until /reconfigure points it to a registered model)
until curl -fs "$MLFLOW_TRACKING_URI/health" >/dev/null; do sleep 2; done
serve deploy serve_config.yaml
exec sleep infinity
