"""Train a toy classifier on synthetic data and register it in MLflow with alias 'production'."""

from __future__ import annotations

import argparse
import os

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow.localhost")
    )
    ap.add_argument("--name", default="demo-classifier")
    ap.add_argument("--alias", default="production")
    args = ap.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("demo-classifier")

    X, y = make_classification(n_samples=5000, n_features=4, n_informative=3, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    with mlflow.start_run():
        model = GradientBoostingClassifier().fit(Xtr, ytr)
        mlflow.log_metric("accuracy", model.score(Xte, yte))
        info = mlflow.sklearn.log_model(
            model, "model", input_example=Xtr.head(3), registered_model_name=args.name
        )
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(args.name, args.alias, version)
    print(f"registered {args.name} v{version} as @{args.alias} ({info.model_uri})")


if __name__ == "__main__":
    main()
