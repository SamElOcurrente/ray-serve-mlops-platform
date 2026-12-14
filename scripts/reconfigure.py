"""Point the ModelServer deployment to another model URI (rolling, no downtime)."""

from __future__ import annotations

import argparse
import os

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-uri", required=True, help="e.g. models:/demo-classifier@production")
    ap.add_argument("--api", default="http://api.localhost")
    ap.add_argument("--token", default=os.environ.get("ADMIN_TOKEN", ""))
    args = ap.parse_args()
    r = httpx.post(
        f"{args.api}/reconfigure",
        json={"model_uri": args.model_uri},
        headers={"x-admin-token": args.token},
        timeout=60,
    )
    r.raise_for_status()
    print(r.json())


if __name__ == "__main__":
    main()
