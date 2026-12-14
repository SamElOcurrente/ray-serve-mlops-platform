"""Change a deployment's user_config through the Ray dashboard REST API.

Ray applies the new user_config to every replica (calling its `reconfigure` method) without
restarting them, so traffic keeps flowing while the model is swapped.
"""

from __future__ import annotations

import httpx


def update_user_config(
    dashboard_url: str, app_name: str, deployment: str, user_config: dict, timeout: float = 30.0
) -> dict:
    url = f"{dashboard_url.rstrip('/')}/api/serve/applications/"
    details = httpx.get(url, timeout=timeout).raise_for_status().json()
    apps = [
        a["deployed_app_config"]
        for a in details["applications"].values()
        if a.get("deployed_app_config")
    ]
    target = next((a for a in apps if a["name"] == app_name), None)
    if target is None:
        raise ValueError(
            f"application '{app_name}' not found; deployed: {[a['name'] for a in apps]}"
        )
    deployments = target.setdefault("deployments", [])
    entry = next((d for d in deployments if d["name"] == deployment), None)
    if entry is None:
        entry = {"name": deployment}
        deployments.append(entry)
    entry["user_config"] = {**entry.get("user_config", {}), **user_config}
    body = {"applications": apps}
    for key in ("http_options", "proxy_location", "grpc_options"):
        if details.get(key):
            body[key] = details[key]
    httpx.put(url, json=body, timeout=timeout).raise_for_status()
    return entry
