from __future__ import annotations

import re

from mlflow.tracking import MlflowClient

_ALIAS = re.compile(r"^models:/(?P<name>[^/@]+)@(?P<alias>[^/]+)$")
_VERSION = re.compile(r"^models:/(?P<name>[^/@]+)/(?P<version>\d+)$")


def resolve_version(uri: str, client: MlflowClient | None = None) -> str | None:
    """Concrete registry version behind a models:/ URI (None for runs:/ URIs)."""
    if m := _VERSION.match(uri):
        return m["version"]
    if m := _ALIAS.match(uri):
        client = client or MlflowClient()
        return client.get_model_version_by_alias(m["name"], m["alias"]).version
    return None
