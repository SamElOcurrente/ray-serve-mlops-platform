import httpx

from mlserve import reconfigure


def test_update_user_config_merges_and_puts(monkeypatch):
    details = {
        "http_options": {"host": "0.0.0.0", "port": 8000},
        "applications": {
            "mlserve": {
                "deployed_app_config": {
                    "name": "mlserve",
                    "import_path": "mlserve.app:build_app",
                    "deployments": [
                        {
                            "name": "ModelServer",
                            "user_config": {"model_uri": "models:/a/1", "other": 1},
                        }
                    ],
                }
            }
        },
    }
    sent = {}

    def fake_get(url, timeout):
        return httpx.Response(200, json=details, request=httpx.Request("GET", url))

    def fake_put(url, json, timeout):
        sent.update(json)
        return httpx.Response(200, request=httpx.Request("PUT", url))

    monkeypatch.setattr(reconfigure.httpx, "get", fake_get)
    monkeypatch.setattr(reconfigure.httpx, "put", fake_put)
    entry = reconfigure.update_user_config(
        "http://ray:8265", "mlserve", "ModelServer", {"model_uri": "models:/a/2"}
    )
    assert entry["user_config"] == {"model_uri": "models:/a/2", "other": 1}
    assert sent["http_options"]["port"] == 8000
    assert sent["applications"][0]["deployments"][0]["user_config"]["model_uri"] == "models:/a/2"
