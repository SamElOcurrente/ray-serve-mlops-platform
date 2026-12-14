from sqlalchemy import select

from mlserve.registry import resolve_version
from mlserve.schemas import PredictRequest, ReconfigureRequest
from mlserve.tracking import inference_log, input_hash, insert_records, make_engine


def test_insert_and_read_back():
    engine = make_engine("sqlite://")
    rec = {
        "request_id": "r1",
        "model_uri": "models:/m/1",
        "model_version": "1",
        "status": "ok",
        "n_instances": 2,
        "latency_ms": 12.5,
        "input_hash": input_hash([{"a": 1}]),
    }
    assert insert_records(engine, [rec, {**rec, "request_id": "r2"}]) == 2
    with engine.connect() as conn:
        rows = conn.execute(select(inference_log.c.request_id)).scalars().all()
    assert rows == ["r1", "r2"]


def test_input_hash_is_order_independent_within_dicts():
    assert input_hash([{"a": 1, "b": 2}]) == input_hash([{"b": 2, "a": 1}])
    assert input_hash([{"a": 1}]) != input_hash([{"a": 2}])


def test_resolve_explicit_version_without_registry():
    assert resolve_version("models:/demo/7") == "7"
    assert resolve_version("runs:/abc/model") is None


def test_request_validation():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PredictRequest(instances=[])
    with pytest.raises(ValidationError):
        ReconfigureRequest(model_uri="s3://bucket/model")
