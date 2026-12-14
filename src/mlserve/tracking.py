from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    insert,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

inference_log = Table(
    "inference_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(36), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), index=True),
    Column("model_uri", String(255), nullable=False),
    Column("model_version", String(32)),
    Column("status", String(16), nullable=False),
    Column("n_instances", Integer, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("input_hash", String(64), nullable=False),
    Column("error", String(1000)),
    Column("extra", JSON),
)


def input_hash(instances: list[dict[str, Any]]) -> str:
    payload = json.dumps(instances, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def make_engine(url: str) -> Engine:
    engine = create_engine(url, pool_pre_ping=True)
    metadata.create_all(engine)
    return engine


def insert_records(engine: Engine, records: list[dict[str, Any]]) -> int:
    if not records:
        return 0
    with engine.begin() as conn:
        conn.execute(insert(inference_log), records)
    return len(records)
