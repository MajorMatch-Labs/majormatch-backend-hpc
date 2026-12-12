"""Bounded, privacy-safe CloudWatch EMF and request correlation helpers."""

from contextvars import ContextVar
import json
import os
import secrets
import time

request_id_context = ContextVar("request_id", default=None)


def metric(node, operation, request_id, **values):
    namespace = os.getenv("MAJORMATCH_METRICS_NAMESPACE")
    if not namespace:
        return
    entry = {
        "_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
            "Namespace": namespace, "Dimensions": [["Node", "Operation"]],
            "Metrics": [{"Name": name, "Unit": "Milliseconds" if name.endswith("Ms") else
                         "Megabytes" if name.endswith("Mb") else "Count"} for name in values],
        }]},
        "Node": node, "Operation": operation, **values,
    }
    if request_id:
        entry["request_id"] = request_id
    print(json.dumps(entry, separators=(",", ":")), flush=True)


def request_id(value=None):
    if isinstance(value, str) and len(value) == 32 and all(char in "0123456789abcdef" for char in value):
        return value
    return secrets.token_hex(16)
