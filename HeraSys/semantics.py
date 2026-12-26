"""Node semantic signatures for graph fusion: identity comes from operator parameters and normalized inputs, not node names."""

import hashlib
import math
import struct
from enum import Enum

_DOUBLE = struct.Struct(">d")


def canonical(value):
    if isinstance(value, Enum):
        return canonical(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite values cannot be hashed as semantic input")
        return value
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Semantic dictionaries require string keys")
        return ["dict", [[k, canonical(v)] for k, v in sorted(value.items())]]
    if isinstance(value, list):
        return ["list", [canonical(v) for v in value]]
    if isinstance(value, tuple):
        return ["tuple", [canonical(v) for v in value]]
    if hasattr(value, "tolist"):
        return canonical(value.tolist())
    raise TypeError(f"Unsupported semantic input: {type(value).__name__}")


def _hash_into(h, value):
    if isinstance(value, Enum):
        _hash_into(h, value.value)
        return
    if value is None:
        h.update(b"N;")
        return
    if isinstance(value, bool):
        h.update(b"B1;" if value else b"B0;")
        return
    if isinstance(value, int):
        h.update(f"I{value};".encode("ascii"))
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite values cannot be hashed as semantic input")
        # Normalize -0.0 to 0.0 for JSON-equivalent numeric hashing.
        norm = 0.0 if value == 0.0 else value
        h.update(b"F")
        h.update(_DOUBLE.pack(norm))
        h.update(b";")
        return
    if isinstance(value, str):
        raw = value.encode("utf-8")
        h.update(f"S{len(raw)}:".encode("ascii"))
        h.update(raw)
        h.update(b";")
        return
    if isinstance(value, list):
        h.update(f"L{len(value)}[".encode("ascii"))
        for item in value:
            _hash_into(h, item)
        h.update(b"]")
        return
    if isinstance(value, tuple):
        h.update(f"T{len(value)}(".encode("ascii"))
        for item in value:
            _hash_into(h, item)
        h.update(b")")
        return
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Semantic dictionaries require string keys")
        h.update(f"D{len(value)}{{".encode("ascii"))
        for k in sorted(value):
            raw_k = k.encode("utf-8")
            h.update(f"{len(raw_k)}:".encode("ascii"))
            h.update(raw_k)
            h.update(b"=")
            _hash_into(h, value[k])
        h.update(b"}")
        return
    if hasattr(value, "tolist"):
        _hash_into(h, value.tolist())
        return
    raise TypeError(f"Unsupported semantic input: {type(value).__name__}")


def digest(value):
    h = hashlib.sha256()
    _hash_into(h, value)
    return h.hexdigest()


def parameters(config):
    # Private scheduler metadata and request handles do not change an operator's output.
    return {
        k: v
        for k, v in config.items()
        if not k.startswith("_hera_")
        and k
        not in {
            "llm_internal_id",
            "engine_instance_index",
            "request_id",
            "timing_profile",
        }
    }


def signature(node, bindings, predecessor_signatures, namespace):
    return digest(
        {
            "namespace": namespace,
            "op": node.op_type,
            "engine": node.engine_type,
            "parameters": parameters(node.config),
            "bindings": bindings,
            "controls": sorted(predecessor_signatures),
            "outputs": list(node.io_schema.output_format),
        }
    )


def prefill_batch_key(config):
    # Formatting is applied per request by GPUWorker. Preserve generation
    # limits/sampling parameters: mixing short rewrites with long answers
    # fragments subsequent decode batches even though the kernel accepts it.
    generation = {
        key: value
        for key, value in parameters(config).items()
        if key not in {"question_port", "context_port", "prompt_template"}
    }
    return digest(["prefill", generation])
