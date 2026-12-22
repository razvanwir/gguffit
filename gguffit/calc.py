"""VRAM estimation math for GGUF / Ollama models.

Everything here is an estimate. Real usage also depends on the CUDA
context, compute buffers, memory fragmentation and the runtime version.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

GIB = 1024 ** 3

# Bytes per KV-cache element, including block-quantization overhead:
# q8_0 stores 32 values in 34 bytes, q4_0 stores 32 values in 18 bytes.
KV_BYTES_PER_ELEM = {
    "f16": 2.0,
    "q8_0": 34 / 32,
    "q4_0": 18 / 32,
}

# Approximate average bits per weight for common GGUF quantizations
# (mixed-precision K-quants average out to these values in practice).
QUANT_BITS_PER_WEIGHT = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.59,
    "q5_k_m": 5.69,
    "q5_k_s": 5.54,
    "q5_0": 5.5,
    "q4_k_m": 4.85,
    "q4_k_s": 4.58,
    "q4_0": 4.5,
    "q4_1": 5.0,
    "iq4_xs": 4.25,
    "iq4_nl": 4.5,
    "q3_k_l": 4.27,
    "q3_k_m": 3.91,
    "q3_k_s": 3.5,
    "iq3_m": 3.66,
    "q2_k": 3.35,
    "iq2_m": 2.7,
}

# general.file_type enum -> quantization name (llama.cpp ftype values).
FILE_TYPE_NAMES = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    10: "q2_k",
    11: "q3_k_s",
    12: "q3_k_m",
    13: "q3_k_l",
    14: "q4_k_s",
    15: "q4_k_m",
    16: "q5_k_s",
    17: "q5_k_m",
    18: "q6_k",
    19: "iq2_xxs",
    20: "iq2_xs",
    21: "q2_k_s",
    22: "iq3_xs",
    23: "iq3_xxs",
    24: "iq1_s",
    25: "iq4_nl",
    26: "iq3_s",
    27: "iq3_m",
    28: "iq2_s",
    29: "iq2_m",
    30: "iq4_xs",
    31: "iq1_m",
    32: "bf16",
}

# Typical transformer shapes (layers, kv_heads, head_dim) by model size,
# used only for the no-file estimate. Real models vary; override with
# --layers / --kv-heads / --head-dim when you know the real shape.
SHAPE_PRESETS = [
    # (max_params, layers, kv_heads, head_dim, label)
    (1.5e9, 16, 8, 64, "~1B class"),
    (4e9, 28, 8, 128, "~3B class"),
    (9e9, 32, 8, 128, "~8B class"),
    (16e9, 40, 8, 128, "~14B class"),
    (36e9, 64, 8, 128, "~32B class"),
    (float("inf"), 80, 8, 128, "~70B class"),
]

STANDARD_CONTEXTS = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]


@dataclass
class ModelShape:
    layers: int
    kv_heads: int
    head_dim: int
    # Some architectures use different key/value head dimensions.
    value_dim: int | None = None
    source: str = ""

    @property
    def kv_dims(self):
        """Key dim + value dim (2 * head_dim in the common case)."""
        return self.head_dim + (self.value_dim or self.head_dim)


def kv_cache_bytes(shape, context, kv_type="f16"):
    """KV cache size in bytes for one sequence of `context` tokens."""
    if kv_type not in KV_BYTES_PER_ELEM:
        raise ValueError(
            f"unknown KV type '{kv_type}' "
            f"(choose from: {', '.join(KV_BYTES_PER_ELEM)})"
        )
    if context < 0:
        raise ValueError("context must not be negative")
    elems = shape.layers * shape.kv_heads * shape.kv_dims * context
    return elems * KV_BYTES_PER_ELEM[kv_type]


def weights_bytes_from_params(params, quant):
    quant = quant.lower()
    if quant not in QUANT_BITS_PER_WEIGHT:
        raise ValueError(
            f"unknown quantization '{quant}' "
            f"(choose from: {', '.join(sorted(QUANT_BITS_PER_WEIGHT))})"
        )
    return params * QUANT_BITS_PER_WEIGHT[quant] / 8


def parse_params(text):
    """Parse '8b', '7.6B', '800m', '1.5b' or a plain number into a count."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([bm])?\s*", text, re.I)
    if not match:
        raise ValueError(
            f"cannot parse parameter count '{text}' (examples: 8b, 7.6b, 800m)"
        )
    value = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    if suffix == "b":
        value *= 1e9
    elif suffix == "m":
        value *= 1e6
    if value <= 0:
        raise ValueError("parameter count must be positive")
    return value


def preset_shape(params):
    for max_params, layers, kv_heads, head_dim, label in SHAPE_PRESETS:
        if params <= max_params:
            return ModelShape(
                layers=layers,
                kv_heads=kv_heads,
                head_dim=head_dim,
                source=f"preset for {label} (estimate; override with "
                "--layers/--kv-heads/--head-dim)",
            )
    raise AssertionError("unreachable")


def max_context(weights_bytes, overhead_bytes, vram_bytes, shape, kv_type="f16"):
    """Largest context that fits the VRAM budget; 0 if weights alone do not."""
    free = vram_bytes - weights_bytes - overhead_bytes
    if free <= 0:
        return 0
    per_token = kv_cache_bytes(shape, 1, kv_type)
    return int(free // per_token)


def recommended_num_ctx(raw_max):
    """Round a raw max context down to a standard step for Ollama num_ctx."""
    fitting = [c for c in STANDARD_CONTEXTS if c <= raw_max]
    if fitting:
        return fitting[-1]
    # Below the smallest standard step: round down to a multiple of 256.
    return (raw_max // 256) * 256


def gib(num_bytes):
    return num_bytes / GIB
