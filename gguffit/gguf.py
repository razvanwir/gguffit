"""Minimal, robust GGUF header/metadata parser (stdlib only).

Reads only the header and metadata key-value pairs; tensor data is never
loaded. Large arrays (e.g. the tokenizer vocabulary) are skipped by
seeking, not stored.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# GGUF metadata value types.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = 0, 1, 2, 3, 4, 5
_FLOAT32, _BOOL, _STRING, _ARRAY = 6, 7, 8, 9
_UINT64, _INT64, _FLOAT64 = 10, 11, 12

_SCALAR_FORMATS = {
    _UINT8: "<B",
    _INT8: "<b",
    _UINT16: "<H",
    _INT16: "<h",
    _UINT32: "<I",
    _INT32: "<i",
    _FLOAT32: "<f",
    _BOOL: "<B",
    _UINT64: "<Q",
    _INT64: "<q",
    _FLOAT64: "<d",
}

# Sanity caps so a corrupt/hostile header cannot make us loop forever.
_MAX_KV_COUNT = 100_000
_MAX_STRING_BYTES = 64 * 1024 * 1024
_MAX_ARRAY_ITEMS = 100_000_000
# Arrays larger than this are skipped instead of stored.
_STORE_ARRAY_LIMIT = 4096


class GGUFError(Exception):
    """Raised when a file is not a readable GGUF file."""


# Split GGUF naming, as written by llama.cpp's gguf-split:
# "<name>-00001-of-00003.gguf", "<name>-00002-of-00003.gguf", ...
_SPLIT_NAME = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})(?P<ext>\.gguf)$",
    re.IGNORECASE,
)


def split_shard_paths(path):
    """All shard paths of a split GGUF, in order, or None if not split.

    A file is split when its name matches "<name>-NNNNN-of-NNNNN.gguf";
    the sibling shards must sit in the same directory. Raises GGUFError
    when the shard number is out of range or any shard is missing, so a
    partial set is never silently treated as the whole model.

    In a split set only the first shard carries the general metadata
    (architecture, tokenizer, ...); later shards hold their own tensors
    plus minimal split metadata. Callers should therefore read metadata
    from the first path returned here, whichever shard was given.
    """
    directory, name = os.path.split(str(path))
    match = _SPLIT_NAME.match(name)
    if not match:
        return None
    index = int(match.group("index"))
    count = int(match.group("count"))
    if count < 1 or not 1 <= index <= count:
        raise GGUFError(
            f"'{path}' looks like a split GGUF shard, but shard "
            f"{index} of {count} is not a valid shard number"
        )
    paths = [
        os.path.join(
            directory,
            f"{match.group('prefix')}-{i:05d}-of-{count:05d}"
            f"{match.group('ext')}",
        )
        for i in range(1, count + 1)
    ]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        shown = ", ".join(missing[:10])
        if len(missing) > 10:
            shown += f", and {len(missing) - 10} more"
        raise GGUFError(
            f"split GGUF is incomplete; missing shard(s): {shown}. "
            "All shards must be in the same directory."
        )
    return paths


@dataclass
class GGUFInfo:
    path: str
    file_size: int
    version: int
    tensor_count: int
    metadata: dict = field(default_factory=dict)

    def get(self, key, default=None):
        return self.metadata.get(key, default)

    @property
    def architecture(self):
        return self.metadata.get("general.architecture")

    def arch_value(self, suffix, default=None):
        """Look up '<architecture>.<suffix>', e.g. 'llama.block_count'."""
        arch = self.architecture
        if arch:
            value = self.metadata.get(f"{arch}.{suffix}")
            if value is not None:
                return value
        # Fallback: any '<something>.<suffix>' key.
        for key, value in self.metadata.items():
            if key.endswith("." + suffix):
                return value
        return default


class _Reader:
    def __init__(self, fh, file_size):
        self.fh = fh
        self.file_size = file_size

    def read_exact(self, count, what):
        if count < 0 or self.fh.tell() + count > self.file_size:
            raise GGUFError(
                f"unexpected end of file while reading {what} "
                f"(need {count} bytes at offset {self.fh.tell()}, "
                f"file is {self.file_size} bytes); file is truncated or corrupt"
            )
        data = self.fh.read(count)
        if len(data) != count:
            raise GGUFError(f"unexpected end of file while reading {what}")
        return data

    def unpack(self, fmt, what):
        return struct.unpack(fmt, self.read_exact(struct.calcsize(fmt), what))[0]

    def skip(self, count, what):
        if count < 0 or self.fh.tell() + count > self.file_size:
            raise GGUFError(
                f"unexpected end of file while skipping {what}; "
                "file is truncated or corrupt"
            )
        self.fh.seek(count, os.SEEK_CUR)

    def read_string(self, what):
        length = self.unpack("<Q", what + " length")
        if length > _MAX_STRING_BYTES:
            raise GGUFError(
                f"implausible string length {length} for {what}; file is corrupt"
            )
        raw = self.read_exact(length, what)
        return raw.decode("utf-8", errors="replace")

    def skip_string(self, what):
        length = self.unpack("<Q", what + " length")
        if length > _MAX_STRING_BYTES:
            raise GGUFError(
                f"implausible string length {length} for {what}; file is corrupt"
            )
        self.skip(length, what)

    def read_value(self, value_type, what):
        """Read one metadata value. Returns None for large skipped arrays."""
        if value_type == _STRING:
            return self.read_string(what)
        if value_type == _ARRAY:
            return self._read_array(what)
        fmt = _SCALAR_FORMATS.get(value_type)
        if fmt is None:
            raise GGUFError(f"unknown metadata value type {value_type} for {what}")
        value = self.unpack(fmt, what)
        if value_type == _BOOL:
            return bool(value)
        return value

    def _read_array(self, what):
        elem_type = self.unpack("<I", what + " array element type")
        count = self.unpack("<Q", what + " array length")
        if count > _MAX_ARRAY_ITEMS:
            raise GGUFError(
                f"implausible array length {count} for {what}; file is corrupt"
            )
        if elem_type == _ARRAY:
            raise GGUFError(f"nested arrays are not valid GGUF metadata ({what})")
        if elem_type == _STRING:
            if count <= _STORE_ARRAY_LIMIT:
                return [self.read_string(what) for _ in range(count)]
            for _ in range(count):
                self.skip_string(what)
            return None
        fmt = _SCALAR_FORMATS.get(elem_type)
        if fmt is None:
            raise GGUFError(
                f"unknown metadata array element type {elem_type} for {what}"
            )
        item_size = struct.calcsize(fmt)
        if count <= _STORE_ARRAY_LIMIT:
            raw = self.read_exact(item_size * count, what)
            values = list(struct.unpack(f"<{count}{fmt[1]}", raw)) if count else []
            if elem_type == _BOOL:
                values = [bool(v) for v in values]
            return values
        self.skip(item_size * count, what)
        return None


def parse_gguf(path):
    """Parse the header and metadata of a GGUF file.

    Raises GGUFError with a clear message for missing, invalid or
    truncated files.
    """
    try:
        file_size = os.path.getsize(path)
    except OSError as exc:
        raise GGUFError(f"cannot read '{path}': {exc.strerror or exc}") from exc
    if file_size < 24:
        raise GGUFError(
            f"'{path}' is only {file_size} bytes; too small to be a GGUF file"
        )
    try:
        fh = open(path, "rb")
    except OSError as exc:
        raise GGUFError(f"cannot open '{path}': {exc.strerror or exc}") from exc
    with fh:
        reader = _Reader(fh, file_size)
        magic = reader.read_exact(4, "magic")
        if magic != MAGIC:
            raise GGUFError(
                f"'{path}' is not a GGUF file (magic is {magic!r}, expected b'GGUF')"
            )
        version = reader.unpack("<I", "version")
        if version not in SUPPORTED_VERSIONS:
            raise GGUFError(
                f"unsupported GGUF version {version} "
                f"(supported: {', '.join(map(str, SUPPORTED_VERSIONS))})"
            )
        tensor_count = reader.unpack("<Q", "tensor count")
        kv_count = reader.unpack("<Q", "metadata count")
        if kv_count > _MAX_KV_COUNT:
            raise GGUFError(
                f"implausible metadata count {kv_count}; file is corrupt"
            )
        metadata = {}
        for i in range(kv_count):
            key = reader.read_string(f"metadata key #{i}")
            value_type = reader.unpack("<I", f"value type of '{key}'")
            value = reader.read_value(value_type, f"value of '{key}'")
            if value is not None:
                metadata[key] = value
    return GGUFInfo(
        path=str(path),
        file_size=file_size,
        version=version,
        tensor_count=tensor_count,
        metadata=metadata,
    )
