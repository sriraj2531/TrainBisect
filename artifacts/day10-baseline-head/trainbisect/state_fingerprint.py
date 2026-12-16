"""Deterministic fingerprints for supported replay state."""

import hashlib
import struct

from pathlib import Path
from collections import OrderedDict

import numpy as np
import torch


FINGERPRINT_VERSION = 1

DEFAULT_CHUNK_SIZE = 1024 * 1024


class UnsupportedStateError(TypeError):
    """State cannot be fingerprinted reliably."""


class StateChangedError(RuntimeError):
    """State changed while its fingerprint was calculated."""


def _file_identity(stat):

    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def fingerprint_file(
    path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Calculate SHA-256 without loading the entire file."""

    if type(chunk_size) is not int or chunk_size <= 0:

        raise ValueError(
            "Chunk size must be a positive integer"
        )

    path = Path(path)

    before = _file_identity(path.stat())

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        while True:

            chunk = handle.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    after = _file_identity(path.stat())

    if before != after:

        raise StateChangedError(
            f"File changed during fingerprinting: {path}"
        )

    return digest.hexdigest()


class _StateHasher:
    """Encode supported state values into a deterministic hash."""

    def __init__(self):

        self.digest = hashlib.sha256()

        self.active_objects = set()

        self._write(
            b"version",
            str(FINGERPRINT_VERSION).encode("ascii"),
        )

    def _write(self, tag, payload=b""):

        self.digest.update(
            struct.pack(">Q", len(tag))
        )

        self.digest.update(tag)

        self.digest.update(
            struct.pack(">Q", len(payload))
        )

        self.digest.update(payload)

    def _write_count(self, count):

        self._write(
            b"count",
            str(count).encode("ascii"),
        )

    def _enter(self, value):

        identity = id(value)

        if identity in self.active_objects:

            raise UnsupportedStateError(
                "Cyclic state structures are unsupported"
            )

        self.active_objects.add(identity)

    def _leave(self, value):

        self.active_objects.remove(id(value))

    def _tensor(self, value):

        if (
            value.layout != torch.strided
            or value.is_quantized
            or value.device.type == "meta"
            or getattr(value, "is_nested", False)
        ):

            raise UnsupportedStateError(
                "Unsupported tensor representation"
            )

        if type(value) not in (
            torch.Tensor,
            torch.nn.Parameter,
        ):

            raise UnsupportedStateError(
                "Custom tensor subclasses are unsupported"
            )

        self._write(b"tensor")

        self.visit(str(value.dtype))

        self.visit(str(value.device))

        self.visit(tuple(value.shape))

        self.visit(tuple(value.stride()))

        self.visit(value.storage_offset())

        self.visit(value.requires_grad)

        self.visit(value.is_conj())

        self.visit(value.is_neg())

        tensor = (
            value.detach()
            .resolve_conj()
            .resolve_neg()
            .cpu()
            .contiguous()
        )

        raw = (
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
        )

        self._write(
            b"tensor_data",
            memoryview(raw),
        )

    def _array(self, value):

        if (
            value.dtype.hasobject
            or value.dtype.fields is not None
            or value.dtype.metadata is not None
        ):

            raise UnsupportedStateError(
                "Unsupported NumPy array dtype"
            )

        self._write(b"numpy_array")

        self.visit(value.dtype.str)

        self.visit(tuple(value.shape))

        self.visit(tuple(value.strides))

        array = np.ascontiguousarray(value)

        raw = array.reshape(-1).view(np.uint8)

        self._write(
            b"array_data",
            memoryview(raw),
        )

    def _mapping(self, value):

        self._enter(value)

        try:

            ordered = type(value) is OrderedDict

            self._write(
                b"ordered_dict" if ordered else b"dict"
            )

            self._write_count(len(value))

            entries = []

            for key, item in value.items():

                if type(key) not in (
                    str,
                    int,
                    bool,
                    float,
                    bytes,
                    type(None),
                ):

                    raise UnsupportedStateError(
                        "Unsupported mapping key type"
                    )

                entries.append((
                    fingerprint_state(key),
                    key,
                    item,
                ))

            if not ordered:

                entries.sort(
                    key=lambda entry: entry[0]
                )

            for _, key, item in entries:

                self.visit(key)

                self.visit(item)

            # PyTorch model state_dict objects can
            # contain version metadata.
            if ordered:

                metadata = getattr(
                    value,
                    "_metadata",
                    None,
                )

                self.visit(metadata)

        finally:

            self._leave(value)

    def _sequence(self, value):

        self._enter(value)

        try:

            self._write(
                b"list"
                if type(value) is list
                else b"tuple"
            )

            self._write_count(len(value))

            for item in value:

                self.visit(item)

        finally:

            self._leave(value)

    def visit(self, value):

        if value is None:

            self._write(b"none")

        elif type(value) is bool:

            self._write(
                b"bool",
                b"1" if value else b"0",
            )

        elif type(value) is int:

            self._write(
                b"int",
                str(value).encode("ascii"),
            )

        elif type(value) is float:

            self._write(
                b"float",
                struct.pack(">d", value),
            )

        elif type(value) is complex:

            self._write(
                b"complex",
                struct.pack(
                    ">dd",
                    value.real,
                    value.imag,
                ),
            )

        elif type(value) is str:

            self._write(
                b"string",
                value.encode("utf-8"),
            )

        elif type(value) is bytes:

            self._write(b"bytes", value)

        elif isinstance(value, torch.Tensor):

            self._tensor(value)

        elif type(value) is np.ndarray:

            self._array(value)

        elif isinstance(value, np.generic):

            self._write(b"numpy_scalar")

            self._array(np.asarray(value))

        elif type(value) in (dict, OrderedDict):

            self._mapping(value)

        elif type(value) in (list, tuple):

            self._sequence(value)

        elif isinstance(value, torch.dtype):

            self._write(
                b"torch_dtype",
                str(value).encode("ascii"),
            )

        elif isinstance(value, torch.device):

            self._write(
                b"torch_device",
                str(value).encode("ascii"),
            )

        else:

            raise UnsupportedStateError(
                "Unsupported state type: "
                f"{type(value).__module__}."
                f"{type(value).__qualname__}"
            )


def fingerprint_state(value) -> str:
    """Fingerprint supported state without pickle serialization."""

    hasher = _StateHasher()

    hasher.visit(value)

    return hasher.digest.hexdigest()