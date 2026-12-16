
"""Tests for deterministic replay state fingerprinting."""

from collections import OrderedDict

import hashlib

import numpy as np
import pytest
import torch

from trainbisect.state_fingerprint import (
    UnsupportedStateError,
    fingerprint_file,
    fingerprint_state,
)


def test_file_fingerprint(tmp_path):

    path = tmp_path / "checkpoint.pt"

    content = b"checkpoint contents"

    path.write_bytes(content)

    assert fingerprint_file(path) == (
        hashlib.sha256(content).hexdigest()
    )


def test_file_fingerprint_chunking(tmp_path):

    path = tmp_path / "checkpoint.pt"

    path.write_bytes(b"abc" * 1000)

    assert fingerprint_file(
        path,
        chunk_size=7,
    ) == fingerprint_file(
        path,
        chunk_size=1024,
    )


def test_file_content_change(tmp_path):

    path = tmp_path / "checkpoint.pt"

    path.write_bytes(b"original")

    original = fingerprint_file(path)

    path.write_bytes(b"modified")

    assert fingerprint_file(path) != original


def test_empty_file(tmp_path):

    path = tmp_path / "empty.pt"

    path.touch()

    assert fingerprint_file(path) == (
        hashlib.sha256(b"").hexdigest()
    )


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        fingerprint_file(
            tmp_path / "missing.pt"
        )


@pytest.mark.parametrize(
    "chunk_size",
    [0, -1, True, 1.5],
)
def test_invalid_chunk_size(
    tmp_path,
    chunk_size,
):

    with pytest.raises(ValueError):

        fingerprint_file(
            tmp_path / "checkpoint.pt",
            chunk_size=chunk_size,
        )


def test_dictionary_order_independence():

    assert fingerprint_state({
        "a": 1,
        "b": 2,
    }) == fingerprint_state({
        "b": 2,
        "a": 1,
    })


def test_mixed_dictionary_keys():

    assert fingerprint_state({
        1: "integer",
        "1": "string",
    }) == fingerprint_state({
        "1": "string",
        1: "integer",
    })


def test_nested_state():

    state = {
        "model": {
            "weights": torch.ones(3),
        },

        "optimizer": {
            "step": 5,
            "momentum": [1.0, 2.0],
        },
    }

    assert fingerprint_state(state) == (
        fingerprint_state(state)
    )


def test_ordered_dictionary_order():

    first = OrderedDict([
        ("a", 1),
        ("b", 2),
    ])

    second = OrderedDict([
        ("b", 2),
        ("a", 1),
    ])

    assert fingerprint_state(first) != (
        fingerprint_state(second)
    )


def test_ordered_dictionary_metadata():

    first = OrderedDict([
        ("weight", torch.ones(2)),
    ])

    second = OrderedDict([
        ("weight", torch.ones(2)),
    ])

    first._metadata = {"": {"version": 1}}

    second._metadata = {"": {"version": 2}}

    assert fingerprint_state(first) != (
        fingerprint_state(second)
    )


@pytest.mark.parametrize(
    "first,second",
    [
        (True, 1),
        (1, 1.0),
        ("1", 1),
        ([1, 2], (1, 2)),
        (b"abc", "abc"),
        (None, "None"),
        (0.0, -0.0),
    ],
)
def test_type_distinction(first, second):

    assert fingerprint_state(first) != (
        fingerprint_state(second)
    )


def test_sequence_order():

    assert fingerprint_state([1, 2]) != (
        fingerprint_state([2, 1])
    )


def test_tensor_clone():

    tensor = torch.tensor([1.0, 2.0])

    assert fingerprint_state(tensor) == (
        fingerprint_state(tensor.clone())
    )


def test_tensor_value_change():

    tensor = torch.ones(3)

    original = fingerprint_state(tensor)

    tensor[0] = 2

    assert fingerprint_state(tensor) != original


def test_tensor_dtype_change():

    first = torch.ones(
        3,
        dtype=torch.float32,
    )

    second = first.to(torch.float64)

    assert fingerprint_state(first) != (
        fingerprint_state(second)
    )


def test_tensor_shape_change():

    tensor = torch.ones(4)

    assert fingerprint_state(tensor) != (
        fingerprint_state(
            tensor.reshape(2, 2)
        )
    )


def test_tensor_stride_change():

    tensor = torch.ones(2, 2)

    assert fingerprint_state(tensor) != (
        fingerprint_state(tensor.T)
    )


def test_tensor_gradient_flag():

    first = torch.ones(2)

    second = first.clone().requires_grad_(True)

    assert fingerprint_state(first) != (
        fingerprint_state(second)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float64,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.bool,
        torch.complex64,
    ],
)
def test_tensor_dtypes(dtype):

    tensor = torch.ones(4, dtype=dtype)

    assert len(fingerprint_state(tensor)) == 64


def test_scalar_tensor():

    assert len(
        fingerprint_state(torch.tensor(5))
    ) == 64


def test_empty_tensor():

    assert len(
        fingerprint_state(torch.empty(0))
    ) == 64


def test_nonfinite_tensor():

    tensor = torch.tensor([
        float("nan"),
        float("inf"),
    ])

    assert fingerprint_state(tensor) == (
        fingerprint_state(tensor.clone())
    )


def test_sparse_tensor_rejected():

    tensor = torch.eye(3).to_sparse()

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(tensor)


def test_meta_tensor_rejected():

    tensor = torch.empty(
        3,
        device="meta",
    )

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(tensor)


def test_numpy_array_copy():

    array = np.arange(5)

    assert fingerprint_state(array) == (
        fingerprint_state(array.copy())
    )


def test_numpy_array_change():

    array = np.arange(5)

    original = fingerprint_state(array)

    array[0] = 100

    assert fingerprint_state(array) != original


def test_numpy_dtype_change():

    first = np.ones(
        3,
        dtype=np.float32,
    )

    second = first.astype(np.float64)

    assert fingerprint_state(first) != (
        fingerprint_state(second)
    )


def test_numpy_scalar():

    assert len(
        fingerprint_state(np.float32(1.5))
    ) == 64


def test_numpy_object_array_rejected():

    array = np.array(
        [object()],
        dtype=object,
    )

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(array)


def test_python_rng_state():

    import random

    state = random.getstate()

    assert len(fingerprint_state(state)) == 64


def test_numpy_rng_state():

    assert len(
        fingerprint_state(
            np.random.get_state()
        )
    ) == 64


def test_torch_rng_state():

    assert len(
        fingerprint_state(
            torch.get_rng_state()
        )
    ) == 64


def test_unsupported_object():

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(object())


def test_unsupported_callable():

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(lambda: None)


def test_unsupported_mapping_key():

    with pytest.raises(UnsupportedStateError):

        fingerprint_state({
            (1, 2): "value",
        })


def test_cyclic_list():

    state = []

    state.append(state)

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(state)


def test_cyclic_dictionary():

    state = {}

    state["self"] = state

    with pytest.raises(UnsupportedStateError):

        fingerprint_state(state)


def test_shared_noncyclic_object():

    values = [1, 2, 3]

    state = {
        "a": values,
        "b": values,
    }

    assert len(fingerprint_state(state)) == 64


def test_torch_dtype():

    assert fingerprint_state(
        torch.float32
    ) != fingerprint_state(
        torch.float64
    )


def test_torch_device():

    assert fingerprint_state(
        torch.device("cpu")
    ) != fingerprint_state(
        torch.device("cuda:0")
    )