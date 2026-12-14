"""Tests for structured replay performance evidence."""

import json
import math
from dataclasses import FrozenInstanceError

import pytest

from trainbisect.replay_performance import (
    ReplayPerformance,
)

from trainbisect.replay_strategy import (
    ReplayCostModel,
    select_strategy,
)


def create_performance(**options):

    values = {
        "requested_strategy": "auto",
        "selected_strategy": "sequential",
        "checkpoint_restorations": 1,
        "replayed_steps": 73,
        "localization_duration_ms": 100.0,
        "anchored_verification_completed": True,
        "verified": True,
        "status": "verified",
    }

    values.update(options)

    return ReplayPerformance(**values)


def test_default_performance():

    performance = ReplayPerformance(
        requested_strategy="binary"
    )

    assert performance.schema_version == 1
    assert performance.status == "unavailable"
    assert not performance.verified


def test_unavailable_measurements():

    performance = ReplayPerformance(
        requested_strategy="auto"
    )

    assert performance.checkpoint_restorations is None
    assert performance.replayed_steps is None
    assert performance.cache_hits is None
    assert performance.localization_duration_ms is None


def test_zero_measurements_preserved():

    performance = create_performance(
        cache_hits=0,
        cache_misses=0,
        cache_evictions=0,
    )

    payload = performance.to_dict()

    assert payload["cache_hits"] == 0
    assert payload["cache_misses"] == 0
    assert payload["cache_evictions"] == 0


def test_verified_performance():

    performance = create_performance()

    assert performance.verified
    assert performance.status == "verified"

    assert (
        performance.checkpoint_restorations == 1
    )

    assert performance.replayed_steps == 73


def test_immutable_performance():

    performance = create_performance()

    with pytest.raises(FrozenInstanceError):

        performance.replayed_steps = 100


def test_strategy_decision_conversion():

    decision = select_strategy(
        target_step=73,
        checkpoint_interval=10,
        cost_model=ReplayCostModel(
            restore_ms=8.0,
            step_ms=1.0,
        ),
        requested="auto",
    )

    performance = ReplayPerformance.from_decision(
        decision,
        checkpoint_restorations=1,
        replayed_steps=73,
        localization_duration_ms=100.0,
        anchored_verification_completed=True,
        verified=True,
        status="verified",
    )

    assert performance.requested_strategy == "auto"

    assert (
        performance.selected_strategy == "sequential"
    )

    assert (
        performance.selection_reason == decision.reason
    )

    assert (
        performance.estimated_binary_cost_ms
        == decision.binary_cost_ms
    )

    assert (
        performance.estimated_sequential_cost_ms
        == decision.sequential_cost_ms
    )


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_valid_requested_strategies(strategy):

    performance = ReplayPerformance(
        requested_strategy=strategy
    )

    assert performance.requested_strategy == strategy


def test_invalid_requested_strategy():

    with pytest.raises(ValueError):

        ReplayPerformance(
            requested_strategy="unsupported"
        )


def test_invalid_selected_strategy():

    with pytest.raises(ValueError):

        create_performance(
            selected_strategy="unsupported"
        )


def test_auto_cannot_be_selected_strategy():

    with pytest.raises(ValueError):

        create_performance(
            selected_strategy="auto"
        )


@pytest.mark.parametrize(
    "field",
    [
        "checkpoint_restorations",
        "replayed_steps",
        "cache_hits",
        "cache_misses",
        "cache_evictions",
    ],
)
def test_negative_counts_rejected(field):

    with pytest.raises(ValueError):

        create_performance(
            **{field: -1}
        )


@pytest.mark.parametrize(
    "value",
    [True, 1.5, "10"],
)
def test_invalid_count_types(value):

    with pytest.raises(ValueError):

        create_performance(
            replayed_steps=value
        )


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_duration(value):

    with pytest.raises(ValueError):

        create_performance(
            localization_duration_ms=value
        )


@pytest.mark.parametrize(
    "field",
    [
        "estimated_binary_cost_ms",
        "estimated_sequential_cost_ms",
    ],
)
def test_invalid_estimated_cost(field):

    with pytest.raises(ValueError):

        create_performance(
            **{field: math.inf}
        )


def test_verification_status_mismatch():

    with pytest.raises(ValueError):

        create_performance(
            verified=False
        )


def test_verified_requires_anchor():

    with pytest.raises(ValueError):

        create_performance(
            anchored_verification_completed=False
        )


def test_verified_requires_selected_strategy():

    with pytest.raises(ValueError):

        create_performance(
            selected_strategy=None
        )


def test_unsupported_schema_version():

    with pytest.raises(ValueError):

        create_performance(
            schema_version=2
        )


def test_inconclusive_performance():

    performance = ReplayPerformance(
        requested_strategy="auto",
        selected_strategy="sequential",
        status="replay_budget_exhausted",
        note="Replay budget exhausted",
    )

    assert not performance.verified

    assert (
        performance.status
        == "replay_budget_exhausted"
    )

    assert performance.replayed_steps is None


def test_json_serialization():

    performance = create_performance(
        cache_hits=2,
        cache_misses=1,
        cache_evictions=0,
    )

    payload = performance.to_dict()

    encoded = json.dumps(
        payload,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded == payload