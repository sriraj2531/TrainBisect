"""Tests for the experiment registry."""

import pytest

from backend.registry import (
    ExperimentRegistry,
    UnsupportedExperimentError,
    create_default_registry,
)

from examples.root_cause_demo import create_context


def test_register_experiment():
    registry = ExperimentRegistry()

    registry.register("demo", create_context)

    assert registry.list_experiments() == ["demo"]


def test_get_registered_factory():
    registry = ExperimentRegistry()

    registry.register("demo", create_context)

    factory = registry.get_factory("demo")

    assert factory is create_context


def test_unknown_experiment():
    registry = ExperimentRegistry()

    with pytest.raises(UnsupportedExperimentError):
        registry.get_factory("unknown")


def test_duplicate_registration():
    registry = ExperimentRegistry()

    registry.register("demo", create_context)

    with pytest.raises(ValueError):
        registry.register("demo", create_context)


def test_empty_experiment_identifier():
    registry = ExperimentRegistry()

    with pytest.raises(ValueError):
        registry.register("", create_context)


def test_invalid_context_factory():
    registry = ExperimentRegistry()

    with pytest.raises(TypeError):
        registry.register("demo", None)


def test_experiments_are_sorted():
    registry = ExperimentRegistry()

    registry.register("z-demo", create_context)
    registry.register("a-demo", create_context)

    assert registry.list_experiments() == [
        "a-demo",
        "z-demo",
    ]


def test_default_registry():
    registry = create_default_registry()

    assert "root-cause-demo" in registry.list_experiments()


def test_factory_creates_independent_contexts():
    registry = create_default_registry()

    factory = registry.get_factory("root-cause-demo")

    first = factory()
    second = factory()

    assert first is not second
    assert first.model is not second.model
    assert first.optimizer is not second.optimizer
    assert first.detector is not second.detector
    assert first.adapter is not second.adapter