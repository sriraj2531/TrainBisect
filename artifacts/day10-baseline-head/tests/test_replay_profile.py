from experiments.day10_replay_profile import (
    profile_once,
    summarize,
)


def test_empty_timing_summary():

    result = summarize([])

    assert result["count"] == 0
    assert result["total_ms"] == 0.0


def test_timing_summary():

    result = summarize(
        [0.001, 0.002, 0.003]
    )

    assert result["count"] == 3
    assert result["total_ms"] == 6.0
    assert result["median_ms"] == 2.0


def test_replay_profile_boundary():

    result = profile_once()

    assert result["verified"] is True
    assert result["first_failing_step"] == 73
    assert result["last_healthy_step"] == 72
    assert result["boundary_error"] == 0


def test_replay_profile_components():

    result = profile_once()

    components = result["components"]

    for name in (
        "checkpoint_lookup",
        "context_construction",
        "checkpoint_restore",
        "restore_total",
        "replay_execution",
    ):

        assert components[name]["count"] > 0

        assert (
            components[name]["total_ms"] >= 0
        )


def test_independent_verification():

    result = profile_once()

    assert result["verification_steps"] == 73

    assert result["verification_ms"] >= 0


def test_cached_replay_boundary():

    result = profile_once(
        cache_entries=4
    )

    assert result["verified"] is True

    assert result["first_failing_step"] == 73

    assert result["last_healthy_step"] == 72

    assert result["boundary_error"] == 0


def test_cached_and_uncached_replay_parity():

    uncached = profile_once(
        cache_entries=0
    )

    cached = profile_once(
        cache_entries=4
    )

    for key in (
        "first_failing_step",
        "last_healthy_step",
        "iterations",
        "replay_invocations",
        "replayed_steps",
        "verification_steps",
        "verified",
    ):

        assert cached[key] == uncached[key]


def test_cached_replay_has_hits():

    result = profile_once(
        cache_entries=4
    )

    assert result["cache"]["hits"] > 0

    assert result["cache"]["misses"] > 0


def test_replay_cache_budget():

    result = profile_once(
        cache_entries=4,
        cache_bytes=1,
    )

    assert result["verified"] is True

    assert result["cache"]["entries"] == 0

    assert (
        result["cache"]["estimated_bytes"] == 0
    )