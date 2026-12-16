"""Campaign acceptance must reject incomplete or substituted evidence."""

from copy import deepcopy

import pytest

from experiments.day9_benchmark import make_config, plan_cases
from experiments.day9_performance import pending_ids
from experiments.day11_diagnosis import campaign_acceptance


@pytest.fixture
def campaign():
    config = make_config("cpu", "standard", {"detectors": ["v3", "v5"]})
    planned = pending_ids(config)
    raw = [{"experiment_id": case.experiment_id, "status": "completed"} for case in plan_cases(config)]
    timed = [{"experiment_id": key, "status": "completed"} for key in planned["performance"]]
    replay = [{"experiment_id": key, "status": "completed", "boundary_correct": True}
              for key in planned["replay"]]
    return config, raw, timed, replay


def test_complete_campaign_requires_the_exact_roster(campaign):
    result = campaign_acceptance(*campaign)
    assert result["complete"]
    assert result["coverage"]["diagnosis"]["completed"] == 400
    assert result["coverage"]["performance"]["completed"] == 24
    assert result["coverage"]["replay"]["completed"] == 24
    assert campaign_acceptance(*campaign[:3])["complete"]


@pytest.mark.parametrize("section", [1, 2, 3])
@pytest.mark.parametrize("fault", ["empty", "missing", "duplicate", "substituted", "error", "skipped"])
def test_partial_or_substituted_trials_are_rejected(campaign, section, fault):
    config, raw, timed, replay = deepcopy(campaign)
    rows = (None, raw, timed, replay)[section]
    if fault == "empty":
        rows.clear()
    elif fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[0] = dict(rows[1])
    elif fault == "substituted":
        rows[0]["experiment_id"] = "unexpected-case"
    else:
        rows[0]["status"] = fault
    assert not campaign_acceptance(config, raw, timed, replay)["complete"]


def test_completed_replay_with_wrong_boundary_is_rejected(campaign):
    campaign[3][0]["boundary_correct"] = False
    result = campaign_acceptance(*campaign)
    assert result["coverage"]["replay"]["completed"] == 24
    assert not result["complete"]
