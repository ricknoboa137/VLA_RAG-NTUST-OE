"""The study file is checked against the base protocol and the layer, and fully hashed."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from carma_metaworld.study import STUDY_FILE, demo_positions, load_study, study_hash


def _write(tmp_path: Path, study: dict) -> Path:
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(study), encoding="utf-8")
    return path


def test_the_committed_study_loads() -> None:
    study = load_study()
    assert study["base_protocol"]["hash"] == "006181150b97"
    assert set(study["layer"]["conditions"]) >= {"carma", "no_memory", "gain_threshold"}


def test_a_changed_base_protocol_is_refused(tmp_path: Path) -> None:
    study = yaml.safe_load(STUDY_FILE.read_text(encoding="utf-8"))
    study["base_protocol"]["hash"] = "000000000000"
    with pytest.raises(ValueError, match="hashes to"):
        load_study(_write(tmp_path, study))


def test_conditions_must_match_the_layer_code(tmp_path: Path) -> None:
    study = yaml.safe_load(STUDY_FILE.read_text(encoding="utf-8"))
    study["layer"]["conditions"]["carma"][1]["ask_budget"] = 3
    with pytest.raises(ValueError, match="differ from"):
        load_study(_write(tmp_path, study))


def test_the_hash_covers_layer_parameters_fitted_values_and_the_base() -> None:
    study = load_study()
    fitted = {"calibration": {"intercept": -2.0, "slope": 9.0}}
    h = study_hash(study, fitted, "006181150b97")
    assert len(h) == 12 and h == study_hash(copy.deepcopy(study), dict(fitted), "006181150b97")
    changed = copy.deepcopy(study)
    changed["cost_model"]["memory_risk"] = 0.4
    assert study_hash(changed, fitted, "006181150b97") != h
    assert (
        study_hash(study, {"calibration": {"intercept": -2.0, "slope": 9.1}}, "006181150b97") != h
    )
    assert study_hash(study, fitted, "111111111111") != h


def test_demo_positions_are_one_based_and_inclusive() -> None:
    assert demo_positions(26, 28) == [25, 26, 27]
    with pytest.raises(ValueError):
        demo_positions(0, 3)
