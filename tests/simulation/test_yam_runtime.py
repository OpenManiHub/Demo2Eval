import runpy
from pathlib import Path

import pytest

yam = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/evaluate_yam.py"))


@pytest.mark.parametrize("task", yam["TASKS"])
@pytest.mark.parametrize(("model", "horizon"), [("pi05", 50), ("xr1", 30)])
def test_archive_clocks_and_policy_windows(tmp_path, task, model, horizon):
    policy = yam["endpoint"](task, model, "ws://localhost:8000", tmp_path)
    assert policy["max_chunk_steps"] == horizon
    assert policy["target_interpolation"] == "direct"
    assert policy["control_hz"] == 30
    if model == "xr1":
        binding = policy["manimux"]
        assert binding["action_format"] == "native"
        assert binding["adapter"]["camera_map"] == policy["camera_map"]

    def config(mode):
        return yam["timing"](task, model, mode, tmp_path, tmp_path, Path("python"))

    fixed = config("fixed")
    measured = config("measured")
    sync = config("synchronous_wait")
    assert fixed["continuous_manimux"] == sync["continuous_manimux"] == str(tmp_path)
    assert "continuous_manimux" not in measured
    assert fixed["response_delay_s"] > 0
    assert sync["response_delay_s"] == measured["response_delay_s"] == 0
    assert "camera_capture_phase_s" not in sync
    for clock in (fixed, measured):
        phases = clock["camera_capture_phase_s"]
        assert set(phases) == set(policy["camera_map"].values())
        assert len(set(phases.values())) == 3
        assert min(phases.values()) == 0
        assert max(phases.values()) < clock["camera_delay_s"] == 1 / 30
    for clock in (sync, fixed, measured):
        assert clock["chunk_steps"] == min(32, horizon)
        assert clock["algorithm"] == "serial"
        assert clock["executor"]["type"] == "direct"


def test_partial_run_only_passes_its_explicit_diagnostic(tmp_path):
    report = tmp_path / "evaluation.yaml"
    report.write_text(
        "accepted: false\ncomplete: false\ninterface_accepted: true\n"
        "timing: {servo_commands: 30}\ncontinuous_timing: {passed: true}\n"
    )
    check = yam["check_result"]
    check(tmp_path, "fixed", 30)
    for steps in (None, 31):
        with pytest.raises(SystemExit):
            check(tmp_path, "fixed", steps)
    report.write_text(report.read_text().replace("passed: true", "passed: false"))
    with pytest.raises(SystemExit):
        check(tmp_path, "fixed", 30)


def test_xr1_checks_the_same_identity_before_and_during_rollout(monkeypatch, tmp_path):
    import json
    import subprocess

    policy = yam["endpoint"]("clock", "xr1", "ws://localhost:8000", tmp_path)
    expected = policy["manimux"]["expected_backend"]["model"]
    assert expected == {"policy_name": "Xiaomi_Robotics_1", "output_format": "packed_ee_delta"}
    metadata = {}
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: json.dumps(metadata))
    for bad in ({}, {"policy_name": "other"}, {"output_format": "xpolicylab"}):
        metadata = {**expected, **bad} if bad else {}
        with pytest.raises(ValueError, match="packed_ee_delta"):
            yam["check_xr1"](Path("python"), tmp_path, policy["url"])
    metadata = dict(expected, action_horizon=30)
    yam["check_xr1"](Path("python"), tmp_path, policy["url"])
