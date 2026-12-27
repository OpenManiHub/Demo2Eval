from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from demo2eval.adapters.backends.asyncsim import AsyncEvaluation
from demo2eval.simulation.policy_timing import RequestAudit, audit_continuous, audit_synchronous


@pytest.mark.parametrize(
    ("steps", "capture_ticks", "accepted"),
    [
        ([(110_000_000, 120_000_000)], [0.020, 0.030], True),
        ([(210_000_000, 220_000_000)], [0.020, 0.030], False),
        ([(110_000_000, 120_000_000)], [0.020, 0.020], False),
    ],
    ids=("overlap-and-skew", "no-overlap", "same-native-frame"),
)
def test_async_uses_actual_native_step_and_camera_timestamps(steps, capture_ticks, accepted):
    nominal = [0.020, 0.030] if capture_ticks[0] != capture_ticks[1] else [0.020, 0.020]
    cameras = ("camera.left.rgb", "camera.right.rgb")
    ticks = dict(zip(cameras, ({1: value} for value in capture_ticks), strict=True))
    delivery = SimpleNamespace(
        workers=cameras,
        ticks=ticks,
        proof=lambda: {"independent_workers": True, "late_frames": {}},
    )
    result = {
        "audit": {
            "manimux_events": [
                {
                    "kind": "inference_submitted",
                    "request_seq": 1,
                    "policy_snapshot_id": 0,
                    "request_simulation_s": 0.05,
                    "request_wall_ns": 100_000_000,
                },
                {
                    "kind": "inference_response",
                    "request_seq": 1,
                    "finished_time_ns": 200_000_000,
                    "inference_ms": 98,
                },
                {"kind": "virtual_response", "request_seq": 1},
            ],
            "snapshots": [
                {
                    "snapshot_ts": 0.05,
                    "selections": [
                        {"stream": stream, "seq": 1, "capture_ts": ts, "available_ts": 0.045}
                        for stream, ts in zip(cameras, nominal, strict=True)
                    ],
                }
            ],
        }
    }
    proof = audit_continuous(result, SimpleNamespace(rows=steps), delivery, 0.001)
    assert proof["passed"] is accepted
    assert proof["invalid_policy_inputs"] == 0


def test_synchronous_requires_each_delivered_response_to_freeze_physics():
    wait = {
        "kind": "synchronous_inference_wait",
        "request_seq": 1,
        "simulation_before_wait_s": 0.05,
        "simulation_after_wait_s": 0.05,
        "response_delay_ns": 0,
        "measured_delay_ns": 45_000_000,
    }
    events = [wait, {"kind": "virtual_response", "request_seq": 1}]
    result = {"audit": {"manimux_events": events}}
    assert audit_synchronous(result) == {
        "completed_inferences": 1,
        "frozen_waits": 1,
        "passed": True,
    }
    wait["simulation_after_wait_s"] += 0.001
    assert not audit_synchronous(result)["passed"]


def test_request_audit_owns_first_payload_and_selects_actual_snapshot():
    pixels = np.ones((2, 3, 3), dtype=np.uint8)
    observation = SimpleNamespace(frames={"head": SimpleNamespace(data=pixels)})
    prepared = SimpleNamespace(request_seq=1, observation=observation)
    runtime = SimpleNamespace(
        adapter=SimpleNamespace(prepare_request=lambda _: prepared),
        _snapshot_audit=[{}, {}],
        _timeline_origin_ns=500,
        _timeline_now_ns=50_000_500,
    )
    receipt = RequestAudit(runtime)
    assert runtime.adapter.prepare_request(object()) is prepared
    pixels[:] = 2
    events = [{"kind": "inference_submitted", "request_seq": 1}]
    receipt.attach({"audit": {"manimux_events": events}})
    assert events[0]["policy_snapshot_id"] == 1
    assert events[0]["request_simulation_s"] == pytest.approx(0.05)
    assert events[1]["frames"]["head"]["shape"] == [2, 3, 3]
    np.testing.assert_array_equal(receipt.first_frames["head"], np.ones_like(pixels))


def test_paired_timing_options_keep_existing_config_and_reject_mixed_semantics(tmp_path):
    settings = {"source": tmp_path, "controller_python": Path("python")}
    legacy = AsyncEvaluation(**settings).model_dump(mode="json")
    assert {"manimux_source", "response_timing", "audit_native_timing"}.isdisjoint(legacy)
    with pytest.raises(ValidationError, match="Serial with Direct"):
        AsyncEvaluation(**settings, algorithm="async", audit_native_timing=True)
    with pytest.raises(ValidationError, match="zero simulated delay"):
        AsyncEvaluation(**settings, response_timing="synchronous_wait", camera_delay_s=0.02)


def test_measured_clock_has_no_second_delay_or_continuous_audit(tmp_path):
    settings = dict(source=tmp_path, controller_python=Path("python"), response_timing="measured")
    assert AsyncEvaluation(**settings).uses_native_timing
    for conflict in (
        {"response_delay_s": 0.1},
        {"response_delay_frames": 1},
        {"audit_native_timing": True},
    ):
        with pytest.raises(ValidationError, match="Measured waiting"):
            AsyncEvaluation(**settings, **conflict)


def test_measured_delivery_preserves_each_wait_and_rounds_to_physics_tick():
    from demo2eval.simulation.policy_timing import audit_measured

    events = []
    for seq, delay in enumerate([12_200_000, 18_900_000], 1):
        start = seq * 100_000_000
        events.extend(
            [
                dict(
                    kind="measured_response_scheduled",
                    request_seq=seq,
                    request_simulation_ns=start,
                    ready_simulation_ns=start + delay,
                    request_wall_ns=start + 200,
                    received_wall_ns=start + 200 + delay,
                    simulation_before_wait_s=0.1,
                    simulation_after_wait_s=0.1,
                    measured_delay_ns=delay,
                    response_delay_ns=delay,
                ),
                dict(
                    kind="inference_submitted",
                    request_seq=seq,
                    request_time_ns=start,
                    request_wall_ns=start + 200,
                ),
                dict(
                    kind="virtual_response",
                    request_seq=seq,
                    timing_mode="measured",
                    response_delay_ns=delay,
                    simulation_finished_ns=start + delay + 100_000,
                ),
            ]
        )

    def check(rows):
        return audit_measured({"audit": {"manimux_events": rows}}, 0.001)["accepted"]

    assert check(events)
    assert not check([*events, events[-1]])
    assert not check(events[1:])
    first = {"kind": "plan_committed", "request_seq": 1}
    last = {"kind": "plan_committed", "request_seq": 2}
    assert check([*events[:3], first, *events[3:], last])
    assert check([*events[:-1], first])
    assert not check([*events[:-1], last])
    assert not check([*events[:-1], last, events[-1]])
    assert not check([*events, last, last])
    assert not check(events[:2] + events[3:])
    assert not check([events[0], {**events[1], "request_wall_ns": 0}, *events[2:]])
    for key, value in (
        ("response_delay_ns", 0),
        ("simulation_finished_ns", 218_899_999),
        ("simulation_finished_ns", 220_000_000),
    ):
        assert not check([*events[:-1], {**events[-1], key: value}])
    assert not check([{**events[0], "simulation_after_wait_s": 0.2}, *events[1:]])
