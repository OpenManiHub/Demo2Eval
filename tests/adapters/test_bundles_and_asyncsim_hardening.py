"""Unit tests for deployment bundle path/render/ledger handling and AsyncSim edge cases."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml

from demo2eval.adapters.backends import asyncsim as asyncsim_module
from demo2eval.adapters.backends import bundle as bundle_module
from demo2eval.cli import bundles as cli_bundles
from demo2eval.domain.contracts import (
    AssetSpec,
    InstanceSpec,
    Pose,
    SceneSpec,
    SensorSpec,
    TaskSpec,
)
from demo2eval.runtime import artifacts
from demo2eval.simulation import audit as audit_module


def _minimal_scene(tmp_path: Path) -> SceneSpec:
    claim = {"kind": "estimated", "source": "test"}
    box = AssetSpec(
        name="cube",
        shape="box",
        dimensions_m=(0.05, 0.05, 0.05),
        color_rgb=(0.5, 0.5, 0.5),
        dynamic=False,
        provenance=claim,
    )
    return SceneSpec(
        version="scene-1",
        case="demo",
        world_frame="world",
        robots=(),
        sensors=(
            SensorSpec(
                name="top",
                kind="rgb",
                resolution=(64, 48),
                intrinsics=(50.0, 50.0, 32.0, 24.0),
                pose=Pose(position_m=(0.0, 0.0, 1.0)),
                provenance=claim,
            ),
        ),
        assets=(box,),
        instances=(
            InstanceSpec(name="cube_0", asset="cube", pose=Pose()),
            InstanceSpec(name="bin_0", asset="cube", pose=Pose(position_m=(0.2, 0.0, 0.0))),
        ),
        task=TaskSpec(
            name="demo_task",
            kind="contain",
            objects=("cube_0",),
            container="bin_0",
            timeout_s=1.0,
        ),
    )


def test_validate_installation_accepts_symlinked_install_root(tmp_path, monkeypatch):
    real_root = tmp_path / "real_runtime"
    real_root.mkdir()
    link_root = tmp_path / "symlink_runtime"
    link_root.symlink_to(real_root)

    scene_path = real_root / "scenes" / "demo_task.yaml"
    scene_path.parent.mkdir(parents=True)
    scene_path.write_text("placeholder")
    robot_path = real_root / "bundle" / "assets" / "demo" / "robot" / "bot.usd"
    robot_path.parent.mkdir(parents=True)
    robot_path.write_text("placeholder")

    # Simulate an installation.yaml written via an unresolved symlink path.
    (real_root / "installation.yaml").write_text(
        yaml.safe_dump(
            {
                "case": "demo",
                "scene": str(link_root / "scenes" / "demo_task.yaml"),
                "robot_asset": str(link_root / "bundle" / "assets" / "demo" / "robot" / "bot.usd"),
                "observation_hz": 25.0,
                "camera_hz": 25.0,
                "execution_profile": "policy",
            }
        )
    )
    (real_root / "bundle" / "bundle.yaml").write_text(
        yaml.safe_dump({"cases": {"demo": {"scene": "cases/demo/scene.yaml"}}})
    )

    scene = _minimal_scene(tmp_path)
    layout_path = (
        real_root / "Assets" / "Eval_Layout" / "RoboDojo" / "demo2eval" / "0" / "demo_task_0.json"
    )
    layout_path.parent.mkdir(parents=True)
    layout_path.write_text(json.dumps(bundle_module.scene_layout(scene)))
    (real_root / "env_cfg" / "camera").mkdir(parents=True)
    (real_root / "env_cfg" / "sim").mkdir(parents=True)
    (real_root / "env_cfg" / "demo2eval.yml").write_text(
        yaml.safe_dump({"observation": {"collect_freq": 25.0}})
    )
    (real_root / "env_cfg" / "camera" / "demo_task.yml").write_text(
        yaml.safe_dump({"default_frequency": 25.0})
    )
    (real_root / "env_cfg" / "sim" / "demo2eval.yml").write_text(
        yaml.safe_dump({"dt": scene.physics_dt_s, "decimation": 1, "render_interval": 10})
    )
    monkeypatch.setattr(bundle_module, "read_contract", lambda *_args, **_kw: scene)
    monkeypatch.setattr(bundle_module, "load_scene", lambda *_args, **_kw: scene)

    installed = bundle_module.validate_installation(real_root, scene_path, robot_path)
    assert installed["case"] == "demo"


@pytest.fixture
def bundle_source(tmp_path):
    scene = _minimal_scene(tmp_path)
    assert scene.render is None
    scene_file = tmp_path / "scene.yaml"
    scene_file.write_text(yaml.safe_dump(scene.model_dump(mode="json"), sort_keys=False))
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    robot_usd = robot_dir / "bot.usd"
    robot_usd.write_bytes(b"usd")
    bg_file = tmp_path / "bg.npz"
    bg_file.write_bytes(b"npz")
    source_file = tmp_path / "bundle_source.yaml"
    source_file.write_text(
        yaml.safe_dump(
            {
                "version": "dojo-bundle-source-1",
                "name": "demo-bundle",
                "cases": {
                    "demo": {
                        "scene": "scene.yaml",
                        "robot_asset": "robot/bot.usd",
                        "robot_dependencies": [],
                        "background": "bg.npz",
                        "background_classes": ["table"],
                        "observation_hz": 25.0,
                        "camera_hz": 25.0,
                        "frequency_basis": "unit-test",
                    }
                },
            }
        )
    )

    return source_file


def test_bundle_create_with_background_initializes_missing_render_spec(tmp_path, bundle_source):
    out = tmp_path / "bundle_out"
    manifest = bundle_module.create(bundle_source, out, project=tmp_path)
    assert "demo" in manifest["cases"]
    packaged = yaml.safe_load((out / "cases" / "demo" / "scene.yaml").read_text())
    assert packaged["render"]["renderer"] == "RayTracedLighting"
    assert packaged["render"]["neural_background"]["backend"] == "isolated-gsplat"


def test_bundle_snapshot_uses_workbench_even_with_reference_ledger(
    tmp_path, bundle_source, monkeypatch
):
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "ledger.sqlite").touch()
    (ref / "report.yaml").write_text(
        yaml.safe_dump(
            {
                "accepted": True,
                "pose_injections_after_reset": 0,
                "object_binding_audit": {"valid": True},
                "task_result": {"success": True},
            }
        )
    )
    source = yaml.safe_load(bundle_source.read_text())
    source["cases"]["demo"].update(
        reference_run="ref",
        reference_kind="conformance",
        reference_ledger="ref/ledger.sqlite",
        evidence_run="run",
    )
    bundle_source.write_text(yaml.safe_dump(source))

    def identity(store, root, *args, **kwargs):
        assert root == ref
        return {"case": "demo", "scene_sha256": bundle_module.digest(tmp_path / "scene.yaml")}

    captured = []

    def snapshot(source, staging, ledger, **kwargs):
        staging.mkdir()
        captured.append(ledger)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(artifacts, "reference_identity", identity)
    monkeypatch.setattr(bundle_module, "snapshot", snapshot)
    monkeypatch.setattr(bundle_module, "freeze_runtime", lambda *_: None)
    cli_bundles.dispatch(
        SimpleNamespace(
            bundle_operation="create",
            source=bundle_source,
            output=tmp_path / "out",
            robodojo=tmp_path / "robodojo",
            timing_profile=None,
            policy_adapter=[],
            workbench=tmp_path / "custom_wb",
        )
    )
    assert captured == [tmp_path / "custom_wb/ledger.sqlite"]


@pytest.mark.parametrize("samples", [0, 1])
def test_asyncsim_reset_discards_previous_episode(tmp_path, monkeypatch, samples):
    robot = SimpleNamespace(
        name="left", actuators=(), gravity_compensation_mode="none", gripper_limiter=None
    )
    spec = _minimal_scene(tmp_path).model_copy(update={"robots": (robot,)})
    policy_cfg = tmp_path / "policy.yaml"
    policy_cfg.write_text(
        yaml.safe_dump(
            {
                "name": "test-policy",
                "url": "ws://127.0.0.1:19999",
                "action_format": "chunk",
                "target_interpolation": "direct",
                "control_hz": 25.0,
                "instruction": "do task",
                "camera_map": {"top": "top"},
            }
        )
    )
    monkeypatch.setenv("DEMO2EVAL_POLICY_CONFIG", str(policy_cfg))
    monkeypatch.setenv("DEMO2EVAL_RECORD_VIDEO", "0")

    audit_instances = []

    class _FakePhysicsAudit:
        def __init__(self, _env):
            self.writes = []
            self.binding_report = {"valid": True}
            self.closed = False
            audit_instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(audit_module, "PhysicsAudit", _FakePhysicsAudit)
    monkeypatch.setattr(
        asyncsim_module,
        "_initial_readback",
        lambda _env, _out: {"initial_body_poses": {}, "initial_cameras": {}},
    )
    monkeypatch.setattr(asyncsim_module, "stream_profile", lambda *_a, **_kw: object())
    monkeypatch.setattr(
        asyncsim_module,
        "audit_timing",
        lambda *_a, **_kw: {"accepted": False},
    )

    reset_handlers = []

    @dataclass
    class Command:
        groups: dict

    class _FakeRuntime:
        def set_command_handlers(self, dims, apply, release):
            self.apply = apply

        def set_physics_handler(self, handler):
            self.step = handler

        def add_reset_handler(self, handler):
            reset_handlers.append(handler)

    class _FakeBinding:
        def __init__(self):
            self.runtime = _FakeRuntime()
            self.actions = SimpleNamespace(
                canonical_mapper=SimpleNamespace(
                    group_dims={"left": 2}, control_target=lambda c: None
                ),
                complete_step=lambda dt: None,
            )
            self.sensors = SimpleNamespace(stream_extractors={}, on_vision_snapshot=None)

    class _FakeLoop:
        def __init__(self, runtime, **_kw):
            self.runtime = runtime

        def run_forever(self, *, on_started):
            on_started()
            for commands in ([1.5, 1.5], [0.5] * samples):
                for handler in reset_handlers:
                    handler()
                for opening in commands:
                    self.runtime.apply(Command({"left": (0.0, opening)}))
                    for _ in range(round(0.04 / spec.physics_dt_s)):
                        self.runtime.step(0, spec.physics_dt_s)

        def request_stop(self):
            pass

    class _FakeTransportThread:
        uri = "ws://127.0.0.1:19998"

        def __init__(self, _transport):
            pass

        def start(self):
            pass

        def close(self):
            pass

    joint = [SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros(1)))]
    key = SimpleNamespace(
        joint_names=["joint"],
        data=SimpleNamespace(
            joint_pos=joint, joint_pos_target=joint, joint_vel=joint, applied_torque=joint
        ),
    )
    body = SimpleNamespace(
        position=np.zeros(3),
        quaternion_xyzw=np.array([0, 0, 0, 1]),
        linear_velocity=np.zeros(3),
        angular_velocity=np.zeros(3),
    )
    fake_env = SimpleNamespace(
        spec=spec,
        apply_targets=lambda groups: None,
        step_lim=25,
        device="cpu",
        use_fabric=False,
        physics_interface=SimpleNamespace(get_overwrite_gpu_setting=lambda: -1),
        obs_manager=SimpleNamespace(render_for_capture=lambda: None, get_obs=lambda: []),
        robot_manager=SimpleNamespace(
            robot_list=[SimpleNamespace(arm_name="left", arm_joint_indices=[0])], robot_key=[key]
        ),
        capture_manager=SimpleNamespace(sensor_report={}),
        sim_step=lambda render=True: None,
        close=lambda: None,
        bodies=lambda names: {name: body for name in names},
    )

    for name, attrs in (
        ("omni", {}),
        (
            "omni.physx",
            {
                "get_physx_interface": lambda: SimpleNamespace(
                    get_overwrite_gpu_setting=lambda: -1,
                    overwrite_gpu_setting=lambda _v: None,
                )
            },
        ),
        ("async_benchmark", {}),
        (
            "async_benchmark.robodojo_runtime",
            {"build_robodojo_runtime": lambda _e, _p: _FakeBinding()},
        ),
        ("async_server", {}),
        ("async_server.robodojo", {"create_async_robodojo_env": lambda _cfg, _app: fake_env}),
        ("async_server.runtime", {"SimulatorLoop": _FakeLoop}),
        ("async_server.server", {"AsyncSimServer": lambda loop, **_kw: object()}),
        (
            "async_server.transport",
            {
                "WebSocketTransport": lambda *_a, **_kw: object(),
                "WebSocketTransportThread": _FakeTransportThread,
            },
        ),
    ):
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, mod)

    output = tmp_path / "out" / "report.yaml"
    output.parent.mkdir(parents=True)

    class _FakeProc:
        returncode = 0

        def wait(self, timeout=None):
            del timeout
            return 0

    def fake_spawn(argv, **_kw):
        del argv
        (output.parent / "controller.json").write_text(
            json.dumps(
                {
                    "asyncsim_result": {
                        "state": "running",
                        "result": {"evaluation_steps": 0, "videos": []},
                    },
                    "asyncsim_metrics": {"runtime": {"ticks": 0, "streams": {}, "commands": {}}},
                    "audit": {"snapshots": [], "manimux_events": []},
                    "accepted_plans": 0,
                    "rejected_plans": 0,
                    "inference_time_s": 0.0,
                }
            )
        )
        return _FakeProc()

    monkeypatch.setattr(asyncsim_module, "spawn_process", fake_spawn)
    monkeypatch.setattr(asyncsim_module, "terminate_process", lambda _p: None)

    settings = asyncsim_module.AsyncEvaluation(
        source=tmp_path,
        controller_python=Path(sys.executable),
        camera_delay_s=0.04,
        control_hz=25.0,
    )
    cfg = SimpleNamespace(
        eval_cfg=SimpleNamespace(
            observation=SimpleNamespace(collect_freq=25.0), update=lambda _: None
        ),
        sim=SimpleNamespace(),
    )

    asyncsim_module.evaluate(
        object(),
        cfg,
        tmp_path,
        spec,
        output,
        settings=settings,
        station=None,
        close_resources=lambda closers, _err: [c() for c in closers],
    )

    report = yaml.safe_load(output.read_text())
    assert len(audit_instances) == 2
    assert audit_instances[0].closed
    assert audit_instances[1].closed
    expected = 0.0 if samples else None
    assert report["arm_tracking"]["rmse_rad"] == expected
    assert report["arm_tracking"]["max_abs_rad"] == expected
    group = report["gripper_command_audit"]["groups"]["left"]
    assert group["commands"] == samples
    assert group["clipped"] == 0
    assert group["maximum_requested"] == (0.5 if samples else None)
    assert report["timing"]["physics_steps"] == samples * round(0.04 / spec.physics_dt_s)
    with np.load(output.with_suffix(".npz")) as trace:
        assert len(trace["servo_time_s"]) == samples
        assert trace["arm_columns"].tolist() == [0]
    assert report["timing"]["camera_delay_frames"] is None
    assert report["timing"]["camera_delay_s"] == pytest.approx(0.04)
