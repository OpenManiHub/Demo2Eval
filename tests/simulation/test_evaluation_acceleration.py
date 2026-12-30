from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from demo2eval.adapters.backends.asyncsim import AsyncEvaluation, controller_configuration
from demo2eval.simulation.acceleration import (
    COMPACT_PHYSX_BUFFERS,
    COMPACT_PHYSX_HEAP_BYTES,
    HEADLESS_EXACT_KIT_TEMPLATE,
    CompactPhysxBufferGuard,
    WorkerAcceleration,
    apply_compact_physx_buffers,
    build_worker_kit_args,
    disable_usd_physics_writeback,
    fast_video_stream_writer,
    prepare_headless_experience,
    resolve_worker_acceleration,
    worker_acceleration_overrides,
)
from demo2eval.simulation.worker import _BASE_KIT_ARGS, _launch, _launcher_options


def _fake_endpoint():
    return SimpleNamespace(
        control_hz=25.0,
        target_interpolation="direct",
        instruction="pick the object",
        camera_map={"head": "head"},
        max_chunk_steps=32,
    )


def _fake_spec():
    return SimpleNamespace(
        sensors=(SimpleNamespace(name="head"),),
        task=SimpleNamespace(timeout_s=10.0),
    )


def test_async_evaluation_acceleration_defaults_keep_legacy_serialization(tmp_path):
    base = {"source": tmp_path, "controller_python": Path("python")}
    dumped = AsyncEvaluation(**base).model_dump(mode="json")
    assert {
        "simulation_max_realtime_factor",
        "use_fabric",
        "compact_physx_buffers",
        "headless_exact",
        "unpaced_render",
        "fast_video_encoding",
        "shader_cache_dir",
    }.isdisjoint(dumped)


def test_async_evaluation_acceleration_options_roundtrip_and_validate(tmp_path):
    cache_dir = tmp_path / "glcache"
    configured = AsyncEvaluation(
        source=tmp_path,
        controller_python=Path("python"),
        response_timing="measured",
        simulation_max_realtime_factor=None,
        use_fabric=True,
        compact_physx_buffers=True,
        headless_exact=True,
        unpaced_render=True,
        fast_video_encoding=True,
        shader_cache_dir=cache_dir,
    )
    dumped = configured.model_dump(mode="json")
    assert dumped["simulation_max_realtime_factor"] is None
    assert dumped["use_fabric"] is True
    assert dumped["compact_physx_buffers"] is True
    assert dumped["headless_exact"] is True
    assert dumped["unpaced_render"] is True
    assert dumped["fast_video_encoding"] is True
    assert dumped["shader_cache_dir"] == str(cache_dir)

    reloaded = AsyncEvaluation.model_validate(dumped)
    assert reloaded.simulation_max_realtime_factor is None
    assert reloaded.use_fabric is True
    assert reloaded.compact_physx_buffers is True
    assert reloaded.headless_exact is True
    assert reloaded.unpaced_render is True
    assert reloaded.fast_video_encoding is True
    assert reloaded.shader_cache_dir == cache_dir

    explicit_false = AsyncEvaluation(
        source=tmp_path,
        controller_python=Path("python"),
        use_fabric=False,
        response_timing="synchronous_wait",
        simulation_max_realtime_factor=1.0,
    )
    dumped_false = explicit_false.model_dump(mode="json")
    assert dumped_false["use_fabric"] is False
    assert dumped_false["simulation_max_realtime_factor"] == 1.0
    reloaded_false = AsyncEvaluation.model_validate(dumped_false)
    assert reloaded_false.use_fabric is False
    assert reloaded_false.simulation_max_realtime_factor == 1.0

    with pytest.raises(ValidationError, match="requires native timing"):
        AsyncEvaluation(
            source=tmp_path, controller_python=Path("python"), simulation_max_realtime_factor=0.5
        )
    for bad_factor in (0.0, -0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            AsyncEvaluation(
                source=tmp_path,
                controller_python=Path("python"),
                simulation_max_realtime_factor=bad_factor,
            )

    with pytest.raises(ValidationError, match="GPU PhysX"):
        AsyncEvaluation(
            source=tmp_path,
            controller_python=Path("python"),
            gpu_override=0,
            compact_physx_buffers=True,
        )


@pytest.mark.parametrize(
    ("factor", "expected_present", "expected_value"),
    [
        (0.25, True, 0.25),
        (1.0, True, 1.0),
        (None, False, None),
    ],
)
def test_controller_configuration_respects_realtime_factor(
    tmp_path, factor, expected_present, expected_value
):
    settings = AsyncEvaluation(
        source=tmp_path,
        controller_python=Path("python"),
        response_timing="synchronous_wait",
        simulation_max_realtime_factor=factor,
    )
    config = controller_configuration(
        settings,
        _fake_endpoint(),
        "ws://127.0.0.1:8000",
        "ws://127.0.0.1:9000",
        _fake_spec(),
        tmp_path,
        groups={"left_arm": 7},
    )
    options = config["robot"]["options"]
    assert options["simulation_response_timing"] == "synchronous_wait"
    assert options["simulation_warmup_before_start"] is True
    assert ("simulation_max_realtime_factor" in options) is expected_present
    if expected_present:
        assert options["simulation_max_realtime_factor"] == expected_value


def test_resolve_worker_acceleration_from_config_and_env_overrides(tmp_path):
    cache_dir = tmp_path / "yaml_cache"
    env_cache_dir = tmp_path / "env_cache"
    cfg_path = tmp_path / "async.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "source": str(tmp_path),
                "controller_python": "python",
                "headless_exact": True,
                "unpaced_render": True,
                "physics_threads": 2,
                "shader_cache_dir": str(cache_dir),
            }
        ),
        encoding="utf-8",
    )

    resolved = resolve_worker_acceleration("evaluate", {"DEMO2EVAL_ASYNC_CONFIG": str(cfg_path)})
    assert resolved == WorkerAcceleration(
        headless_exact=True,
        unpaced_render=True,
        physics_threads=2,
        shader_cache_dir=cache_dir,
    )

    # Non-evaluate modes do not load DEMO2EVAL_ASYNC_CONFIG.
    assert (
        resolve_worker_acceleration("native", {"DEMO2EVAL_ASYNC_CONFIG": str(cfg_path)})
        == WorkerAcceleration()
    )

    # Explicit DEMO2EVAL_* environment flags override YAML values.
    overridden = resolve_worker_acceleration(
        "evaluate",
        {
            "DEMO2EVAL_ASYNC_CONFIG": str(cfg_path),
            "DEMO2EVAL_HEADLESS_EXACT": "0",
            "DEMO2EVAL_UNPACED_RENDER": "false",
            "DEMO2EVAL_PHYSICS_THREADS": "4",
            "DEMO2EVAL_SHADER_CACHE_DIR": str(env_cache_dir),
        },
    )
    assert overridden == WorkerAcceleration(
        headless_exact=False,
        unpaced_render=False,
        physics_threads=4,
        shader_cache_dir=env_cache_dir,
    )

    # --gui always disables headless_exact while retaining other flags.
    gui_resolved = resolve_worker_acceleration(
        "evaluate",
        {"DEMO2EVAL_ASYNC_CONFIG": str(cfg_path)},
        gui=True,
    )
    assert gui_resolved.headless_exact is False
    assert gui_resolved.unpaced_render is True
    assert gui_resolved.physics_threads == 2
    assert gui_resolved.shader_cache_dir == cache_dir

    # In-memory settings work even when DEMO2EVAL_ASYNC_CONFIG is absent from env.
    in_memory = AsyncEvaluation(
        source=tmp_path,
        controller_python=Path("python"),
        headless_exact=True,
        physics_threads=1,
    )
    assert resolve_worker_acceleration("evaluate", {}, settings=in_memory) == WorkerAcceleration(
        headless_exact=True,
        unpaced_render=False,
        physics_threads=1,
        shader_cache_dir=None,
    )

    with pytest.raises(ValueError, match="boolean flag"):
        resolve_worker_acceleration("evaluate", {"DEMO2EVAL_HEADLESS_EXACT": "maybe"})
    with pytest.raises(ValueError, match="integer"):
        resolve_worker_acceleration("evaluate", {"DEMO2EVAL_PHYSICS_THREADS": "abc"})
    with pytest.raises(ValueError, match=r"\[0, 256\]"):
        resolve_worker_acceleration("evaluate", {"DEMO2EVAL_PHYSICS_THREADS": "300"})


def test_worker_overrides_survive_job_isolation(tmp_path, monkeypatch):
    from demo2eval.runtime.jobs import JobSpec, Runner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEMO2EVAL_UNRELATED", "private")
    env = worker_acceleration_overrides(
        {
            "DEMO2EVAL_HEADLESS_EXACT": "true",
            "DEMO2EVAL_UNPACED_RENDER": "1",
            "DEMO2EVAL_PHYSICS_THREADS": "3",
            "DEMO2EVAL_SHADER_CACHE_DIR": "cache",
            "DEMO2EVAL_UNRELATED": "private",
        }
    )
    target = tmp_path / "overrides.yaml"
    script = """
import os, sys
from pathlib import Path
from demo2eval.simulation.acceleration import resolve_worker_acceleration
assert 'DEMO2EVAL_UNRELATED' not in os.environ
opts = resolve_worker_acceleration('evaluate', os.environ)
assert opts.headless_exact and opts.unpaced_render and opts.physics_threads == 3
Path(sys.argv[1]).write_text(str(opts.shader_cache_dir))
"""
    job = JobSpec(
        capability="cpu-test",
        version="1",
        environment=env,
        outputs=(target,),
        argv=(sys.executable, "-c", script, str(target)),
    )
    assert Runner(tmp_path / "workbench").run(job)["state"] == "completed"
    assert target.read_text() == str(tmp_path / "cache")


def test_fabric_pose_follows_live_parent_with_ros_optical_axes(monkeypatch):
    from scipy.spatial.transform import Rotation

    from demo2eval.simulation import capture

    monkeypatch.delenv("DEMO2EVAL_SCENE", raising=False)
    camera = SimpleNamespace(prim_path="/World/arm/wrist/camera")
    manager = SimpleNamespace(cameras=[[camera]])
    reader = capture.DirectCapture(1, {}, manager, "cpu")
    reader.initialize(SimpleNamespace(cfg=SimpleNamespace(sim=SimpleNamespace(use_fabric=True))))
    matrix = np.eye(4)
    monkeypatch.setattr(capture, "_fabric_world_matrix", lambda path: matrix)
    for height, angle in ((1.0, 0.0), (0.534, 0.8)):
        expected = Rotation.from_euler("z", angle)
        matrix[:3, :3] = (expected.as_matrix() @ np.diag([1, -1, -1])).T
        matrix[3, :3] = [0.12, -0.04, height]
        pose = reader.pose(0)
        np.testing.assert_allclose(pose[:3], [0.12, -0.04, height])
        np.testing.assert_allclose(
            Rotation.from_quat(pose[3:]).as_matrix(), expected.as_matrix(), atol=1e-8
        )
    matrix[:3, :3] = 0
    with pytest.raises(RuntimeError, match="Fabric camera orientation"):
        reader.pose(0)


def test_build_worker_kit_args_preserves_base_and_quotes_paths(tmp_path):
    assert build_worker_kit_args(_BASE_KIT_ARGS, WorkerAcceleration()) == _BASE_KIT_ARGS

    spaced_cache = tmp_path / "shader cache 0"
    rendered = build_worker_kit_args(
        _BASE_KIT_ARGS,
        WorkerAcceleration(
            headless_exact=True,
            unpaced_render=True,
            physics_threads=2,
            shader_cache_dir=spaced_cache,
        ),
    )

    def launcher(options):
        return sys.argv[len(previous) :] + options["kit_args"].split()

    previous = sys.argv
    tokens = _launch(launcher, {"kit_args": rendered})
    assert sys.argv is previous
    assert tokens[:3] == shlex.split(_BASE_KIT_ARGS)
    assert "--/app/runLoops/main/rateLimitEnabled=false" in tokens
    assert "--/persistent/physics/numThreads=2" in tokens
    assert "--/app/settings/persistent=false" in tokens
    assert f"--/rtx/shaderDb/driverShaderCachePath={spaced_cache.resolve()}" in tokens


def test_prepare_headless_experience_resolves_bundled_kit_template(tmp_path):
    assert HEADLESS_EXACT_KIT_TEMPLATE.is_file()
    isaaclab_root = tmp_path / "IsaacLab"
    output_dir = tmp_path / "run_out"
    target = prepare_headless_experience(output_dir, isaaclab_root=isaaclab_root)
    assert target == output_dir / "headless_exact.kit"
    assert target.is_file()
    assert list(output_dir.glob(".*.tmp")) == []

    text = target.read_text(encoding="utf-8")
    assert '"${app}"' not in text
    assert f'"{isaaclab_root / "apps"}"' in text
    assert f'"{isaaclab_root / "source"}"' in text
    # Verify exact quality / sync settings remain intact in the bundled template.
    assert "app.useFabricSceneDelegate = true" in text
    assert "rtx.hydra.readTransformsFromFabricInRenderDelegate = true" in text
    assert "app.updateOrder.checkForHydraRenderComplete = 1000" in text
    assert "app.renderer.waitIdle = true" in text
    assert "app.hydraEngine.waitIdle = true" in text
    assert "app.runLoops.main.rateLimitEnabled = true" in text
    assert "rtx.hydra.mdlMaterialWarmup = true" in text
    assert "rtx-transient.dlssg.enabled = false" in text

    with pytest.raises(FileNotFoundError):
        prepare_headless_experience(
            output_dir, isaaclab_root=isaaclab_root, template=tmp_path / "missing.kit"
        )
    bad_template = tmp_path / "bad.kit"
    bad_template.write_text("[package]\ntitle = 'bad'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="placeholder"):
        prepare_headless_experience(output_dir, isaaclab_root=isaaclab_root, template=bad_template)


def test_worker_launcher_options_default_and_accelerated(tmp_path):
    output = tmp_path / "episode" / "report.yaml"
    render_profile = SimpleNamespace(renderer="PathTracing", samples_per_pixel=16)

    default_opts = _launcher_options("evaluate", output, render_profile, {}, gui=False)
    assert default_opts == {
        "headless": True,
        "enable_cameras": True,
        "kit_args": _BASE_KIT_ARGS,
        "renderer": "PathTracing",
        "samples_per_pixel_per_frame": 16,
    }
    assert "experience" not in default_opts

    cache_dir = tmp_path / "worker_glcache"
    cfg_path = tmp_path / "async.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "source": str(tmp_path),
                "controller_python": "python",
                "headless_exact": True,
                "unpaced_render": True,
                "physics_threads": 2,
                "shader_cache_dir": str(cache_dir),
            }
        ),
        encoding="utf-8",
    )
    isaaclab_root = tmp_path / "IsaacLab"
    accel_opts = _launcher_options(
        "evaluate",
        output,
        render_profile,
        {"DEMO2EVAL_ASYNC_CONFIG": str(cfg_path)},
        gui=False,
        isaaclab_root=isaaclab_root,
    )
    assert cache_dir.is_dir()
    assert accel_opts["headless"] is True
    assert accel_opts["experience"] == str(output.resolve().parent / "headless_exact.kit")
    assert Path(accel_opts["experience"]).is_file()
    tokens = shlex.split(accel_opts["kit_args"])
    assert "--/app/runLoops/main/rateLimitEnabled=false" in tokens
    assert "--/persistent/physics/numThreads=2" in tokens
    assert "--/app/settings/persistent=false" in tokens
    assert f"--/rtx/shaderDb/driverShaderCachePath={cache_dir.resolve()}" in tokens

    gui_opts = _launcher_options(
        "evaluate",
        output,
        None,
        {"DEMO2EVAL_ASYNC_CONFIG": str(cfg_path)},
        gui=True,
        isaaclab_root=isaaclab_root,
    )
    assert gui_opts["headless"] is False
    assert "experience" not in gui_opts


def test_compact_physx_buffers_and_overflow_guard():
    physx_cfg: dict[str, int] = {"solver_type": 1}
    apply_compact_physx_buffers(physx_cfg)
    assert physx_cfg["solver_type"] == 1
    assert physx_cfg["gpu_heap_capacity"] == COMPACT_PHYSX_HEAP_BYTES
    for name, (capacity, _stat) in COMPACT_PHYSX_BUFFERS.items():
        assert physx_cfg[name] == capacity

    def _stats(**overrides):
        values = {stat: 100 for _cap, stat in COMPACT_PHYSX_BUFFERS.values()}
        values["gpu_mem_heap"] = COMPACT_PHYSX_HEAP_BYTES
        values.update(overrides)
        return SimpleNamespace(**values)

    samples = iter(
        [
            _stats(gpu_mem_rigid_contact_count=1_024, gpu_mem_collision_stack_size=8_192),
            _stats(gpu_mem_rigid_contact_count=4_096, gpu_mem_collision_stack_size=4_096),
        ]
    )
    guard = CompactPhysxBufferGuard(stats_provider=lambda: next(samples))
    guard.check()
    guard.check()
    summary = guard.summary()
    assert summary["enabled"] is True
    assert summary["checked_steps"] == 2
    assert summary["peaks"]["gpu_max_rigid_contact_count"] == {
        "peak": 4_096,
        "capacity": COMPACT_PHYSX_BUFFERS["gpu_max_rigid_contact_count"][0],
    }
    assert summary["peaks"]["gpu_collision_stack_size"]["peak"] == 8_192

    guard.reset()
    assert guard.checked_steps == 0
    assert guard.peaks == {}

    overflow_capacity = COMPACT_PHYSX_BUFFERS["gpu_max_rigid_patch_count"][0]
    overflow_guard = CompactPhysxBufferGuard(
        stats_provider=lambda: _stats(gpu_mem_rigid_patch_count=overflow_capacity + 1)
    )
    with pytest.raises(RuntimeError, match="gpu_max_rigid_patch_count"):
        overflow_guard.check()

    with pytest.raises(RuntimeError, match="active GPU PhysX heap"):
        CompactPhysxBufferGuard(stats_provider=lambda: _stats(gpu_mem_heap=0)).check()

    unavailable_guard = CompactPhysxBufferGuard(stats_provider=lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        unavailable_guard.check()


def test_disable_usd_physics_writeback_sets_and_restores():
    class FakeCarbSettings:
        def __init__(self, values):
            self.values = dict(values)

        def get(self, key):
            return self.values.get(key)

        def destroy_item(self, key):
            del self.values[key]

        def set_bool(self, key, value):
            self.values[key] = bool(value)

    carb = FakeCarbSettings({"/physics/updateToUsd": True, "/physics/updateVelocitiesToUsd": True})
    restore = disable_usd_physics_writeback(settings_provider=lambda: carb)
    assert carb.values == {"/physics/updateToUsd": False, "/physics/updateVelocitiesToUsd": False}
    restore()
    assert carb.values == {"/physics/updateToUsd": True, "/physics/updateVelocitiesToUsd": True}

    unset = FakeCarbSettings({})
    restore_unset = disable_usd_physics_writeback(settings_provider=lambda: unset)
    assert unset.values == {"/physics/updateToUsd": False, "/physics/updateVelocitiesToUsd": False}
    restore_unset()
    assert unset.values == {}


def test_fast_video_stream_writer_wraps_and_restores(tmp_path, monkeypatch):
    class FakeWriter:
        def __init__(self, out_path, height, width, channels, fps=30.0, is_rgb=True):
            self.original_called = True
            self.out_path = out_path

    original_init = FakeWriter.__init__
    fake_module = SimpleNamespace(VideoStreamWriter=FakeWriter)

    # Disabled mode is a pure no-op.
    with fast_video_stream_writer(False, module=fake_module):
        assert FakeWriter.__init__ is original_init

    captured: list[tuple[list[str], object]] = []

    def fake_popen(cmd, stdin=None):
        captured.append((cmd, stdin))
        return SimpleNamespace(cmd=cmd)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    with fast_video_stream_writer(True, preset="ultrafast", threads=1, crf=23, module=fake_module):
        assert FakeWriter.__init__ is not original_init
        rgb_path = tmp_path / "sub" / "rgb.mp4"
        writer_rgb = FakeWriter(str(rgb_path), 480, 640, 3, fps=25.0, is_rgb=True)
        assert writer_rgb.out_path == str(rgb_path)
        assert writer_rgb.height == 480
        assert writer_rgb.width == 640
        assert writer_rgb.channels == 3
        assert writer_rgb.fps == 25.0
        assert writer_rgb.n_frames == 0
        assert rgb_path.parent.is_dir()

        FakeWriter(str(tmp_path / "bgr.mp4"), 240, 320, 3, fps=30.0, is_rgb=False)
        FakeWriter(str(tmp_path / "rgba.mp4"), 240, 320, 4, fps=30.0)

        with pytest.raises(ValueError, match="Unsupported channel count"):
            FakeWriter(str(tmp_path / "bad.mp4"), 240, 320, 1)

    assert FakeWriter.__init__ is original_init
    assert len(captured) == 3

    rgb_cmd, rgb_stdin = captured[0]
    assert rgb_stdin is subprocess.PIPE
    assert rgb_cmd[rgb_cmd.index("-pixel_format") + 1] == "rgb24"
    assert rgb_cmd[rgb_cmd.index("-video_size") + 1] == "640x480"
    assert rgb_cmd[rgb_cmd.index("-framerate") + 1] == "25.0"
    assert rgb_cmd[rgb_cmd.index("-preset") + 1] == "ultrafast"
    assert rgb_cmd[rgb_cmd.index("-threads") + 1] == "1"
    assert rgb_cmd[rgb_cmd.index("-crf") + 1] == "23"
    assert rgb_cmd[-1] == str(rgb_path)

    assert captured[1][0][captured[1][0].index("-pixel_format") + 1] == "bgr24"
    assert captured[2][0][captured[2][0].index("-pixel_format") + 1] == "rgba"

    # Restores original __init__ even when an exception escapes the context.
    with pytest.raises(RuntimeError, match="boom"):
        with fast_video_stream_writer(True, module=fake_module):
            raise RuntimeError("boom")
    assert FakeWriter.__init__ is original_init

    with pytest.raises(ValueError, match="threads"):
        with fast_video_stream_writer(True, threads=0, module=fake_module):
            pass
    with pytest.raises(ValueError, match="crf"):
        with fast_video_stream_writer(True, crf=60, module=fake_module):
            pass
