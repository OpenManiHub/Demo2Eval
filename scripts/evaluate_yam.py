"""Prepare or run an Atlas layout with its matched ARISE and RoboDojo runtime."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
XR1_MODEL = {"policy_name": "Xiaomi_Robotics_1", "output_format": "packed_ee_delta"}
TASKS = {
    "stack": "stack_blocks_medium",
    "bottles": "put_bottles_into_the_bin",
    "conveyor": "pick_the_moving_cube",
    "clock": "press_rotating_clock",
    "coin": "put_the_coin_into_the_bin",
}
# Executable inputs in the Atlas release.
ARCHIVES = {
    "stack": "8eb84a15befe935d3322d5fbe78ae36e7e3e491078c438a2ab8adaa077e1b199",
    "bottles": "4c4d3576852ab1a44a492d8f2425faff3c37bd0ebaddedf94e5054107d55f600",
    "conveyor": "59c20ee4e60bfe7ab8a574ddadcfa3459fb70fb005ed4931002192e5caaa6377",
    "clock": "cbb7e9d948e25274e8952c27905eb79844627c97c335fa07fa7d698f5ccdd7c7",
    "coin": "c96ba1d8a94ef78d67a2201e4943607f15a7a60e07447e79f17c7bbefb60a2d0",
}
PREPARE_SHA = "58376e88d723cd4838b8acf9ce9388d967d93db5fa681951146ac4237f5b9f3c"


def verify(path: Path, expected: str):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected Atlas release file: {path}")


def prepare_scene(dataset: Path, task: str, layout: str, output: Path) -> Path:
    tool = dataset / "tools/prepare_scene.py"
    verify(tool, PREPARE_SHA)
    name = TASKS[task]
    manifest = json.loads((dataset / "scenes" / name / "manifest.json").read_text())
    if manifest["runtime_family"] != task:
        raise ValueError("Scene and runtime family differ")
    for family in {task, "coin"}:
        verify(dataset / "runtime" / f"{family}.zip", ARCHIVES[family])
    subprocess.run(
        [sys.executable, "-I", tool, "--task", name, "--layout", layout, "--output", output],
        stdout=subprocess.DEVNULL,
        check=True,
    )
    project = output / "matched-runtime/project"
    prepare_control(dataset, project / "policy_control", task)
    return project


def prepare_control(dataset: Path, control: Path, task: str) -> None:
    if task != "coin":
        # The five snapshots share one control package. Only Coin has the release window.
        control.mkdir()
        with ZipFile(dataset / "runtime/coin.zip") as archive:
            for module in ("__init__", "temporal", "sdk_state", "profile", "native"):
                source = archive.read(f"project/policy_control/{module}.py")
                if module == "native":
                    kwarg = b", release_effort_window_s=station.gripper.release_effort_window_s"
                    if source.count(kwarg) != 1:
                        raise ValueError("Unexpected YAM gripper interface")
                    source = source.replace(kwarg, b"")
                (control / f"{module}.py").write_bytes(source)
        (control / "configs").mkdir()
        shutil.copyfile(
            ROOT / "configs/robots/yam_station_source_load.yaml",
            control / "configs/yam_station_source_load.yaml",
        )
    # Keep the original import path while sharing one scheduler across all tasks.
    (control / "continuous_runtime.py").write_text(
        "from manimux.runtime.asyncsim import AsyncSimRuntime\n"
    )


def compile_scene(project: Path, output: Path, robodojo: Path) -> Path:
    sys.path[:0] = [str(project), str(ROOT)]
    from arise.adapters.backends.robodojo import compile_bundle, snapshot
    from arise.adapters.robots.description import describe
    from arise.domain.contracts import SceneSpec, read_contract, write_contract
    from policy_control.profile import bind_profile, read_profile

    profile = project / "policy_control/configs/yam_station_source_load.yaml"
    station, _ = read_profile(profile)
    scene = output / "scene.yaml"
    spec = bind_profile(read_contract(scene, SceneSpec), station, describe)
    write_contract(scene, spec)
    runtime = output / "runtime"
    snapshot(robodojo, runtime, output / "ledger.sqlite")
    shutil.copytree(project.parent / "native", runtime, dirs_exist_ok=True)
    options = {"observation_hz": 30, "camera_hz": 30, "quantized_control": True}
    if "initial_joint_tolerance_rad" in inspect.signature(compile_bundle).parameters:
        options["initial_joint_tolerance_rad"] = 0.02
    compile_bundle(spec, scene, runtime, describe(spec.robots[0]).usd, **options)
    return profile


def timing(task: str, model: str, mode: str, source: Path, manimux: Path, python: Path) -> dict:
    pi05, xr1 = {
        "stack": (0.1066074, 0.1587507691),
        "bottles": (0.1066074, 0.1587507691),
        "conveyor": (0.0949139296, 0.1606132507),
        "clock": (0.0933061402, 0.1587507691),
        "coin": (0.0933061402, 0.1587507691),
    }[task]
    delay = pi05 if model == "pi05" else xr1
    top, right = (
        (0.003802001953125, 0.012920694986979168)
        if task == "coin"
        else (0.0016559604209562357, 0.016710680816442277)
    )
    config = dict(
        source=str(source),
        controller_python=str(python),
        algorithm="serial",
        executor={"type": "direct", "motion_limits": None},
        control_hz=100,
        chunk_steps=32 if model == "pi05" else 30,
        response_timing=mode,
        response_delay_s=delay if mode == "fixed" else 0.0,
        cache_snapshot_payloads=True,
        inference_only_vision=True,
        timeout_s=3600,
    )
    if mode != "synchronous_wait":
        config.update(
            camera_delay_s=1 / 30, camera_capture_phase_s=dict(left=0.0, top=top, right=right)
        )
    if mode != "measured":
        config["continuous_manimux"] = str(manimux)
    return config


def endpoint(task: str, model: str, url: str, manimux: Path) -> dict:
    cameras = {"cam_head": "top", "cam_left_wrist": "left", "cam_right_wrist": "right"}
    config = dict(
        url=url,
        name=model,
        action_format="chunk",
        target_interpolation="direct",
        control_hz=30,
        max_chunk_steps=50 if model == "pi05" else 30,
        camera_map=cameras,
        instruction=TASKS[task] + ("2" if task == "coin" else ""),
    )
    if model == "xr1":
        config["manimux"] = dict(
            robot_config=str(manimux / "manimux/configs/embodiment/robot/yam_dual.yaml"),
            adapter={"type": "manimux.policy_adapter.xr1.yam:XR1YamAdapter", "camera_map": cameras},
            action_format="native",
            expected_backend={"model": XR1_MODEL.copy()},
        )
    return config


def check_xr1(python: Path, manimux: Path, url: str) -> None:
    """Check the server in the controller environment before starting Isaac."""
    probe = """
import json, sys
from manimux.policies.xpolicylab.ws_client import XPolicyLabWsClient
with XPolicyLabWsClient(url=sys.argv[1], evaluation_id="yam", trial_id="preflight") as client:
    print(json.dumps(client.backend_metadata["model"]))
"""
    actual = json.loads(subprocess.check_output([python, "-c", probe, url], cwd=manimux))
    if not XR1_MODEL.items() <= actual.items():
        raise ValueError(
            "Use ManiMux/XPolicyLab (a740190) with policy_name=Xiaomi_Robotics_1 "
            "and output_format=packed_ee_delta."
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run python scripts/prepare_manimux.py --yam once before evaluation.",
    )
    parser.add_argument(
        "--dataset", required=True, type=Path, help="Local root of YiyangJin/Demo2Eval"
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--layout", default="01")
    parser.add_argument("--model", required=True, choices=("pi05", "xr1"))
    parser.add_argument(
        "--mode",
        choices=("fixed", "synchronous_wait", "measured"),
        default="fixed",
        help="Continuous physics, frozen inference, or paused latency measurement",
    )
    parser.add_argument("--server", required=True, help="XPolicyLab WebSocket URL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manimux", type=Path, default=ROOT / "workbench/dependencies/yam-manimux")
    parser.add_argument("--controller-python", type=Path)
    parser.add_argument("--isaac-python", type=Path, help="Launch evaluation after preparation")
    parser.add_argument("--steps", type=int, help="Limit a diagnostic run to N servo steps")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.steps is not None and (not args.isaac_python or args.steps < 1):
        parser.error("--steps requires --isaac-python and a positive step count")
    output = args.output.resolve()
    mm = args.manimux.resolve()
    python = (args.controller_python or mm / ".venv/bin/python").absolute()
    if not python.is_file() or not (mm / "manimux/runtime/measured_response.py").is_file():
        parser.error("Run python scripts/prepare_manimux.py --yam first")
    for path in [
        ROOT / "AsyncSim/async_server/server.py",
        ROOT / "RoboDojo/XPolicyLab/client_server",
    ]:
        if not path.exists():
            parser.error(f"Initialize the submodule containing {path.relative_to(ROOT)}")
    if args.isaac_python and args.model == "xr1":
        try:
            check_xr1(python, mm, args.server)
        except (ValueError, subprocess.CalledProcessError) as exc:
            parser.error(f"XR1 handshake failed: {exc}")
    project = prepare_scene(args.dataset.resolve(), args.task, args.layout, output)
    profile = compile_scene(project, output, ROOT / "RoboDojo")
    if args.mode == "measured":
        # The archived launcher puts the matched project before AsyncSim on PYTHONPATH.
        (project / "manimux").symlink_to(mm / "manimux", target_is_directory=True)
    from arise.adapters.backends.asyncsim import AsyncEvaluation
    from arise.simulation.policy import PolicyEndpoint

    config = timing(args.task, args.model, args.mode, ROOT / "AsyncSim", mm, python)
    policy = endpoint(args.task, args.model, args.server, mm)
    AsyncEvaluation.model_validate(config)
    PolicyEndpoint.model_validate(policy)
    (output / "timing.yaml").write_text(yaml.safe_dump(config))
    (output / "endpoint.yaml").write_text(yaml.safe_dump(policy))
    if args.isaac_python:
        run(args, output, project, profile)
    else:
        print(output)


def run(args, output: Path, project: Path, profile: Path):
    from demo2eval.runtime.process import isolated_environment

    report = output / "evaluation.yaml"
    env = dict(
        isolated_environment(os.environ),
        PYTHONPATH=str(project),
        ARISE_RUNTIME_ROOT=str(output / "runtime"),
        ARISE_SCENE=str(output / "scene.yaml"),
        ARISE_ASYNC_CONFIG=str(output / "timing.yaml"),
        ARISE_POLICY_CONFIG=str(output / "endpoint.yaml"),
        YAM_EVAL_CONTROL_PROFILE=str(profile),
        ARISE_FAILURE_PATH=str(output / "failure.txt"),
    )
    env["ARISE_RECORD_VIDEO"] = "0" if args.no_video else "1"
    if args.steps:
        env["ARISE_POLICY_ACTION_LIMIT"] = str(args.steps)
    command = [args.isaac_python, "-m", "arise.simulation.worker", "evaluate"]
    subprocess.run(
        [*command, "--source", env["ARISE_SCENE"], "--output", report], env=env, check=True
    )
    check_result(output, args.mode, args.steps)
    print(report)


def check_result(output: Path, mode: str, steps: int | None) -> None:
    report = output / "evaluation.yaml"
    if not report.exists():
        raise SystemExit(f"Missing evaluation report in {output}")
    result = yaml.safe_load(report.read_text())
    valid = (
        result["accepted"]
        if result["complete"]
        else (
            steps is not None
            and result["interface_accepted"]
            and result["timing"]["servo_commands"] == steps
        )
    )
    if valid and mode == "fixed":
        valid = result["continuous_timing"]["passed"]
    elif valid:
        from demo2eval.simulation.policy_timing import audit_measured, audit_synchronous

        controller = json.loads((output / "controller.json").read_text())
        valid = (
            audit_measured(controller, result["timing"]["physics_dt_s"])["accepted"]
            if mode == "measured"
            else audit_synchronous(controller)["passed"]
        )
    if not valid:
        raise SystemExit(f"Evaluation failed: {report}")


if __name__ == "__main__":
    main()
