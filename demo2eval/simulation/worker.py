"""Native Isaac jobs; bootstrap Kit before importing simulator-dependent modules."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import time
from collections.abc import Mapping
from pathlib import Path

_BASE_KIT_ARGS = (
    "--/app/updateOrder/checkForHydraRenderComplete=1000 "
    "--/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true"
)


def _launcher_options(
    mode: str,
    output: Path,
    render_profile,
    env: Mapping[str, str],
    *,
    gui: bool,
    base_kit_args: str = _BASE_KIT_ARGS,
    isaaclab_root: Path | None = None,
) -> dict:
    from demo2eval.simulation.acceleration import (
        build_worker_kit_args,
        prepare_headless_experience,
        resolve_worker_acceleration,
    )

    acceleration = resolve_worker_acceleration(mode, env, gui=gui)
    if acceleration.shader_cache_dir is not None:
        acceleration.shader_cache_dir.mkdir(parents=True, exist_ok=True)
    options = {
        "headless": not gui,
        "enable_cameras": True,
        "kit_args": build_worker_kit_args(base_kit_args, acceleration),
    }
    if acceleration.headless_exact:
        experience = prepare_headless_experience(
            output.resolve().parent,
            isaaclab_root=isaaclab_root,
        )
        options["experience"] = str(experience)
    if render_profile:
        options.update(
            renderer=render_profile.renderer,
            samples_per_pixel_per_frame=render_profile.samples_per_pixel,
        )
    return options


def _launch(launcher, options):
    # Isaac Lab splits kit_args on whitespace, including inside quoted paths.
    args = shlex.split(options["kit_args"])
    if args == options["kit_args"].split():
        return launcher(options)
    previous = sys.argv
    try:
        sys.argv = [*previous, *args]
        return launcher({**options, "kit_args": ""})
    finally:
        sys.argv = previous


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "robot",
            "native",
            "replay",
            "inspect",
            "optics",
            "evaluate",
        ],
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("ACCEPT_EULA", "Y")
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    started = time.monotonic()
    if args.mode == "robot":
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": not args.gui, "extra_args": _BASE_KIT_ARGS.split()})
    else:
        from isaaclab.app import AppLauncher

        from demo2eval.domain.contracts import SceneSpec, read_contract

        profile = read_contract(args.source, SceneSpec).render
        options = _launcher_options(args.mode, args.output, profile, os.environ, gui=args.gui)
        launcher = _launch(AppLauncher, options)
        app = launcher.app
    from demo2eval.simulation.progress import advance

    advance("simulator_started", force=True)
    try:
        if args.mode == "robot":
            import_robot(args.source.resolve(), args.output.resolve())
        else:
            from demo2eval.simulation.native import execute

            execute(
                app, args.mode, args.source.resolve(), args.output.resolve(), started, gui=args.gui
            )
    except BaseException as error:
        import traceback

        traceback.print_exc()
        if os.environ.get("DEMO2EVAL_FAILURE_PATH"):
            Path(os.environ["DEMO2EVAL_FAILURE_PATH"]).write_text(
                f"{type(error).__name__}: {error}"
            )
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()


def import_robot(source: Path, output: Path):
    import xml.etree.ElementTree as ET

    import omni.kit.commands
    from isaacsim.core.utils.extensions import enable_extension
    from pxr import Usd, UsdPhysics

    from demo2eval.adapters.robots.description import (
        COLLISION_TAG,
        EXCLUSION_TAG,
        normalize_urdf_extensions,
    )

    enable_extension("isaacsim.asset.importer.urdf")
    ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
    if not ok:
        raise RuntimeError("Isaac URDF importer unavailable")
    config.merge_fixed_joints = False
    config.fix_base = True
    config.import_inertia_tensor = True
    config.distance_scale = 1.0
    config.make_default_prim = True
    config.convex_decomp = True
    config.self_collision = True
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, root = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(source),
        import_config=config,
        dest_path=str(output),
        get_articulation_root=True,
    )
    if not ok or not output.is_file():
        raise RuntimeError("URDF conversion did not create an asset")
    stage = Usd.Stage.Open(str(output))
    if not stage or not stage.GetDefaultPrim():
        raise RuntimeError("robot export has no default prim")
    model = ET.parse(source).getroot()
    normalize_urdf_extensions(model)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            for axis in ("angular", "linear"):
                drive = UsdPhysics.DriveAPI(prim, axis)
                if drive:
                    drive.CreateTypeAttr("force")
    coupled = {j.attrib["name"]: j for j in model.findall("joint") if j.find("mimic") is not None}
    found = set()
    for prim in stage.Traverse():
        if prim.GetName() not in coupled or not prim.IsA(UsdPhysics.Joint):
            continue
        found.add(prim.GetName())
        for attribute in prim.GetAttributes():
            name = str(attribute.GetName())
            if name.startswith("physxMimicJoint:") and name.endswith(
                ("naturalFrequency", "dampingRatio")
            ):
                attribute.Block()
        limit = coupled[prim.GetName()].find("limit")
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        joint = UsdPhysics.RevoluteJoint(prim) if angular else UsdPhysics.PrismaticJoint(prim)
        from math import degrees

        convert = degrees if angular else float  # USD angular limits are degrees.
        joint.CreateLowerLimitAttr(convert(float(limit.attrib["lower"])))
        joint.CreateUpperLimitAttr(convert(float(limit.attrib["upper"])))
    if found != set(coupled):
        raise ValueError("imported coupling identities do not match the source URDF")
    bodies = {
        p.GetName(): p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    from pxr import PhysxSchema, UsdGeom

    for request in model.findall(COLLISION_TAG):
        name = request.attrib["body"]
        if name not in bodies:
            raise ValueError("collision override references a missing rigid body")
        root = stage.GetPrimAtPath(bodies[name].AppendChild("collisions"))
        if not root:
            raise ValueError("inspected importer collision hierarchy is unavailable")
        pending = [root]
        meshes = []
        while pending:
            prim = pending.pop()
            if prim.IsInstance():
                prim.SetInstanceable(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.RemoveAPI(UsdPhysics.CollisionAPI)
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            if prim.IsA(UsdGeom.Mesh):
                meshes.append(prim)
            pending.extend(prim.GetChildren())
        if not meshes:
            raise ValueError("collision override found no editable source meshes")
        mode = request.attrib["approximation"]
        if mode not in {"sdf", "convex_decomposition"}:
            raise ValueError("unknown declared robot collision approximation")
        for prim in meshes:
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                PhysxSchema.Tokens.sdf if mode == "sdf" else UsdPhysics.Tokens.convexDecomposition
            )
            if mode == "sdf":
                api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
                api.CreateSdfResolutionAttr(int(request.attrib["sdf_resolution"]))
                api.CreateSdfSubgridResolutionAttr(6)
        print(f"DEMO2EVAL collision {name}: {mode}, meshes={len(meshes)}", flush=True)
    for exclusion in model.findall(EXCLUSION_TAG):
        first, second = exclusion.attrib["body1"], exclusion.attrib["body2"]
        if first not in bodies or second not in bodies:
            raise ValueError("source collision exclusion references an absent body")
        api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(bodies[first]))
        existing = api.GetFilteredPairsRel().GetTargets()
        api.CreateFilteredPairsRel().SetTargets([*existing, bodies[second]])
    stage.GetRootLayer().Save()
    print(
        f"DEMO2EVAL imported robot articulation={root} default={stage.GetDefaultPrim().GetPath()}"
    )


if __name__ == "__main__":
    main()
