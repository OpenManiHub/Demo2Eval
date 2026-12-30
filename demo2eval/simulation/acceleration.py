"""Opt-in runtime accelerations for Isaac/AsyncSim evaluations.

Consolidates the RoboScope-Kit evaluation speedups as composable, strictly opt-in
primitives so default evaluation behavior stays unchanged while high-throughput
runs can enable:

- Exact headless Kit experience (omitting unused GUI editor viewport/extensions)
- Unpaced camera rendering (disabling artificial Kit runloop rate limiting)
- Per-worker Vulkan driver shader cache paths & early PhysX thread limits
- Audited single-table compact PhysX GPU buffers with per-step overflow checking
- Fabric scene delegate + disabling redundant post-reset USD physics writeback
- Single-threaded ultrafast ffmpeg video encoding for multi-worker concurrency
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import subprocess
from collections.abc import Callable, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEADLESS_EXACT_KIT_TEMPLATE = Path(__file__).with_name("headless_exact.kit")
_KIT_APP_PLACEHOLDER = '"${app}",\n    "${app}/../source",'

# Single-table PhysX GPU buffer capacities (vs. Isaac Lab defaults sized for
# thousands of parallel RL environments). Each entry pairs the capacity with
# the PhysicsSceneStats attribute verified on every physics step.
COMPACT_PHYSX_BUFFERS: dict[str, tuple[int, str]] = {
    "gpu_max_rigid_contact_count": (524_288, "gpu_mem_rigid_contact_count"),
    "gpu_max_rigid_patch_count": (32_768, "gpu_mem_rigid_patch_count"),
    "gpu_found_lost_pairs_capacity": (262_144, "gpu_mem_found_lost_pairs"),
    "gpu_found_lost_aggregate_pairs_capacity": (
        1_048_576,
        "gpu_mem_found_lost_aggregate_pairs",
    ),
    "gpu_total_aggregate_pairs_capacity": (262_144, "gpu_mem_total_aggregate_pairs"),
    "gpu_collision_stack_size": (16_777_216, "gpu_mem_collision_stack_size"),
    "gpu_temp_buffer_capacity": (4_194_304, "gpu_mem_temp_buffer_capacity"),
    "gpu_max_soft_body_contacts": (262_144, "gpu_mem_deformable_volume_contacts"),
    "gpu_max_particle_contacts": (262_144, "gpu_mem_particle_contacts"),
}
COMPACT_PHYSX_HEAP_BYTES = 16_777_216

_USD_PHYSICS_WRITEBACK_KEYS = (
    "/physics/updateToUsd",
    "/physics/updateVelocitiesToUsd",
)


@dataclass(frozen=True)
class WorkerAcceleration:
    """Kit-bootstrap acceleration options resolved before launching Isaac Sim."""

    headless_exact: bool = False
    unpaced_render: bool = False
    physics_threads: int | None = None
    shader_cache_dir: Path | None = None


def _parse_bool_env(name: str, raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean flag (0/1/true/false), got {raw!r}")


def _parse_threads_env(name: str, raw: str) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer in [0, 256], got {raw!r}") from exc
    if not 0 <= value <= 256:
        raise ValueError(f"{name} must be in [0, 256], got {value}")
    return value


def worker_acceleration_overrides(env: Mapping[str, str]) -> dict[str, str]:
    """Pass only explicit Kit overrides across the isolated job boundary."""
    keys = (
        "DEMO2EVAL_HEADLESS_EXACT",
        "DEMO2EVAL_UNPACED_RENDER",
        "DEMO2EVAL_PHYSICS_THREADS",
        "DEMO2EVAL_SHADER_CACHE_DIR",
    )
    overrides = {key: env[key].strip() for key in keys if env.get(key, "").strip()}
    if cache := overrides.get("DEMO2EVAL_SHADER_CACHE_DIR"):
        overrides["DEMO2EVAL_SHADER_CACHE_DIR"] = str(Path(cache).resolve())
    return overrides


def resolve_worker_acceleration(
    mode: str,
    env: Mapping[str, str],
    *,
    gui: bool = False,
    settings: Any = None,
) -> WorkerAcceleration:
    """Resolve opt-in Kit bootstrap flags from AsyncEvaluation config and DEMO2EVAL_* env."""
    headless_exact = False
    unpaced_render = False
    physics_threads: int | None = None
    shader_cache_dir: Path | None = None

    if settings is None:
        async_config = env.get("DEMO2EVAL_ASYNC_CONFIG", "").strip()
        if mode == "evaluate" and async_config:
            from demo2eval.adapters.backends.asyncsim import read_configuration

            settings = read_configuration(Path(async_config))

    if settings is not None:
        headless_exact = settings.headless_exact
        unpaced_render = settings.unpaced_render
        physics_threads = settings.physics_threads
        shader_cache_dir = settings.shader_cache_dir

    if "DEMO2EVAL_HEADLESS_EXACT" in env and env["DEMO2EVAL_HEADLESS_EXACT"].strip():
        headless_exact = _parse_bool_env(
            "DEMO2EVAL_HEADLESS_EXACT", env["DEMO2EVAL_HEADLESS_EXACT"]
        )
    if "DEMO2EVAL_UNPACED_RENDER" in env and env["DEMO2EVAL_UNPACED_RENDER"].strip():
        unpaced_render = _parse_bool_env(
            "DEMO2EVAL_UNPACED_RENDER", env["DEMO2EVAL_UNPACED_RENDER"]
        )
    if "DEMO2EVAL_PHYSICS_THREADS" in env and env["DEMO2EVAL_PHYSICS_THREADS"].strip():
        physics_threads = _parse_threads_env(
            "DEMO2EVAL_PHYSICS_THREADS", env["DEMO2EVAL_PHYSICS_THREADS"]
        )
    if "DEMO2EVAL_SHADER_CACHE_DIR" in env and env["DEMO2EVAL_SHADER_CACHE_DIR"].strip():
        shader_cache_dir = Path(env["DEMO2EVAL_SHADER_CACHE_DIR"].strip())

    if gui:
        headless_exact = False

    return WorkerAcceleration(
        headless_exact=headless_exact,
        unpaced_render=unpaced_render,
        physics_threads=physics_threads,
        shader_cache_dir=shader_cache_dir.resolve() if shader_cache_dir is not None else None,
    )


def build_worker_kit_args(base_args: str, acceleration: WorkerAcceleration) -> str:
    """Append opt-in Kit startup arguments while preserving exact base render flags."""
    parts = [base_args.strip()] if base_args.strip() else []
    if acceleration.unpaced_render:
        parts.append("--/app/runLoops/main/rateLimitEnabled=false")
    if acceleration.physics_threads is not None:
        parts.append(f"--/persistent/physics/numThreads={int(acceleration.physics_threads)}")
        parts.append("--/app/settings/persistent=false")
    if acceleration.shader_cache_dir is not None:
        parts.append(
            shlex.quote(f"--/rtx/shaderDb/driverShaderCachePath={acceleration.shader_cache_dir}")
        )
    return " ".join(parts)


def prepare_headless_experience(
    output_dir: Path,
    *,
    isaaclab_root: Path | None = None,
    template: Path = HEADLESS_EXACT_KIT_TEMPLATE,
) -> Path:
    """Materialize the bundled headless exact Kit experience with resolved Isaac Lab paths."""
    if not template.is_file():
        raise FileNotFoundError(f"headless exact Kit template missing: {template}")
    if isaaclab_root is None:
        spec = importlib.util.find_spec("isaaclab")
        if spec is None or not spec.origin:
            raise RuntimeError("isaaclab package is required to resolve headless_exact.kit")
        origin = Path(spec.origin).resolve()
        if len(origin.parents) < 4:
            raise RuntimeError(f"cannot infer Isaac Lab root from {origin}")
        isaaclab_root = origin.parents[3]
    text = template.read_text(encoding="utf-8")
    if _KIT_APP_PLACEHOLDER not in text:
        raise ValueError(f"unexpected app folder placeholder in {template}")
    resolved = text.replace(
        _KIT_APP_PLACEHOLDER,
        f'"{isaaclab_root / "apps"}",\n    "{isaaclab_root / "source"}",',
        1,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "headless_exact.kit"
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(resolved, encoding="utf-8")
    temporary.replace(target)
    return target


def apply_compact_physx_buffers(physx_config: MutableMapping[str, Any]) -> None:
    """Configure single-table PhysX GPU buffer capacities before simulator creation."""
    for name, (capacity, _statistic) in COMPACT_PHYSX_BUFFERS.items():
        physx_config[name] = capacity
    physx_config["gpu_heap_capacity"] = COMPACT_PHYSX_HEAP_BYTES


class CompactPhysxBufferGuard:
    """Verify every physics step stays within compact PhysX GPU buffer capacities."""

    def __init__(
        self,
        *,
        scene_path: str = "/physicsScene",
        capacities: Mapping[str, tuple[int, str]] = COMPACT_PHYSX_BUFFERS,
        stats_provider: Callable[[], Any] | None = None,
    ) -> None:
        self.scene_path = scene_path
        self.capacities = dict(capacities)
        self._stats_provider = stats_provider
        self._handles: tuple[Any, Any, int, Any] | None = None
        self.peaks: dict[str, int] = {}
        self.checked_steps = 0

    def reset(self) -> None:
        self.peaks.clear()
        self.checked_steps = 0

    def _read_statistics(self) -> Any:
        if self._stats_provider is not None:
            stats = self._stats_provider()
            if stats is None:
                raise RuntimeError(
                    "compact PhysX buffers require PhysX scene statistics, which are unavailable"
                )
            return stats
        if self._handles is None:
            import omni.usd
            from omni.physx import get_physx_statistics_interface
            from omni.physx.bindings._physx import PhysicsSceneStats
            from pxr import PhysicsSchemaTools

            self._handles = (
                get_physx_statistics_interface(),
                omni.usd.get_context(),
                PhysicsSchemaTools.sdfPathToInt(self.scene_path),
                PhysicsSceneStats(),
            )
        interface, context, scene_id, stats = self._handles
        if not interface.get_physx_scene_statistics(context.get_stage_id(), scene_id, stats):
            raise RuntimeError(
                "compact PhysX buffers require PhysX scene statistics, which are unavailable"
            )
        return stats

    def check(self) -> None:
        stats = self._read_statistics()
        if not stats.gpu_mem_heap:
            raise RuntimeError("compact_physx_buffers requires an active GPU PhysX heap")
        self.checked_steps += 1
        for name, (capacity, statistic) in self.capacities.items():
            needed = int(getattr(stats, statistic))
            if needed > self.peaks.get(name, 0):
                self.peaks[name] = needed
            if needed > capacity:
                raise RuntimeError(
                    f"a physics step needed {needed} of {name}, above compact capacity "
                    f"{capacity}; disable compact_physx_buffers for this scene"
                )

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "checked_steps": self.checked_steps,
            "peaks": {
                name: {"peak": self.peaks.get(name, 0), "capacity": capacity}
                for name, (capacity, _statistic) in self.capacities.items()
            },
        }


def disable_usd_physics_writeback(
    *,
    settings_provider: Callable[[], Any] | None = None,
) -> Callable[[], None]:
    """Disable per-substep USD physics writeback when Fabric feeds Hydra directly."""
    if settings_provider is None:
        import carb.settings

        carb_settings = carb.settings.get_settings()
    else:
        carb_settings = settings_provider()
    previous = {key: carb_settings.get(key) for key in _USD_PHYSICS_WRITEBACK_KEYS}
    for key in _USD_PHYSICS_WRITEBACK_KEYS:
        carb_settings.set_bool(key, False)

    def restore() -> None:
        for key, value in previous.items():
            if value is None:
                carb_settings.destroy_item(key)
            else:
                carb_settings.set_bool(key, value)

    return restore


@contextmanager
def fast_video_stream_writer(
    enabled: bool = True,
    *,
    preset: str = "ultrafast",
    threads: int = 1,
    crf: int = 23,
    module: Any = None,
):
    """Temporarily configure RoboDojo's VideoStreamWriter for low-CPU concurrent encoding."""
    if not enabled:
        yield
        return
    if threads < 1:
        raise ValueError(f"fast video encoding threads must be >= 1, got {threads}")
    if not 0 <= crf <= 51:
        raise ValueError(f"fast video encoding crf must be in [0, 51], got {crf}")
    if module is None:
        import utils.save_file as target_module
    else:
        target_module = module
    writer_cls = target_module.VideoStreamWriter
    original_init = writer_cls.__init__

    def _fast_init(
        self,
        out_path: str,
        height: int,
        width: int,
        channels: int,
        fps: float = 30.0,
        is_rgb: bool = True,
    ) -> None:
        if channels == 3:
            pixel_format = "rgb24" if is_rgb else "bgr24"
        elif channels == 4:
            pixel_format = "rgba"
        else:
            raise ValueError(f"Unsupported channel count for video: {channels}")
        self.out_path = out_path
        self.height = height
        self.width = width
        self.channels = channels
        self.fps = fps
        self.n_frames = 0
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                pixel_format,
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-preset",
                preset,
                "-threads",
                str(threads),
                "-crf",
                str(crf),
                out_path,
            ],
            stdin=subprocess.PIPE,
        )

    writer_cls.__init__ = _fast_init
    try:
        yield
    finally:
        writer_cls.__init__ = original_init
