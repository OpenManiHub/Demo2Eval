"""Unit tests for CUDA_VISIBLE_DEVICES GPU scoping and process isolation/lifecycle."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from demo2eval.runtime import jobs, process


@pytest.mark.parametrize("mask", ["2, 3", "GPU-01234567-89ab-cdef-0123-456789abcdef", None])
def test_gpu_mask_scopes_ownership_but_not_the_host_ceiling(tmp_path, monkeypatch, mask):
    seen_commands: list[list[str]] = []

    def fake_run(argv, **kwargs):
        del kwargs
        seen_commands.append(list(argv))
        if "--query-gpu=memory.used" in argv:
            assert "-i" not in argv
            return SimpleNamespace(returncode=0, stdout="2048\n20480\n")
        if "--query-gpu=memory.free" in argv:
            return SimpleNamespace(returncode=0, stdout="16384\n")
        if "--query-compute-apps=pid" in argv:
            return SimpleNamespace(returncode=0, stdout="")
        raise AssertionError(f"unexpected command: {argv}")

    monkeypatch.setattr(jobs.subprocess, "run", fake_run)
    monkeypatch.setattr(jobs, "available_ram_gib", lambda: 64.0)
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    runner = jobs.Runner(tmp_path / "wb")
    runner.budget["exclusive_gpu"] = True
    spec = jobs.JobSpec(
        capability="probe",
        version="1",
        argv=(sys.executable, "-c", "pass"),
        gpu=True,
        gpu_reservation_gib=8.0,
        gpu_memory_gib=24.0,
    )
    assert "aggregate host" in runner.resource_wait_reason(spec)
    seen_commands.clear()
    assert runner.resource_wait_reason(spec.model_copy(update={"gpu_memory_gib": 32})) is None
    free, used, owners = seen_commands
    for cmd in (free, owners):
        if mask is None:
            assert "-i" not in cmd
        else:
            assert cmd[:3] == ["nvidia-smi", "-i", mask.replace(" ", "")]
    assert "-i" not in used


@pytest.mark.parametrize("mask", ["", "-1", "none", "NoDevFiles"])
def test_empty_cuda_visible_devices_reports_unavailable(tmp_path, monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(jobs, "available_ram_gib", lambda: 64.0)
    with pytest.raises(RuntimeError, match="no visible CUDA devices"):
        jobs.gpu_memory_gib()

    runner = jobs.Runner(tmp_path / "wb", gpu_hours=1)
    spec = jobs.JobSpec(capability="probe", version="1", argv=("unused",), gpu=True)
    assert runner.resource_wait_reason(spec) == "no visible CUDA devices configured"
    assert runner.run(spec)["execution_started"] is False
    runner.budget["exclusive_gpu"] = True
    assert runner.resource_wait_reason() == "no visible CUDA devices configured"


@pytest.mark.parametrize("reading", ["", "nan", "-1", "N/A"])
def test_invalid_gpu_reading_is_not_zero(monkeypatch, reading):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        jobs.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=reading)
    )
    with pytest.raises(ValueError):
        jobs.gpu_memory_gib()


@pytest.mark.parametrize("timeout", [True, False])
def test_short_gpu_job_requires_a_valid_sample(tmp_path, monkeypatch, timeout):
    def probe():
        if timeout:
            raise subprocess.TimeoutExpired("nvidia-smi", 10)
        return 0.0

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(jobs, "available_ram_gib", lambda: 64.0)
    monkeypatch.setattr(jobs, "gpu_memory_gib", probe)
    spec = jobs.JobSpec(
        capability="probe",
        version="1",
        gpu=True,
        argv=(sys.executable, "-c", "import time; time.sleep(0.25)"),
    )
    result = jobs.Runner(tmp_path / "wb", gpu_hours=1).run(spec)
    if timeout:
        assert result["state"] == "failed"
        assert result["peak_gpu_gib"] is None
        assert "without a valid memory sample" in result["error"]
    else:
        assert result["state"] == "completed"
        assert result["peak_gpu_gib"] == 0.0


def test_isolated_environment_strip_runtime_omits_isaac_and_conda_vars():
    source = {
        "PATH": "/usr/bin",
        "CUDA_VISIBLE_DEVICES": "1",
        "LD_LIBRARY_PATH": "/isaac/lib",
        "PYTHONPATH": "/isaac/python",
        "CONDA_PREFIX": "/opt/conda/envs/isaac",
        "VIRTUAL_ENV": "/opt/venv",
        "ISAAC_PATH": "/isaac",
        "CARB_APP_PATH": "/isaac/kit",
        "PXR_PLUGINPATH_NAME": "/isaac/usd",
        "SECRET_TOKEN": "nope",
    }
    stripped = process.isolated_environment(source, strip_runtime=True)
    assert stripped == {"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "1"}
    full = process.isolated_environment(source)
    assert full["ISAAC_PATH"] == "/isaac"
    assert "SECRET_TOKEN" not in full


def test_process_memory_gib_includes_children_spawned_by_non_main_thread():
    child_code = "import time; x = bytearray(b'1') * (32 << 20); time.sleep(30)"
    script = f"""
import subprocess, sys, threading, time
ready = threading.Event()
def spawn():
    subprocess.Popen([sys.executable, "-c", {child_code!r}])
    ready.set()
    time.sleep(30)
t = threading.Thread(target=spawn, daemon=True)
t.start()
ready.wait()
print("READY", flush=True)
time.sleep(30)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout.readline().strip() == "READY"
        deadline = time.monotonic() + 5.0
        rss_gib = 0.0
        while time.monotonic() < deadline:
            rss_gib = process.process_memory_gib(proc.pid)
            if rss_gib >= 0.03:
                break
            time.sleep(0.05)
        assert rss_gib >= 0.03
    finally:
        process.terminate_process(proc, grace_s=1)


def test_spawn_process_allows_graceful_sigterm_shutdown(tmp_path):
    marker = tmp_path / "graceful.txt"
    script = f"""
import pathlib, signal, time
received = []
def handle(_sig, _frame):
    received.append(_sig)
signal.signal(signal.SIGTERM, handle)
print("READY", flush=True)
while not received:
    time.sleep(0.01)
time.sleep(0.05)
pathlib.Path({str(marker)!r}).write_text(str(len(received)))
"""
    proc = process.spawn_process(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "READY"
        process.terminate_process(proc, grace_s=3)
        assert marker.read_text() == "1"
        assert proc.returncode == 0
    finally:
        process.terminate_process(proc, grace_s=1)


def test_terminate_process_ignores_sigkill_race(monkeypatch):
    class _StubProc:
        pid = 999999

        def __init__(self):
            self.waits = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("cmd", timeout or 1)
            return 0

    calls = []

    def fake_killpg(pid, sig):
        calls.append((pid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", fake_killpg)
    process.terminate_process(_StubProc(), grace_s=0.01)
    assert len(calls) == 2
