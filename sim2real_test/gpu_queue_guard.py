"""Tail-of-queue GPU resource guard to avoid contending with active training/eval jobs.

Checks:
1. Live `nvidia-smi` GPU compute utilization and free VRAM.
2. Active Isaac Lab / Isaac Sim / training / queued launcher processes.
3. Declared experiment queue state files (e.g. `dyna_r13_directed_lift_queue.json`).
4. Cooperative `fcntl.flock` lock files (`recovery_shared.lock`, `gpu0_v2.lock`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterator

DEFAULT_LOCK_FILES: tuple[Path, ...] = (
    Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/recovery_shared.lock"),
    Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/gpu0_v2.lock"),
)

DEFAULT_QUEUE_STATE_FILES: tuple[Path, ...] = (
    Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/dyna_r13_directed_lift_queue.json"),
)

# Command-line substrings identifying preceding GPU-heavy training/evaluation jobs.
PRECEDING_JOB_PATTERNS: tuple[str, ...] = (
    "run_v17_tournament",
    "run_dynamimic_recovery_loop.py",
    "evaluate_supermimic_v1.py",
    "train_supermimic",
    "train_subspace_es",
    "run_v16_resident_arm_ppo",
    "run_resident_",
    "r13_launch_landing_assist.py",
    "train_dynamimic_recovery_bptt.py",
)


@dataclass
class GpuSnapshot:
    timestamp: str
    gpu_util_pct: float
    mem_used_mib: float
    mem_total_mib: float
    mem_free_mib: float
    active_preceding_jobs: list[dict[str, Any]]
    locked_files: list[str]
    pending_queue_states: list[dict[str, Any]]
    gpu_clear: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_nvidia_smi() -> tuple[float, float, float]:
    """Return ``(gpu_util_pct, mem_used_mib, mem_total_mib)`` for GPU 0."""
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    parts = [float(item.strip()) for item in output.splitlines()[0].split(",")]
    return parts[0], parts[1], parts[2]


def query_gpu_compute_pids() -> dict[int, float]:
    """Return mapping of PID -> GPU memory (MiB) for active CUDA/compute processes."""
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    result: dict[int, float] = {}
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                result[int(parts[0])] = float(parts[1])
            except ValueError:
                pass
    return result


def find_preceding_jobs(
    *,
    patterns: tuple[str, ...] = PRECEDING_JOB_PATTERNS,
    exclude_pids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Inspect running OS processes and GPU compute PIDs for preceding training/evaluation jobs."""
    excluded = set(exclude_pids or set())
    excluded.add(os.getpid())
    gpu_pids = query_gpu_compute_pids()
    output = subprocess.check_output(
        ["ps", "-eo", "pid=,pcpu=,pmem=,etime=,args="],
        text=True,
        timeout=10,
    )
    hits: list[dict[str, Any]] = []
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid = int(parts[0])
        if pid in excluded:
            continue
        cmd = parts[4]
        is_isaac_gpu = (pid in gpu_pids) and ("env_isaaclab" in cmd or "env_isaacsim" in cmd or "isaacsim" in cmd)
        if is_isaac_gpu or any(pat in cmd for pat in patterns):
            hits.append(
                {
                    "pid": pid,
                    "cpu_pct": float(parts[1]),
                    "mem_pct": float(parts[2]),
                    "gpu_mem_mib": gpu_pids.get(pid, 0.0),
                    "etime": parts[3],
                    "cmd": cmd[:220],
                }
            )
    return hits


def check_lock_held(lock_path: Path) -> bool:
    """Non-blocking probe to check whether another process holds an exclusive flock."""
    if not lock_path.exists():
        return False
    fd = os.open(str(lock_path), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def check_queue_state_files(
    queue_files: tuple[Path, ...] = DEFAULT_QUEUE_STATE_FILES,
) -> list[dict[str, Any]]:
    """Return active waiting/launching entries from external queue state files."""
    active: list[dict[str, Any]] = []
    for qpath in queue_files:
        if not qpath.is_file():
            continue
        try:
            data = json.loads(qpath.read_text())
        except Exception:
            continue
        pid = data.get("pid")
        state = str(data.get("state", ""))
        pid_alive = isinstance(pid, int) and Path(f"/proc/{pid}").exists()
        if pid_alive and state in ("waiting_for_preceding_native_result", "launching_guarded_block"):
            active.append({"path": str(qpath), "pid": pid, "state": state})
    return active


def inspect_gpu_queue(
    *,
    max_util_pct: float = 35.0,
    min_free_mib: float = 7500.0,
    lock_files: tuple[Path, ...] = DEFAULT_LOCK_FILES,
    queue_files: tuple[Path, ...] = DEFAULT_QUEUE_STATE_FILES,
    job_patterns: tuple[str, ...] = PRECEDING_JOB_PATTERNS,
) -> GpuSnapshot:
    """Inspect whether GPU 0 is clear for a tail-of-queue task to begin."""
    util_pct, used_mib, total_mib = query_nvidia_smi()
    free_mib = total_mib - used_mib
    jobs = find_preceding_jobs(patterns=job_patterns)
    locked = [str(p) for p in lock_files if check_lock_held(p)]
    pending_queues = check_queue_state_files(queue_files=queue_files)

    reasons: list[str] = []
    if jobs:
        reasons.append(f"{len(jobs)} preceding job(s) running (PIDs: {[j['pid'] for j in jobs]})")
    if locked:
        reasons.append(f"GPU lock held: {locked}")
    if pending_queues:
        reasons.append(f"External queued launcher pending: {pending_queues}")
    if util_pct > max_util_pct:
        reasons.append(f"GPU utilization {util_pct:.1f}% > threshold {max_util_pct:.1f}%")
    if free_mib < min_free_mib:
        reasons.append(f"Free VRAM {free_mib:.0f} MiB < required {min_free_mib:.0f} MiB")

    return GpuSnapshot(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        gpu_util_pct=util_pct,
        mem_used_mib=used_mib,
        mem_total_mib=total_mib,
        mem_free_mib=free_mib,
        active_preceding_jobs=jobs,
        locked_files=locked,
        pending_queue_states=pending_queues,
        gpu_clear=(len(reasons) == 0),
        reasons=reasons,
    )


def wait_for_gpu_tail(
    *,
    max_util_pct: float = 35.0,
    min_free_mib: float = 7500.0,
    poll_interval_s: float = 30.0,
    consecutive_clear_checks: int = 2,
    timeout_s: float | None = None,
    status_file: Path | None = None,
) -> GpuSnapshot:
    """Block politely at the tail of the GPU queue until GPU 0 is consistently clear."""
    started = time.monotonic()
    clear_streak = 0
    while True:
        snap = inspect_gpu_queue(max_util_pct=max_util_pct, min_free_mib=min_free_mib)
        if status_file is not None:
            status_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = status_file.with_suffix(status_file.suffix + ".tmp")
            tmp.write_text(json.dumps(snap.to_dict(), indent=2) + "\n")
            tmp.replace(status_file)
        if snap.gpu_clear:
            clear_streak += 1
            print(
                f"[GPU_QUEUE] clear {clear_streak}/{consecutive_clear_checks} | "
                f"util={snap.gpu_util_pct:.0f}% free={snap.mem_free_mib:.0f}MiB",
                flush=True,
            )
            if clear_streak >= consecutive_clear_checks:
                return snap
        else:
            clear_streak = 0
            print(
                f"[GPU_QUEUE] waiting at queue tail | util={snap.gpu_util_pct:.0f}% "
                f"used={snap.mem_used_mib:.0f}/{snap.mem_total_mib:.0f}MiB | "
                f"{'; '.join(snap.reasons)}",
                flush=True,
            )
        if timeout_s is not None and (time.monotonic() - started) >= timeout_s:
            raise TimeoutError(f"Timed out waiting at GPU queue tail after {timeout_s}s: {snap.reasons}")
        time.sleep(poll_interval_s)


@contextmanager
def cooperative_gpu_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive flock cooperatively while running a GPU stage."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or wait at the tail of the GPU 0 queue.")
    parser.add_argument("--wait", action="store_true", help="Wait until GPU 0 queue tail is clear.")
    parser.add_argument("--max-util", type=float, default=35.0)
    parser.add_argument("--min-free-mib", type=float, default=7500.0)
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--consecutive", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=None)
    parser.add_argument("--status-file", type=Path, default=None)
    args = parser.parse_args()

    if args.wait:
        snap = wait_for_gpu_tail(
            max_util_pct=args.max_util,
            min_free_mib=args.min_free_mib,
            poll_interval_s=args.poll_s,
            consecutive_clear_checks=args.consecutive,
            timeout_s=args.timeout_s,
            status_file=args.status_file,
        )
    else:
        snap = inspect_gpu_queue(max_util_pct=args.max_util, min_free_mib=args.min_free_mib)
    print(json.dumps(snap.to_dict(), indent=2))


if __name__ == "__main__":
    main()
