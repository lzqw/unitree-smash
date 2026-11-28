"""Unit tests for the tail-of-queue GPU guard."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from sim2real_test.gpu_queue_guard import (
    check_lock_held,
    check_queue_state_files,
    cooperative_gpu_lock,
    inspect_gpu_queue,
)


def test_cooperative_gpu_lock_and_probe(tmp_path: Path):
    lock_file = tmp_path / "test.lock"
    lock_file.touch()
    assert check_lock_held(lock_file) is False

    # Hold exclusive lock from a separate descriptor to verify check_lock_held detects it.
    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert check_lock_held(lock_file) is True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert check_lock_held(lock_file) is False
    with cooperative_gpu_lock(lock_file):
        assert lock_file.exists()


def test_queue_state_file_detection(tmp_path: Path):
    qfile = tmp_path / "queue.json"
    qfile.write_text(json.dumps({"state": "waiting_for_preceding_native_result", "pid": os.getpid()}))
    active = check_queue_state_files(queue_files=(qfile,))
    assert len(active) == 1
    assert active[0]["pid"] == os.getpid()

    # Completed state must not block queue
    qfile.write_text(json.dumps({"state": "completed", "pid": os.getpid()}))
    assert check_queue_state_files(queue_files=(qfile,)) == []


def test_inspect_gpu_queue_returns_structured_snapshot():
    snap = inspect_gpu_queue()
    d = snap.to_dict()
    assert d["mem_total_mib"] > 0
    assert isinstance(d["gpu_clear"], bool)
    assert isinstance(d["reasons"], list)
