"""Do not disturb other jobs on a shared GPU."""

from __future__ import annotations

import subprocess
import sys

BUSY = 75  # exit code: try again later (EX_TEMPFAIL)


def free_gb(device: str) -> float:
    out = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip()) / 1024


def require_free(device: str, min_free_gb: float) -> None:
    if device == "cpu":
        return
    free = free_gb(device)
    if free < min_free_gb:
        print(
            f"GPU {device}: {free:.1f} GB free, need {min_free_gb:.0f}. Another job is running, "
            "not starting. Lower train.min_free_gb only if you are sure.",
            file=sys.stderr,
        )
        raise SystemExit(BUSY)
