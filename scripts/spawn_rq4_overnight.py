#!/usr/bin/env python3
"""Detach RQ4 cal + after-cal hook in new process sessions (macOS-safe)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def spawn(script: str, logname: str) -> int:
    env = os.environ.copy()
    env.setdefault("JOBS", "10")
    env["MPLCONFIGDIR"] = str(ROOT / "results/rq4_cal/.mplconfig")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    (ROOT / "results/rq4_cal/.mplconfig").mkdir(parents=True, exist_ok=True)
    log = open(ROOT / "results/rq4_cal" / logname, "a", buffering=1)
    p = subprocess.Popen(
        ["bash", str(ROOT / "scripts" / script)],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return int(p.pid)


if __name__ == "__main__":
    print("cal_pid", spawn("run_rq4_cal_n100.sh", "nohup_outer.log"))
    print("after_pid", spawn("run_rq4_after_cal.sh", "after_cal.log"))
