"""Time the batched model on this machine's GPU, for several race counts.

    python bench.py --weights ./weights 1 2 4 8 16 32 64

For each count, a fresh process loads the model with that many rows, starts a
race in every row, and times back-to-back steps of every row, as the model
server runs them while every session steps. It prints the step time, the
frames per second each race gets, and the GPU memory the process allocated.
A race plays in real time at 15 frames per second, a step every 66.7 ms.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from kart_wm_model import KartWmInput, KartWmModel, KartWmStart

WARMUP, TIMED = 10, 100
REAL_TIME_FPS = 15


def one(weights: Path, rows: int, config: Path) -> dict[str, float | int | bool]:
    """Time *rows* races stepping together."""
    import torch

    started = time.monotonic()
    model = KartWmModel()
    model.load(config, weights, rows=rows)
    load_s = time.monotonic() - started
    start = {
        row: KartWmInput(1, KartWmStart("anywhere", row, row), frozenset())
        for row in range(rows)
    }
    model.generate(start)
    drive = {
        row: KartWmInput(1, None, frozenset({"up", "left"})) for row in range(rows)
    }
    for _ in range(WARMUP):
        model.generate(drive)
    torch.cuda.synchronize()
    times = []
    for _ in range(TIMED):
        t = time.perf_counter()
        model.generate(drive)
        times.append(time.perf_counter() - t)
    times.sort()
    step_ms = 1000 * sum(times) / len(times)
    p99_ms = 1000 * times[int(0.99 * (len(times) - 1))]
    return {
        "races": rows,
        "step_ms": round(step_ms, 2),
        "p99_ms": round(p99_ms, 2),
        "fps_per_race": round(1000 / step_ms, 1),
        "frames_per_s": round(1000 * rows / step_ms),
        "real_time": 1000 / step_ms >= REAL_TIME_FPS,
        "gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "load_s": round(load_s, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("races", type=int, nargs="+", help="race counts to time")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("kart_wm.yaml")
    )
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        print(json.dumps(one(args.weights, args.races[0], args.config)), flush=True)
        return
    for rows in args.races:
        # A process per count, so each starts with the GPU's memory to itself.
        command = [
            sys.executable,
            __file__,
            "--one",
            str(rows),
            "--weights",
            str(args.weights),
        ]
        subprocess.run([*command, "--config", str(args.config)], check=True)


if __name__ == "__main__":
    main()
