"""Load every session of a local instance at once and report the frames each one gets.

    pip install reactor-sdk==1.15.0
    python load_test.py 14            # sessions 0 to 13 of serve_local.sh

Run it on the machine that runs ``serve_local.sh``. Each session gets its own
process and Python SDK client over WebRTC: it connects to port BASE_PORT+i,
holds ``up``, waits out a warmup, then counts the frames that arrive during the
window. A session runs in real time at 15 frames per second. The last line
reads ``SUMMARY`` and the lowest fps; the model server's log has the step time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import statistics
import sys
import time

REAL_TIME_FPS = 15


async def drive(port: int, warmup: float, window: float) -> dict:
    """Drive one session and return its fps and its longest gap between frames."""
    from reactor_sdk import Reactor

    stamps: list[float] = []
    first = asyncio.Event()
    async with Reactor(
        model_name="kart-wm", local=True, api_url=f"http://localhost:{port}"
    ) as reactor:

        @reactor.track("main_video").on_frame
        async def on_frame(frame):
            stamps.append(time.monotonic())
            first.set()

        await reactor.connect()
        await asyncio.wait_for(first.wait(), timeout=120)
        await reactor.send_command("set_key_state", {"key": "up", "pressed": True})
        start = time.monotonic() + warmup
        await asyncio.sleep(warmup + window)
    counted = [s for s in stamps if start <= s < start + window]
    gaps = [b - a for a, b in zip(counted, counted[1:])]
    return {
        "port": port,
        "fps": round(len(counted) / window, 2),
        "max_gap_ms": round(1000 * max(gaps), 1) if gaps else None,
    }


def worker(port: int, warmup: float, window: float, results) -> None:
    try:
        results.put(asyncio.run(drive(port, warmup, window)))
    except Exception as exc:
        results.put({"port": port, "error": repr(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sessions", type=int, help="sessions to drive, from session 0")
    parser.add_argument("--base-port", type=int, default=8080)
    parser.add_argument("--warmup", type=float, default=10, help="seconds not counted")
    parser.add_argument("--window", type=float, default=40, help="seconds counted")
    args = parser.parse_args()
    spawn = mp.get_context("spawn")
    results = spawn.Queue()
    processes = [
        spawn.Process(
            target=worker,
            args=(args.base_port + i, args.warmup, args.window, results),
        )
        for i in range(args.sessions)
    ]
    for process in processes:
        process.start()
    sessions = sorted((results.get() for _ in processes), key=lambda r: r["port"])
    for process in processes:
        process.join()
    fps = [s["fps"] for s in sessions if "fps" in s]
    failed = [s for s in sessions if "error" in s]
    for session in sessions:
        print(json.dumps(session))
    summary = {
        "sessions": args.sessions,
        "fps_min": min(fps, default=None),
        "fps_mean": round(statistics.mean(fps), 2) if fps else None,
        "failed": len(failed),
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    real_time = not failed and min(fps, default=0) >= REAL_TIME_FPS - 0.2
    sys.exit(0 if real_time else 1)


if __name__ == "__main__":
    main()
