"""Check on this machine's GPU that the batched backend renders what it must.

    python check_gpu.py --weights ./weights

Four checks, each over a race of 12 generated frames on a model with 8 rows:

1. A batch of one renders bit for bit what upstream ``FrameGraph`` and
   ``DecodeGraph`` render for the same start, keys and seed.
2. Two identical races on rows 0 and 3, beside two different races, stay
   bit-identical: a row reads no other row's state or noise.
3. A row renders the same frames with 3 spare rows in the 8-row graph as in a
   full batch of 8: the spare rows of a captured graph change nothing.
4. A race beside other races differs from the same race alone only by bf16
   rounding: a mean of a few 255ths after 12 frames. This one is reported,
   and fails only above 8 of 255.

It exits non-zero when a check fails. Run it after a change to
``kart_wm_backend.py``, ``kart_wm_model.py`` or the source pin.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from kart_wm_assets import read_config, resolve_weights
from kart_wm_backend import KartWmBackend
from kart_wm_model import KEYS, KartWmStart

FRAMES = 12
ROWS = 8
MAX_DRIFT = 8.0  # of 255, mean over the frame, after FRAMES frames


def keys_at(t: int) -> np.ndarray:
    """Hold the gas and swing the steering every 4 frames."""
    keys = np.zeros(len(KEYS), dtype=np.float32)
    keys[KEYS.index("up")] = 1
    keys[KEYS.index("left" if (t // 4) % 2 else "right")] = 1
    return keys


def race(
    backend: KartWmBackend, starts: dict[int, KartWmStart]
) -> dict[int, list[np.ndarray]]:
    """Start a race on each row in *starts*, step them together, and return every frame."""
    for row in range(ROWS):
        backend.clear(row)
    frames = {row: [frame] for row, frame in backend.run(starts, {}).items()}
    for t in range(FRAMES):
        for row, frame in backend.run({}, {row: keys_at(t) for row in starts}).items():
            frames[row].append(frame)
    return frames


def upstream(
    backend: KartWmBackend, start: KartWmStart, steps: int
) -> list[np.ndarray]:
    """Render *start*'s race with upstream's batch-1 FrameGraph and DecodeGraph."""
    import torch
    from game_wms.fast import DecodeGraph, FrameGraph

    n = backend._n_past
    first = backend._starts[start.position]
    s = int(first[start.draw % len(first)])
    past = backend._stats.normalize(
        torch.from_numpy(backend._val.latents[s : s + n].astype(np.float32))
    ).cuda()[None]
    past_keys = torch.from_numpy(
        backend._val.actions[s - 1 : s + n - 1].astype(np.float32)
    ).cuda()[None]
    frame_graph = FrameGraph(backend._net, n_past=n, n_keys=len(KEYS), steps=steps)
    decode_graph = DecodeGraph(backend._vae, latent_shape=(1, *past.shape[2:]))
    generator = torch.Generator(device="cuda")
    generator.manual_seed(start.seed)

    def decode(latent):
        z = (latent * backend._std + backend._mean).to(torch.bfloat16)
        return np.ascontiguousarray(backend._from_vae_output(decode_graph(z))[0])

    frames = [decode(past[:, -1])]
    with torch.no_grad():
        for t in range(FRAMES):
            held = torch.from_numpy(keys_at(t)).cuda()[None, None]
            new = frame_graph(
                past, torch.cat([past_keys, held], dim=1), generator=generator
            )
            past = torch.cat([past[:, 1:], new[:, None]], dim=1)
            past_keys = torch.cat([past_keys[:, 1:], held], dim=1)
            frames.append(decode(new))
    return frames


def identical(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("kart_wm.yaml")
    )
    args = parser.parse_args()
    config = read_config(args.config)
    backend = KartWmBackend(
        config.source_path, resolve_weights(args.weights), config.denoising_steps, ROWS
    )

    a = KartWmStart("anywhere", 17, 1234)
    others = [KartWmStart("anywhere", 300, 9), KartWmStart("line", 5, 77)]
    alone = race(backend, {0: a})[0]
    four = race(backend, {0: a, 1: others[0], 2: others[1], 3: a})
    five = race(
        backend,
        {0: a, 1: others[0], 2: others[1], 3: a, 4: KartWmStart("anywhere", 42, 5)},
    )
    eight = race(
        backend,
        {**{row: KartWmStart("anywhere", 500 + row, row) for row in range(ROWS)}, 0: a},
    )
    drift = float(
        np.abs(alone[-1].astype(np.int16) - eight[0][-1].astype(np.int16)).mean()
    )

    checks = [
        (
            "a batch of one renders what upstream renders",
            identical(upstream(backend, a, config.denoising_steps), alone),
        ),
        (
            "two identical races beside others stay identical",
            identical(four[0], four[3]),
        ),
        ("spare rows of a graph change nothing", identical(five[0], eight[0])),
        (
            f"a race in a batch of 8 drifts {drift:.2f}/255 from it alone",
            drift <= MAX_DRIFT,
        ),
    ]
    for name, ok in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
