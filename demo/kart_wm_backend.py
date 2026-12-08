"""Run the pinned kart-wm source on the GPU: one race per row, every asking row in one batch.

A step is one prefill over each row's past second of frames and a few
denoising steps of each row's new frame, replayed as a CUDA graph, then one
batched VAE decode, also a CUDA graph. It is upstream ``game_wms.fast``'s
frame step with a batch dimension: graphs need fixed shapes, so they are
captured for batches of 1, 2, 4, ... up to the row count, and a step of ``k``
rows replays the smallest graph that holds them, its spare rows ignored.

Each row holds its last 15 latent frames, the keys that made them, and its own
noise generator. A row's noise is drawn from its own generator in the same
order as upstream's, so a row's frames do not depend on which other rows step
with it, and a batch of one renders what upstream ``FrameGraph`` renders.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from kart_wm_assets import KartWmWeights
from kart_wm_model import KEYS, START_POSITIONS, KartWmStart

# Steps of every row run at load, so the first race does not pay for kernel selection.
_WARMUP_STEPS = 3


def graph_sizes(rows: int) -> list[int]:
    """Batch sizes a graph is captured for: the powers of two below *rows*, and *rows*."""
    sizes = {rows}
    size = 1
    while size < rows:
        sizes.add(size)
        size *= 2
    return sorted(sizes)


class _FrameGraph:
    """One new frame for each of ``batch`` rows (upstream ``FrameGraph`` with a batch dimension)."""

    def __init__(
        self,
        torch: Any,
        net: Any,
        batch: int,
        n_past: int,
        n_keys: int,
        steps: int,
        pool: Any,
    ) -> None:
        self._torch, self.net, self.n_past = torch, net, n_past
        C, S = net.latent_channels, net.grid * net.patch
        self.past = torch.zeros(batch, n_past, C, S, S, device="cuda")
        self.keys = torch.zeros(batch, n_past + 1, n_keys, device="cuda")
        self.noise_past = torch.zeros_like(self.past)
        self.noise_new = torch.zeros(batch, 1, C, S, S, device="cuda")
        self.ts = torch.linspace(1.0, 0.0, steps + 1, device="cuda")
        self.steps, self.context_noise = steps, 0.1

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.out = self._run()

    def _run(self) -> Any:
        torch = self._torch
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            B, n, cn = self.past.shape[0], self.n_past, self.context_noise
            past_noisy = (1 - cn) * self.past + cn * self.noise_past
            t_past = torch.full((B, n), cn, device="cuda")
            kv = self.net.prefill(past_noisy, t_past, self.keys[:, :n])
            x = self.noise_new
            for i in range(self.steps):
                v = self.net.step_cached(
                    x, self.ts[i].expand(B, 1), self.keys[:, n:], kv
                )
                x = x + (self.ts[i + 1] - self.ts[i]) * v
            return x[:, 0].float()


class _DecodeGraph:
    """The VAE decoder for ``batch`` latent frames, as a CUDA graph."""

    def __init__(
        self, torch: Any, vae: Any, batch: int, channels: int, size: int, pool: Any
    ) -> None:
        self.z = torch.zeros(
            batch, channels, size, size, device="cuda", dtype=torch.bfloat16
        )
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                vae.decode(self.z).sample
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool), torch.no_grad():
            self.out = vae.decode(self.z).sample


class KartWmBackend:
    """Hold the network, the VAE, the held-out drives and one race per row."""

    def __init__(
        self, source: Path, weights: KartWmWeights, steps: int, rows: int
    ) -> None:
        if rows < 1:
            raise ValueError("kart-wm needs at least one row")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        import torch
        from diffusers import AutoencoderKL
        from game_wms.data import ClipDataset, LatentStats
        from game_wms.encode import from_vae_output
        from game_wms.model import build_model
        from game_wms.tuxkart.driver import ACTION_KEYS
        from game_wms.tuxkart.game import LINE_METERS, N_CONTEXT, race_starts

        if tuple(ACTION_KEYS) != KEYS:
            raise RuntimeError(f"upstream key layout {ACTION_KEYS} differs from {KEYS}")
        if not torch.cuda.is_available():
            raise RuntimeError("kart-wm needs a CUDA GPU")
        self._torch: Any = torch
        self._from_vae_output = from_vae_output

        ck = torch.load(weights.checkpoint, map_location="cuda", weights_only=True)
        args = ck["args"]
        self._net = (
            build_model(
                args["preset"],
                max_frames=int(args["clip_len"]),
                latent_size=int(args.get("latent_size", 16)),
                n_actions=int(args.get("n_actions", 8)),
                # The released checkpoint stores None: it is not kart-conditioned.
                n_karts=int(args.get("n_karts") or 0),
            )
            .cuda()
            .eval()
        )
        self._net.load_state_dict(ck["ema"])
        self.checkpoint_step = int(ck["step"])
        del ck
        self._n_past = N_CONTEXT
        if int(self._net.max_frames) != self._n_past + 1:
            raise RuntimeError(
                f"checkpoint window {self._net.max_frames} does not fit {N_CONTEXT} past frames"
            )

        # The checkpoint's normalization ships with the held-out drives.
        self._stats = LatentStats(weights.data)
        self._val = ClipDataset(
            weights.data, "val", clip_len=self._n_past + 1, stats=self._stats
        )
        if int(self._val.actions.shape[-1]) != len(KEYS):
            raise RuntimeError(
                f"held-out drives carry {self._val.actions.shape[-1]} keys"
            )
        anywhere = race_starts(
            self._val, np.load(weights.data / "val" / "track_offset.npy"), N_CONTEXT
        )
        lap_distance = np.load(weights.data / "val" / "lap_distance.npy")
        line = anywhere[lap_distance[anywhere + N_CONTEXT - 1] < LINE_METERS]
        self._starts = {"anywhere": anywhere, "line": line}
        if not len(anywhere):
            raise RuntimeError("the held-out drives hold no second of normal racing")
        self.starts = {
            position: len(self._starts[position]) for position in START_POSITIONS
        }

        self._vae = (
            AutoencoderKL.from_pretrained(weights.vae, torch_dtype=torch.bfloat16)
            .cuda()
            .eval()
        )
        self._mean = self._stats.mean.cuda()
        self._std = self._stats.std.cuda()
        C, S = int(self._net.latent_channels), int(self._net.grid * self._net.patch)

        # Largest first, so the graphs share one memory pool.
        pool = torch.cuda.graph_pool_handle()
        self._sizes = graph_sizes(rows)
        self._frame_graphs = {}
        self._decode_graphs = {}
        for size in reversed(self._sizes):
            self._frame_graphs[size] = _FrameGraph(
                torch, self._net, size, self._n_past, len(KEYS), steps, pool
            )
            self._decode_graphs[size] = _DecodeGraph(torch, self._vae, size, C, S, pool)

        self._past = torch.zeros(rows, self._n_past, C, S, S, device="cuda")
        self._past_keys = torch.zeros(rows, self._n_past, len(KEYS), device="cuda")
        self._generators = [torch.Generator(device="cuda") for _ in range(rows)]
        self._live = [False] * rows

        warm = {row: KartWmStart("anywhere", row, row) for row in range(rows)}
        self.run(warm, {})
        gas = np.zeros(len(KEYS), dtype=np.float32)
        gas[KEYS.index("up")] = 1.0
        for _ in range(_WARMUP_STEPS):
            self.run({}, {row: gas for row in range(rows)})
        for row in range(rows):
            self.clear(row)

    def run(
        self, starts: dict[int, KartWmStart], steps: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        """Start the races in *starts* and step the rows in *steps*; return each row's frame.

        A started row returns its race's last real frame; a stepped row the
        frame generated for its keys, in the ``KEYS`` order.
        """
        torch = self._torch
        order: list[int] = []
        latents: list[Any] = []
        with torch.no_grad():
            for row, start in starts.items():
                self._start(row, start)
                order.append(row)
                latents.append(self._past[row, -1])
            if steps:
                rows = list(steps)
                order.extend(rows)
                latents.extend(
                    self._step(rows, np.stack([steps[row] for row in rows])).unbind(0)
                )
            frames = self._decode(torch.stack(latents)) if latents else []
        return {row: frames[i] for i, row in enumerate(order)}

    def clear(self, row: int) -> None:
        """Drop the race on *row*."""
        self._live[row] = False

    def _start(self, row: int, start: KartWmStart) -> None:
        """Put the held-out second a race starts from on *row*."""
        torch = self._torch
        starts = self._starts[start.position]
        s = int(starts[start.draw % len(starts)])
        n = self._n_past
        latents = torch.from_numpy(self._val.latents[s : s + n].astype(np.float32))
        actions = torch.from_numpy(
            self._val.actions[s - 1 : s + n - 1].astype(np.float32)
        )
        self._past[row].copy_(self._stats.normalize(latents))
        self._past_keys[row].copy_(actions)
        self._generators[row].manual_seed(start.seed)
        self._live[row] = True

    def _step(self, rows: list[int], keys: np.ndarray) -> Any:
        """Generate one frame for each of *rows* with its *keys*; return the new latents."""
        torch = self._torch
        if not all(self._live[row] for row in rows):
            raise RuntimeError("a row with no race in progress was stepped")
        k = len(rows)
        graph = self._frame_graphs[next(size for size in self._sizes if size >= k)]
        index = torch.tensor(rows, device="cuda")
        held = torch.from_numpy(keys).cuda()
        graph.past[:k].copy_(self._past[index])
        graph.keys[:k, : self._n_past].copy_(self._past_keys[index])
        graph.keys[:k, self._n_past].copy_(held)
        # The same draws, in the same order, as upstream: the past's noise, then the new frame's.
        for i, row in enumerate(rows):
            generator = self._generators[row]
            graph.noise_past[i].normal_(generator=generator)
            graph.noise_new[i].normal_(generator=generator)
        graph.graph.replay()
        new = graph.out[:k].clone()
        self._past[index] = torch.cat([self._past[index, 1:], new[:, None]], dim=1)
        self._past_keys[index] = torch.cat(
            [self._past_keys[index, 1:], held[:, None]], dim=1
        )
        return new

    def _decode(self, latents: Any) -> list[np.ndarray]:
        """Decode normalized latent frames into contiguous HWC uint8 images."""
        torch = self._torch
        k = latents.shape[0]
        graph = self._decode_graphs[next(size for size in self._sizes if size >= k)]
        graph.z[:k].copy_((latents.float() * self._std + self._mean).to(torch.bfloat16))
        graph.graph.replay()
        images = self._from_vae_output(graph.out[:k])
        return [np.ascontiguousarray(image) for image in images]
