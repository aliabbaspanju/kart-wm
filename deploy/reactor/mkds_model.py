"""Batched 4-course Mario Kart DS world model engine (pure PyTorch + diffusers, no runtime import).

Follows Reactor's batched kart-wm pattern:
- Power-of-two CUDA graph buckets (1, 2, 4, ..., max_batch) sharing one CUDA graph memory pool.
- Native bfloat16 weights (patched TimestepEmbedding keeps sinusoidal frequencies in fp32).
- Per-row torch.Generator so identical races render identically regardless of neighbors.
- Native 128x128 uint8 RGB output (48 KiB/frame); the client stretches to 4:3.
- Newly started/restarted races immediately return their real start-line frame (index 0)
  and decode alongside stepping races in one shared batched VAE pass.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from game_wms.model import build_model
from mkds_ipc import DEFAULT_TRACK, KEYS, MkdsInput, MkdsResult, MkdsStart

N_CONTEXT = 15
SAMPLE_STEPS = 4
_WARMUP_STEPS = 3


def graph_sizes(rows: int) -> list[int]:
    """Batch sizes captured as CUDA graphs: powers of two below *rows*, plus *rows*."""
    sizes = {rows}
    size = 1
    while size < rows:
        sizes.add(size)
        size *= 2
    return sorted(sizes)


def _patch_timestep_bf16(net: torch.nn.Module, dtype: torch.dtype) -> None:
    """Keep sinusoidal frequencies in fp32, then cast once before the bf16 MLP."""
    te = net.t_embed

    def _forward(t: torch.Tensor) -> torch.Tensor:
        half = te.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = (t.float() * 1000)[..., None] * freqs
        return te.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype))

    te.forward = _forward


class _FrameGraph:
    """CUDA-graph-captured batched frame generator for one course model and batch size B."""

    def __init__(
        self,
        net: torch.nn.Module,
        batch: int,
        n_past: int,
        n_keys: int,
        steps: int,
        dtype: torch.dtype,
        pool: object,
        kart: bool = False,
        context_noise: float = 0.1,
    ) -> None:
        self.net = net
        self.batch = batch
        self.n_past = n_past
        self.steps = steps
        self.dtype = dtype
        self.cn = context_noise

        C, S = net.latent_channels, net.grid * net.patch
        self.past = torch.zeros(batch, n_past, C, S, S, device="cuda", dtype=dtype)
        self.keys = torch.zeros(batch, n_past + 1, n_keys, device="cuda", dtype=dtype)
        self.noise_past = torch.zeros_like(self.past)
        self.noise_new = torch.zeros(batch, 1, C, S, S, device="cuda", dtype=dtype)
        self.kart = torch.zeros(batch, dtype=torch.long, device="cuda") if kart else None
        self.ts = torch.linspace(1.0, 0.0, steps + 1, device="cuda")

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(side)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.out = self._run()

    @torch.no_grad()
    def _run(self) -> torch.Tensor:
        B, n, cn = self.batch, self.n_past, self.cn
        past_noisy = ((1.0 - cn) * self.past + cn * self.noise_past).to(self.dtype)
        t_past = torch.full((B, n), cn, device="cuda")
        kv = self.net.prefill(past_noisy, t_past, self.keys[:, :n], kart=self.kart)
        x = self.noise_new
        for i in range(self.steps):
            v = self.net.step_cached(
                x, self.ts[i].expand(B, 1), self.keys[:, n:], kv, kart=self.kart
            )
            x = (x + (self.ts[i + 1] - self.ts[i]) * v).to(self.dtype)
        return x[:, 0]


class _DecodeGraph:
    """CUDA-graph-captured batched VAE decode to uint8 (B, 128, 128, 3) RGB."""

    def __init__(
        self,
        vae: torch.nn.Module,
        batch: int,
        channels: int,
        size: int,
        dtype: torch.dtype,
        pool: object,
    ) -> None:
        self.vae = vae
        self.z = torch.zeros(batch, channels, size, size, device="cuda", dtype=dtype)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(side)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool), torch.no_grad():
            self.out = self._run()

    def _run(self) -> torch.Tensor:
        x = self.vae.decode(self.z).sample
        return ((x.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1)


class _CourseModel:
    """One course checkpoint: weights, normalization stats, start lines, and bucketed graphs."""

    def __init__(
        self,
        model_id: str,
        path: Path,
        sizes: list[int],
        dtype: torch.dtype,
        pool: object,
    ) -> None:
        self.model_id = model_id
        w = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        s = w["shape"]
        self.n_keys = int(s["n_actions"])
        self.step_trained = int(w["step"])
        self.net = (
            build_model(
                s["preset"],
                max_frames=int(s["clip_len"]),
                latent_size=int(s["latent_size"]),
                n_actions=self.n_keys,
                n_karts=int(s.get("n_karts") or 0),
            )
            .cuda()
            .eval()
        )
        self.net.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in w["ema"].items()}
        )
        self.net = self.net.to(dtype)
        _patch_timestep_bf16(self.net, dtype)

        stats = json.loads((path / "stats.json").read_text())
        self.mean = torch.tensor(stats["mean"], device="cuda", dtype=dtype)[:, None, None]
        self.std = torch.tensor(stats["std"], device="cuda", dtype=dtype)[:, None, None]
        self.starts = {
            k: v.to(device="cuda", dtype=dtype)
            for k, v in torch.load(path / "starts.pt", weights_only=True).items()
        }
        has_kart = self.net.kart_embed is not None
        # Capture largest first so all buckets share the same CUDA graph memory pool.
        self.frame_graphs = {
            size: _FrameGraph(
                self.net,
                batch=size,
                n_past=N_CONTEXT,
                n_keys=self.n_keys,
                steps=SAMPLE_STEPS,
                dtype=dtype,
                pool=pool,
                kart=has_kart,
            )
            for size in reversed(sizes)
        }


@dataclass
class _Race:
    track: str = DEFAULT_TRACK
    world_id: int | None = None
    kart_index: int = 0
    index: int = 0


class NoStart(Exception):
    """A step asked for a new race without a start specification."""


class MkdsModel:
    """Load all four MKDS course models + VAE once and step up to *rows* races together."""

    def __init__(self) -> None:
        self.dtype = torch.bfloat16
        self.rows = 0
        self._sizes: list[int] = []
        self._models: dict[str, _CourseModel] = {}
        self._track_to_model: dict[str, _CourseModel] = {}
        self._track_default_kart: dict[str, str] = {}
        self._karts: list[str] = []
        self._vae = None
        self._decode_graphs: dict[int, _DecodeGraph] = {}
        self._past: torch.Tensor | None = None
        self._past_keys: torch.Tensor | None = None
        self._generators: list[torch.Generator] = []
        self._races: list[_Race] = []

    @property
    def tracks(self) -> list[str]:
        return list(self._track_to_model.keys())

    def load(self, weights_path: Path, rows: int) -> None:
        from diffusers import AutoencoderKL

        if rows < 1:
            raise ValueError("mkds-wm needs at least one row")
        if not torch.cuda.is_available():
            raise RuntimeError("mkds-wm needs a CUDA GPU")

        self.rows = rows
        self._sizes = graph_sizes(rows)
        bundle = Path(weights_path)
        meta = json.loads((bundle / "meta.json").read_text())
        self._karts = list(meta["karts"])

        pool = torch.cuda.graph_pool_handle()
        model_ids = sorted({t["model"] for t in meta["tracks"]})
        self._models = {
            mid: _CourseModel(mid, bundle / "models" / mid, self._sizes, self.dtype, pool)
            for mid in model_ids
        }
        self._track_to_model = {t["id"]: self._models[t["model"]] for t in meta["tracks"]}
        self._track_default_kart = {}
        for t in meta["tracks"]:
            tid = t["id"]
            m = self._track_to_model[tid]
            pref = f"{tid}.mario_1"
            self._track_default_kart[tid] = (
                pref if pref in m.starts else next(k for k in m.starts if k.split(".")[0] == tid)
            )

        self._vae = AutoencoderKL.from_pretrained(bundle / "vae", torch_dtype=self.dtype).cuda().eval()
        any_net = next(iter(self._models.values())).net
        C, S = int(any_net.latent_channels), int(any_net.grid * any_net.patch)
        self._decode_graphs = {
            size: _DecodeGraph(self._vae, size, C, S, self.dtype, pool)
            for size in reversed(self._sizes)
        }

        self._past = torch.zeros(rows, N_CONTEXT, C, S, S, device="cuda", dtype=self.dtype)
        self._past_keys = torch.zeros(rows, N_CONTEXT, len(KEYS), device="cuda", dtype=self.dtype)
        self._generators = [torch.Generator(device="cuda") for _ in range(rows)]
        self._races = [_Race() for _ in range(rows)]

        # Warm up every track model & decode path so the first live player never pays kernel selection.
        for track in self._track_to_model:
            warm_in = {
                r: MkdsInput(world_id=1, start=MkdsStart(track=track, seed=r), keys=frozenset())
                for r in range(rows)
            }
            self.generate(warm_in)
            step_in = {
                r: MkdsInput(world_id=1, start=None, keys=frozenset({"up"}))
                for r in range(rows)
            }
            for _ in range(_WARMUP_STEPS):
                self.generate(step_in)
            for r in range(rows):
                self.reset(r)

    def reset(self, row: int) -> None:
        self._races[row] = _Race()

    def _start_row(self, row: int, world_id: int, start: MkdsStart) -> tuple[str, torch.Tensor]:
        assert self._past is not None and self._past_keys is not None
        track = start.track if start.track in self._track_to_model else DEFAULT_TRACK
        model = self._track_to_model[track]
        kart_key = self._track_default_kart[track]
        kart_name = kart_key.split(".")[-1]
        kart_idx = self._karts.index(kart_name) if kart_name in self._karts else 0

        self._past[row].copy_(model.starts[kart_key][-N_CONTEXT:])
        self._past_keys[row].zero_()
        self._generators[row].manual_seed(int(start.seed))
        self._races[row] = _Race(track=track, world_id=world_id, kart_index=kart_idx, index=0)
        # Return denormalized last real start-line latent for frame 0 (no DiT pass needed).
        return track, self._past[row, -1] * model.std + model.mean

    def _pick_size(self, k: int) -> int:
        return next(size for size in self._sizes if size >= k)

    @torch.no_grad()
    def generate(
        self, inputs: dict[int, MkdsInput]
    ) -> dict[int, MkdsResult | NoStart]:
        assert self._past is not None and self._past_keys is not None
        if not inputs:
            return {}

        outcomes: dict[int, MkdsResult | NoStart] = {}
        order: list[int] = []
        denorm_latents: dict[int, torch.Tensor] = {}
        step_groups: dict[str, list[int]] = defaultdict(list)

        for row, inp in inputs.items():
            race = self._races[row]
            if inp.world_id != race.world_id:
                if inp.start is None:
                    outcomes[row] = NoStart(f"race {inp.world_id} has no start")
                    continue
                _, z0 = self._start_row(row, inp.world_id, inp.start)
                order.append(row)
                denorm_latents[row] = z0
            else:
                model = self._track_to_model[race.track]
                step_groups[model.model_id].append(row)
                order.append(row)

        for model_id, group_rows in step_groups.items():
            model = self._models[model_id]
            k = len(group_rows)
            graph = model.frame_graphs[self._pick_size(k)]
            index = torch.tensor(group_rows, device="cuda")
            held_np = np.array(
                [[key in inputs[r].keys for key in KEYS[: model.n_keys]] for r in group_rows],
                dtype=np.float32,
            )
            held = torch.from_numpy(held_np).to(device="cuda", dtype=self.dtype)

            graph.past[:k].copy_(self._past[index])
            graph.keys[:k, :N_CONTEXT].copy_(self._past_keys[index, :, : model.n_keys])
            graph.keys[:k, N_CONTEXT].copy_(held)
            if graph.kart is not None:
                kart_t = torch.tensor(
                    [self._races[r].kart_index for r in group_rows],
                    device="cuda",
                    dtype=torch.long,
                )
                graph.kart[:k].copy_(kart_t)

            # Per-row deterministic noise draws (order matches upstream FrameGraph).
            for i, row in enumerate(group_rows):
                gen = self._generators[row]
                graph.noise_past[i].normal_(generator=gen)
                graph.noise_new[i].normal_(generator=gen)

            graph.graph.replay()
            new = graph.out[:k].clone()

            self._past[index] = torch.cat([self._past[index, 1:], new[:, None]], dim=1)
            self._past_keys[index, :, : model.n_keys] = torch.cat(
                [self._past_keys[index, 1:, : model.n_keys], held[:, None]], dim=1
            )
            denorm = new * model.std + model.mean
            for i, row in enumerate(group_rows):
                self._races[row].index += 1
                denorm_latents[row] = denorm[i]

        if order:
            total_k = len(order)
            dg = self._decode_graphs[self._pick_size(total_k)]
            z_batch = torch.stack([denorm_latents[r] for r in order], dim=0)
            dg.z[:total_k].copy_(z_batch)
            dg.graph.replay()
            images = dg.out[:total_k].cpu().numpy()
            for i, row in enumerate(order):
                race = self._races[row]
                model = self._track_to_model[race.track]
                outcomes[row] = MkdsResult(
                    frame=np.ascontiguousarray(images[i]),
                    track=race.track,
                    world_id=race.world_id or 0,
                    index=race.index,
                    step_trained=model.step_trained,
                )

        return outcomes
