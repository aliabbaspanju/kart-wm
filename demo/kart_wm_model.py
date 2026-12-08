"""The model half of kart-wm: the weights, one race per row, every asking row stepped together.

Plain Python. This module imports nothing from ``reactor_runtime`` and knows
nothing about clients, tracks, or commands. :class:`KartWmModel` holds one race
per row of a batch: ``load`` puts the weights on the GPU once, with a row for
every session; ``generate`` steps the rows that asked, together, in one batched
forward pass; ``reset`` empties one row. The model server
(``kart_wm_server.py``) constructs it and gives each session its own row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from kart_wm_assets import check_source, read_config, resolve_weights

# The dataset's key layout: one 0/1 entry per key, in this order.
KEYS = ("up", "down", "left", "right", "drift", "nitro", "fire", "rescue")
# Where a race can start: anywhere on the lap, or just past the start/finish line.
START_POSITIONS = ("anywhere", "line")


@dataclass(frozen=True)
class KartWmStart:
    """Choose the held-out second of real driving that a new race begins from.

    ``draw`` picks one of the starting points at ``position``, modulo their
    count; ``seed`` seeds the race's noise.
    """

    position: str
    draw: int
    seed: int


@dataclass(frozen=True)
class KartWmInput:
    """Carry one session's step: the race it belongs to and the keys held for its frame.

    ``start`` names the race; the model reads it only on the step that applies
    a new ``world_id``.
    """

    world_id: int
    start: KartWmStart | None
    keys: frozenset[str]


@dataclass(frozen=True)
class KartWmResult:
    """Report one frame and the race it belongs to.

    ``index`` is 0 for the last real frame a race starts from and counts the
    generated frames after it. ``starts`` is how many starting points each
    position offers.
    """

    frame: np.ndarray
    world_id: int
    index: int
    starts: dict[str, int]


class NoStart(Exception):
    """A step asked for a new race and named no starting point that exists."""


class Backend(Protocol):
    """The GPU work the model half drives; ``kart_wm_backend`` implements it."""

    starts: dict[str, int]
    checkpoint_step: int

    def run(
        self, starts: dict[int, KartWmStart], steps: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]: ...

    def clear(self, row: int) -> None: ...


@dataclass
class _Race:
    """What the model knows of one row's race: its id and its next frame's index."""

    world_id: int | None = None
    index: int = 0


class KartWmModel:
    """Load the world model once and run one race per row, stepped together."""

    def __init__(self) -> None:
        self._backend: Backend | None = None
        self._races: list[_Race] = []

    @property
    def rows(self) -> int:
        """How many races the model holds, one per row."""
        return len(self._races)

    @property
    def starts(self) -> dict[str, int]:
        """How many starting points each position offers."""
        if self._backend is None:
            raise RuntimeError("kart-wm model was not loaded")
        return dict(self._backend.starts)

    def load(self, config_path: Path | None, weights_root: Path, rows: int) -> None:
        """Load the checkpoint, the VAE and the starting points with *rows* rows; nothing downloads."""
        from kart_wm_backend import KartWmBackend

        config = read_config(config_path)
        source = check_source(config)
        weights = resolve_weights(weights_root)
        self._backend = KartWmBackend(source, weights, config.denoising_steps, rows)
        self._races = [_Race() for _ in range(rows)]

    def generate(
        self, inputs: dict[int, KartWmInput]
    ) -> dict[int, KartWmResult | NoStart]:
        """Start or step the race of every row in *inputs*, together, and return each row's outcome.

        A row whose ``world_id`` is new starts the race its ``start`` names and
        returns that race's last real frame. A row asking for a new race with
        no start, or a position without starting points, gets :class:`NoStart`
        and takes no part in the step; the others step.
        """
        if self._backend is None:
            raise RuntimeError("kart-wm model was not loaded")
        starts = self._backend.starts
        outcomes: dict[int, KartWmResult | NoStart] = {}
        new: dict[int, KartWmStart] = {}
        steps: dict[int, np.ndarray] = {}
        for row, input in inputs.items():
            race = self._races[row]
            if input.world_id != race.world_id:
                if input.start is None or not starts.get(input.start.position):
                    outcomes[row] = NoStart(
                        f"race {input.world_id} has no starting point"
                    )
                    continue
                new[row] = input.start
            else:
                steps[row] = np.array(
                    [key in input.keys for key in KEYS], dtype=np.float32
                )
        frames = self._backend.run(new, steps) if new or steps else {}
        for row in new:
            self._races[row] = _Race(world_id=inputs[row].world_id, index=0)
        for row in steps:
            self._races[row].index += 1
        for row in (*new, *steps):
            race = self._races[row]
            assert race.world_id is not None
            outcomes[row] = KartWmResult(
                frame=frames[row],
                world_id=race.world_id,
                index=race.index,
                starts=dict(starts),
            )
        return outcomes

    def reset(self, row: int) -> None:
        """Empty *row*: no race. The loaded weights stay."""
        if self._backend is not None:
            self._backend.clear(row)
        self._races[row] = _Race()
