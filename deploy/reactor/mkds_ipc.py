"""Plain data crossing between session runtimes (CPU) and the model server (GPU).

Kept free of both torch and reactor_runtime so session runtimes never import torch
and model tests run without reactor_runtime installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KEYS = ("up", "down", "left", "right", "drift", "item")
TRACKS = ("yoshi_falls", "moo_moo_farm", "waluigi_pinball", "delfino_square")
DEFAULT_TRACK = "yoshi_falls"


@dataclass(frozen=True)
class MkdsStart:
    """Course and RNG seed for a newly started or restarted race."""

    track: str
    seed: int


@dataclass(frozen=True)
class MkdsInput:
    """One session's step: the race id, optional start on a new race, and held keys."""

    world_id: int
    start: MkdsStart | None
    keys: frozenset[str]


@dataclass(frozen=True)
class MkdsResult:
    """One 128x128 RGB frame and its race metadata."""

    frame: np.ndarray  # contiguous uint8 (128, 128, 3) RGB
    track: str
    world_id: int
    index: int
    step_trained: int
