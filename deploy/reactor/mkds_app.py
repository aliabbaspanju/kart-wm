"""Reactor application half for aap/mkds-wm: one session runtime per connected player."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from reactor_runtime import (
    ApplicationError,
    ClientInfo,
    InputField,
    ReactorApp,
    StepOutcome,
    connected,
    disconnected,
    event,
    get_logger,
    session_ended,
    session_started,
)
from reactor_runtime.model_server import ModelClient, ResetRequired

from mkds_ipc import DEFAULT_TRACK, KEYS, TRACKS, MkdsInput, MkdsResult, MkdsStart
from mkds_types import KeysChanged, MkdsOutput, MkdsState, RaceRestarted, StateUpdate

logger = get_logger(__name__)

# Trained on 15 fps DS gameplay; faster playout would fast-forward the race.
PLAYBACK_FPS = 15
# Small playout buffer keeps input-to-frame latency snappy.
PLAYBACK_BUFFER_FRAMES = 2


class MkdsApp(ReactorApp):
    """Drive a Mario Kart DS race generated frame by frame from held keys."""

    fps = PLAYBACK_FPS
    buffer_size = PLAYBACK_BUFFER_FRAMES
    state: MkdsState

    def __init__(self) -> None:
        super().__init__()
        self._step_trained = 100000
        self._rng = np.random.default_rng()

    def load(self, config_path: Path | None) -> None:
        """Connect to the instance's model server, which holds the weights for all sessions."""
        self._engine: ModelClient[MkdsInput, MkdsResult] = ModelClient.connect(
            on_lost=self.crash
        )

    @session_started
    async def _start_session(self) -> None:
        """Empty this session's row on the model server and queue its first race."""
        await asyncio.to_thread(self._engine.reset)
        self._queue_race(DEFAULT_TRACK)

    @session_ended
    async def _end_session(self) -> None:
        """Drop the race so the row holds nothing for the next session."""
        self.output.flush()
        await asyncio.to_thread(self._engine.reset)

    @connected
    async def _connected(self, client: ClientInfo) -> None:
        """Send the current course and held keys to one joining viewer."""
        await client.send(self._state_update())

    @disconnected
    async def _disconnected(self) -> None:
        """Release held keys when a viewer leaves so the kart does not keep driving."""
        self.state._pressed_keys = frozenset()
        await self.send(self._state_update())

    @event(
        name="set_key_state",
        description=(
            "Hold or release one key from the next generated frame until changed. "
            "Emits `keys_changed` and broadcasts `state_update`."
        ),
    )
    async def set_key_state(
        self,
        key: str = InputField(
            default="up",
            choices=list(KEYS),
            description=(
                "Key to change: `up` accelerates, `down` brakes/reverses, `left` and "
                "`right` steer, `drift` drifts, `item` uses an item."
            ),
        ),
        pressed: bool = InputField(
            default=True,
            description=(
                "True holds `key` from the next generated frame until released; "
                "false releases it. `reset` and `set_track` release every key."
            ),
        ),
    ) -> KeysChanged:
        if pressed:
            self.state._pressed_keys = self.state._pressed_keys.union((key,))
        else:
            self.state._pressed_keys = self.state._pressed_keys.difference((key,))
        await self.send(self._state_update())
        return KeysChanged(pressed_keys=self._held())

    @event(
        name="set_track",
        description=(
            "Switch to a Mario Kart DS course at the start line and release all keys. "
            "Emits `race_restarted` and broadcasts `state_update`."
        ),
    )
    async def set_track(
        self,
        track: str = InputField(
            default=DEFAULT_TRACK,
            choices=list(TRACKS),
            description="Course to race on: yoshi_falls, moo_moo_farm, waluigi_pinball, or delfino_square.",
        ),
    ) -> RaceRestarted:
        self._queue_race(track)
        await self.send(self._state_update())
        return RaceRestarted(track=track)

    @event(
        name="reset",
        description=(
            "Restart the current course from the start line and release all keys. "
            "Emits `race_restarted` and broadcasts `state_update`."
        ),
    )
    async def reset(self) -> RaceRestarted:
        self._queue_race(self.state._track)
        await self.send(self._state_update())
        return RaceRestarted(track=self.state._track)

    async def process_input(self) -> MkdsInput:
        if self.state.paused:
            raise ApplicationError("paused")
        fresh = self.state._world_id != self.state._applied_world_id
        return MkdsInput(
            world_id=self.state._world_id,
            start=self.state._race_start if fresh else None,
            keys=self.state._pressed_keys,
        )

    def generate(self, input: MkdsInput) -> MkdsResult:
        return self._engine.step(input)

    async def process_output(self, outcome: StepOutcome) -> MkdsOutput | None:
        if isinstance(outcome.error, ResetRequired):
            await asyncio.to_thread(self._engine.reset)
            self.state._applied_world_id = None
            return None
        if outcome.error is not None:
            raise outcome.error
        result: MkdsResult = outcome.result
        self.state._applied_world_id = result.world_id
        self._step_trained = result.step_trained
        return MkdsOutput(main_video=result.frame)

    def _queue_race(self, track: str) -> None:
        """Cut playout, release keys, and queue a fresh race on *track*."""
        self.output.flush()
        self.state._track = track
        self.state._pressed_keys = frozenset()
        self.state._world_id += 1
        self.state._race_start = MkdsStart(
            track=track,
            seed=int(self._rng.integers(2**31)),
        )

    def _held(self) -> list[str]:
        return [key for key in KEYS if key in self.state._pressed_keys]

    def _state_update(self) -> StateUpdate:
        return StateUpdate(
            track=self.state._track,
            pressed_keys=self._held(),
            step_trained=self._step_trained,
        )
