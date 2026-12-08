"""The application half of kart-wm: what a client sees and steers.

This is the ``ReactorApp`` the runtime drives one step at a time. Each step
generates one frame of a SuperTuxKart race on the Lighthouse track from the
keys the client holds; no game engine runs. A race starts from one second of
real driving taken from a held-out drive, and the first frame a client sees is
the last of those real frames.

Each session runtime serves one session. Under ``self._engine`` it holds a
:class:`ModelClient` to the instance's model server (``kart_wm_server.py``),
which steps every session's race in one batch.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from reactor_runtime import (
    ApplicationError,
    ClientInfo,
    CommandError,
    InputField,
    ReactorApp,
    StepOutcome,
    connected,
    disconnected,
    event,
    session_ended,
    session_started,
)
from reactor_runtime.log import get_logger
from reactor_runtime.model_server import ModelClient, ResetRequired

from kart_wm_model import (
    KEYS,
    START_POSITIONS,
    KartWmInput,
    KartWmResult,
    KartWmStart,
)
from kart_wm_types import (
    KartWmOutput,
    KartWmState,
    KeysChanged,
    RaceRestarted,
    StateUpdate,
)

logger = get_logger(__name__)

# The model was trained on 15 fps play; faster playout would fast-forward the race.
PLAYBACK_FPS = 15
# Few queued frames keep the delay from a key press to its frame short.
PLAYBACK_BUFFER_FRAMES = 2


class KartWm(ReactorApp):
    """Drive a SuperTuxKart race that a world model generates frame by frame."""

    fps = PLAYBACK_FPS
    buffer_size = PLAYBACK_BUFFER_FRAMES
    state: KartWmState

    def __init__(self) -> None:
        super().__init__()
        # How many starting points each position offers, as the model last reported.
        self._starts: dict[str, int] = {}
        self._rng = np.random.default_rng()

    def load(self, config_path: Path | None) -> None:
        """Connect to the instance's model server, which holds the weights for every session.

        A lost model server ends this session runtime, and the deployment
        starts it again.
        """
        self._engine: ModelClient[KartWmInput, KartWmResult] = ModelClient.connect(
            on_lost=self.crash
        )

    @session_started
    async def _start_session(self) -> None:
        """Empty this session's row on the model server and queue its first race."""
        await asyncio.to_thread(self._engine.reset)
        self._queue_race("anywhere")

    @session_ended
    async def _end_session(self) -> None:
        """Drop the race so the row holds nothing for the next session."""
        self.output.flush()
        await asyncio.to_thread(self._engine.reset)

    @connected
    async def _connected(self, client: ClientInfo) -> None:
        """Send the held keys to one joining viewer."""
        await client.send(self._state_update())

    @disconnected
    async def _disconnected(self) -> None:
        """Release the held keys when a viewer leaves, so the kart does not drive on."""
        self.state._pressed_keys = frozenset()
        await self.send(self._state_update())

    @event(
        name="set_key_state",
        description=(
            "Hold or release one key from the next generated frame until changed. Emits "
            "`keys_changed` and broadcasts `state_update`. A `key` outside the listed values "
            "is refused before the command runs."
        ),
    )
    async def set_key_state(
        self,
        key: str = InputField(
            default="up",
            choices=list(KEYS),
            description=(
                "Key to change: `up` accelerates, `down` brakes and reverses, `left` and "
                "`right` steer, `drift` drifts through a turn, `nitro` boosts, `fire` uses "
                "an item, `rescue` puts the kart back on the track. The model learned "
                "`nitro`, `fire` and `rescue` from few examples, so their effect is weak."
            ),
        ),
        pressed: bool = InputField(
            default=True,
            description=(
                "True holds `key` from the next generated frame until released; false "
                "releases it. `reset` releases every key."
            ),
        ),
    ) -> KeysChanged:
        """Update one held key and return the keys now held."""
        if pressed:
            self.state._pressed_keys = self.state._pressed_keys.union((key,))
        else:
            self.state._pressed_keys = self.state._pressed_keys.difference((key,))
        await self.send(self._state_update())
        return KeysChanged(pressed_keys=self._held())

    @event(
        name="reset",
        description=(
            "Start a new race from another held-out second of real driving, from the next "
            "frame, and release every key. Emits `race_restarted` and broadcasts "
            "`state_update`. Fails with `no_start` when the held-out drives hold no starting "
            "point at `start`."
        ),
    )
    async def reset(
        self,
        start: str = InputField(
            default="anywhere",
            choices=list(START_POSITIONS),
            description=(
                'Where the new race begins: "anywhere" on the lap, or just past the '
                'start/finish "line".'
            ),
        ),
    ) -> RaceRestarted:
        """Queue a new race and return where it begins."""
        if self._starts and not self._starts.get(start):
            raise CommandError("no_start", f"No held-out drive starts at {start!r}.")
        self._queue_race(start)
        await self.send(self._state_update())
        return RaceRestarted(start=start)

    async def process_input(self) -> KartWmInput:
        """Refuse while paused; otherwise carry the held keys and any new race."""
        if self.state.paused:
            raise ApplicationError("paused")
        fresh = self.state._world_id != self.state._applied_world_id
        return KartWmInput(
            world_id=self.state._world_id,
            start=self.state._race_start if fresh else None,
            keys=self.state._pressed_keys,
        )

    def generate(self, input: KartWmInput) -> KartWmResult:
        """One step of the race. The model server does the work, with the other sessions' steps."""
        return self._engine.step(input)

    async def process_output(self, outcome: StepOutcome) -> KartWmOutput | None:
        """Record which race the model holds and publish its frame."""
        if isinstance(outcome.error, ResetRequired):
            # The model server holds no race for this session: the reset at the
            # session's start did not finish. Reset now; the next step starts the
            # race again from its start.
            await asyncio.to_thread(self._engine.reset)
            self.state._applied_world_id = None
            return None
        if outcome.error is not None:
            # process_input() always carries the start of a new race, so the model
            # raises nothing a client can repair: this is a bug, a GPU fault the
            # model server reports as unhealthy, or a lost model server.
            raise outcome.error
        result: KartWmResult = outcome.result
        self.state._applied_world_id = result.world_id
        self._starts = result.starts
        return KartWmOutput(main_video=result.frame)

    def _queue_race(self, position: str) -> None:
        """Cut playout, release the keys and ask for a new race at ``position``."""
        self.output.flush()
        self.state._pressed_keys = frozenset()
        self.state._world_id += 1
        self.state._race_start = KartWmStart(
            position=position,
            draw=int(self._rng.integers(2**31)),
            seed=int(self._rng.integers(2**31)),
        )

    def _held(self) -> list[str]:
        """Return the held keys in ``KEYS`` order."""
        return [key for key in KEYS if key in self.state._pressed_keys]

    def _state_update(self) -> StateUpdate:
        """Describe the shared controls for every viewer."""
        return StateUpdate(pressed_keys=self._held())
