"""Public Reactor schema for aap/mkds-wm: tracks, commands, state, and messages."""

from __future__ import annotations

from reactor_runtime import (
    InputField,
    InputState,
    MessageField,
    ModelMessage,
    Output,
    Video,
)

from mkds_ipc import DEFAULT_TRACK, MkdsStart


class MkdsOutput(Output):
    """Stream one 128x128 Mario Kart DS frame per step on `main_video` (stretch to 4:3)."""

    main_video: Video


class KeysChanged(ModelMessage):
    """Emitted after `set_key_state` with the keys held from the next frame."""

    pressed_keys: list[str] = MessageField(
        description=(
            "Keys held for every generated frame from the next one, in the order "
            "`up`, `down`, `left`, `right`, `drift`, `item`."
        )
    )


class RaceRestarted(ModelMessage):
    """Emitted after `reset` or `set_track` queues a new race."""

    track: str = MessageField(
        description="Course the new race starts on. Frame 0 is the real start-line frame."
    )


class StateUpdate(ModelMessage):
    """Emitted when held keys or course change, or when a viewer connects."""

    track: str = MessageField(description="Active Mario Kart DS course.")
    pressed_keys: list[str] = MessageField(
        description=(
            "Keys held for every generated frame from the next one, in the order "
            "`up`, `down`, `left`, `right`, `drift`, `item`."
        )
    )
    step_trained: int = MessageField(
        description="Training step of the active course checkpoint."
    )


class MkdsState(InputState):
    """Controls shared by everyone in one mkds-wm session."""

    paused: bool = InputField(
        default=False,
        description=(
            "True holds the race on its last frame; false resumes it from there. "
            "Held keys stay as they are."
        ),
    )
    _track: str = DEFAULT_TRACK
    _pressed_keys: frozenset[str] = frozenset()
    _world_id: int = 0
    _applied_world_id: int | None = None
    _race_start: MkdsStart | None = None
