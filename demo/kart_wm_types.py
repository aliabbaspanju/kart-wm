"""Define the public Reactor schema for kart-wm."""

from __future__ import annotations

from reactor_runtime import (
    InputField,
    InputState,
    MessageField,
    ModelMessage,
    Output,
    Video,
)

from kart_wm_model import KartWmStart


class KartWmOutput(Output):
    """Stream one 128×128 SuperTuxKart frame per step on `main_video`."""

    main_video: Video


class KeysChanged(ModelMessage):
    """Emitted after `set_key_state` with the keys held from the next frame."""

    pressed_keys: list[str] = MessageField(
        description=(
            "Keys held for every generated frame from the next one, in the order `up`, "
            "`down`, `left`, `right`, `drift`, `nitro`, `fire`, `rescue`."
        )
    )


class RaceRestarted(ModelMessage):
    """Emitted after `reset` queues a new race."""

    start: str = MessageField(
        description=(
            'Where the new race begins: "anywhere" on the lap or just past the start/finish '
            '"line". Its first frame is a real frame from a held-out drive.'
        )
    )


class StateUpdate(ModelMessage):
    """Emitted when the held keys change or a viewer connects."""

    pressed_keys: list[str] = MessageField(
        description=(
            "Keys held for every generated frame from the next one, in the order `up`, "
            "`down`, `left`, `right`, `drift`, `nitro`, `fire`, `rescue`."
        )
    )


class KartWmState(InputState):
    """Hold the controls shared by everyone in one kart-wm session."""

    paused: bool = InputField(
        default=False,
        description=(
            "True holds the race on its last frame; false resumes it from there. The held "
            "keys stay as they are."
        ),
    )
    _pressed_keys: frozenset[str] = frozenset()
    _world_id: int = 0
    _applied_world_id: int | None = None
    _race_start: KartWmStart | None = None
