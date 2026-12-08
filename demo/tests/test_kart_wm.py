"""Test the kart-wm application half with a fake model server, the model half with a fake GPU,
and the model server adapter with a fake model."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from reactor_runtime import ApplicationError, CommandError, StepOutcome
from reactor_runtime.core import HealthStatus
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.model_server import ResetRequired, ServerRequest

import kart_wm_assets
import kart_wm_backend
import kart_wm_model
from kart_wm import KartWm
from kart_wm_model import (
    KartWmInput,
    KartWmModel,
    KartWmResult,
    KartWmStart,
    NoStart,
)
from kart_wm_server import KartWmServer
from kart_wm_types import (
    KartWmOutput,
    KartWmState,
    KeysChanged,
    RaceRestarted,
    StateUpdate,
)

FRAME = np.zeros((128, 128, 3), dtype=np.uint8)
STARTS = {"anywhere": 40, "line": 3}


class _FakeClient:
    """Stand in for the ModelClient: record the steps and answer like the model server."""

    def __init__(self, starts: dict[str, int]) -> None:
        self.inputs: list[KartWmInput] = []
        self.resets = 0
        self.error: Exception | None = None
        self.starts = starts
        self._world_id: int | None = None
        self._index = 0

    def step(self, input: KartWmInput) -> KartWmResult:
        self.inputs.append(input)
        if self.error is not None:
            raise self.error
        if input.world_id != self._world_id:
            self._world_id, self._index = input.world_id, 0
        else:
            self._index += 1
        return KartWmResult(
            frame=FRAME, world_id=input.world_id, index=self._index, starts=self.starts
        )

    def reset(self) -> None:
        self.resets += 1
        self._world_id = None


class _Viewer:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    async def send(self, message: Any) -> None:
        self.messages.append(message)


def _app(starts: dict[str, int] | None = None) -> tuple[KartWm, _FakeClient, list[Any]]:
    app = KartWm()
    client = _FakeClient(starts or STARTS)
    app._engine = client  # type: ignore[assignment]
    app.state = KartWmState()
    messages: list[Any] = []

    async def record(message: Any) -> None:
        messages.append(message)

    app.send = record  # type: ignore[method-assign]
    asyncio.run(app._start_session())
    return app, client, messages


def _step(app: KartWm) -> KartWmOutput | None:
    async def run() -> KartWmOutput | None:
        input = await app.process_input()
        try:
            result = app.generate(input)
        except (
            Exception
        ) as error:  # the runtime hands a model error to process_output()
            return await app.process_output(StepOutcome(error=error, elapsed=0.01))
        return await app.process_output(StepOutcome(result=result, elapsed=0.01))

    return asyncio.run(run())


def test_contract_publishes_the_commands_and_messages() -> None:
    contract = ModelContract.of(KartWm)
    assert set(contract.commands) == {"set_key_state", "reset", "set_paused"}
    document = contract.render_schema().to_openapi()
    assert set(document["webhooks"]) == {
        "keys_changed",
        "race_restarted",
        "state_update",
    }
    assert all(
        "Emits" in contract.commands[name].description
        for name in ("set_key_state", "reset")
    )
    assert all(
        field.info.description
        for command in contract.commands.values()
        for field in command.command.__command_fields__.values()
    )


def test_playout_is_pinned_to_the_training_rate() -> None:
    assert KartWm.fps == 15
    assert KartWm.buffer_size == 2


def test_a_session_starts_on_an_empty_row() -> None:
    _, client, _ = _app()
    assert client.resets == 1


def test_a_new_race_carries_its_start_once() -> None:
    app, client, _ = _app()
    first = _step(app)
    _step(app)

    assert isinstance(first, KartWmOutput)
    assert client.inputs[0].start is not None
    assert client.inputs[0].start.position == "anywhere"
    assert client.inputs[1].start is None
    assert client.inputs[1].world_id == client.inputs[0].world_id


def test_a_paused_step_never_reaches_the_model() -> None:
    app, client, _ = _app()
    app.state.paused = True

    with pytest.raises(ApplicationError, match="paused"):
        asyncio.run(app.process_input())
    assert client.inputs == []


def test_held_keys_reach_the_next_step_and_are_broadcast() -> None:
    app, client, messages = _app()
    _step(app)

    reply = asyncio.run(app.set_key_state("left", True))
    asyncio.run(app.set_key_state("up", True))
    _step(app)
    asyncio.run(app.set_key_state("left", False))
    _step(app)

    assert reply == KeysChanged(pressed_keys=["left"])
    assert messages == [
        StateUpdate(pressed_keys=["left"]),
        StateUpdate(pressed_keys=["up", "left"]),
        StateUpdate(pressed_keys=["up"]),
    ]
    assert client.inputs[1].keys == frozenset({"up", "left"})
    assert client.inputs[2].keys == frozenset({"up"})


def test_reset_starts_a_new_race_at_the_requested_position() -> None:
    app, client, messages = _app()
    _step(app)
    asyncio.run(app.set_key_state("up", True))
    messages.clear()

    reply = asyncio.run(app.reset("line"))
    _step(app)

    assert reply == RaceRestarted(start="line")
    assert messages == [StateUpdate(pressed_keys=[])]
    fresh = client.inputs[-1]
    assert fresh.world_id == client.inputs[0].world_id + 1
    assert fresh.start is not None and fresh.start.position == "line"
    assert fresh.keys == frozenset()


def test_reset_refuses_a_position_without_starts_and_sends_nothing() -> None:
    app, client, messages = _app({"anywhere": 40, "line": 0})
    _step(app)
    world_id = app.state._world_id

    with pytest.raises(CommandError) as refused:
        asyncio.run(app.reset("line"))

    assert refused.value.code == "no_start"
    assert messages == []
    assert app.state._world_id == world_id


def test_a_model_error_is_raised_and_the_race_start_is_kept() -> None:
    app, client, _ = _app()
    client.error = RuntimeError("GPU fault")

    with pytest.raises(RuntimeError, match="GPU fault"):
        _step(app)

    client.error = None
    _step(app)
    assert client.inputs[0].start is not None
    assert client.inputs[1].start == client.inputs[0].start


def test_a_lost_row_is_reset_and_the_race_starts_again() -> None:
    app, client, _ = _app()
    _step(app)
    _step(app)
    client.error = ResetRequired("the model server holds no state for this session")

    assert _step(app) is None

    client.error = None
    _step(app)
    assert client.resets == 2
    assert client.inputs[-1].start == client.inputs[0].start
    assert client.inputs[-1].world_id == client.inputs[0].world_id


def test_a_joining_viewer_gets_the_held_keys() -> None:
    app, _, _ = _app()
    app.state._pressed_keys = frozenset({"drift", "up"})
    viewer = _Viewer()

    asyncio.run(app._connected(viewer))  # type: ignore[arg-type]

    assert viewer.messages == [StateUpdate(pressed_keys=["up", "drift"])]


def test_a_leaving_viewer_releases_the_keys() -> None:
    app, _, messages = _app()
    app.state._pressed_keys = frozenset({"up"})

    asyncio.run(app._disconnected())

    assert app.state._pressed_keys == frozenset()
    assert messages == [StateUpdate(pressed_keys=[])]


def test_session_end_empties_the_row() -> None:
    app, client, _ = _app()
    _step(app)

    asyncio.run(app._end_session())

    assert client.resets == 2


class _FakeBackend:
    """Stand in for the GPU work and record what the model half asks of it."""

    starts = {"anywhere": 10, "line": 2}
    checkpoint_step = 100_000

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def run(
        self, starts: dict[int, KartWmStart], steps: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        self.calls.append(
            ("run", dict(starts), {row: keys.tolist() for row, keys in steps.items()})
        )
        return {row: FRAME for row in (*starts, *steps)}

    def clear(self, row: int) -> None:
        self.calls.append(("clear", row))


def _model(rows: int = 3) -> tuple[KartWmModel, _FakeBackend]:
    model = KartWmModel()
    backend = _FakeBackend()
    model._backend = backend
    model._races = [kart_wm_model._Race() for _ in range(rows)]
    return model, backend


def test_model_starts_a_race_then_steps_it_with_the_keys_in_dataset_order() -> None:
    model, backend = _model()
    start = KartWmStart(position="line", draw=1, seed=7)

    first = model.generate(
        {0: KartWmInput(world_id=1, start=start, keys=frozenset({"up"}))}
    )[0]
    second = model.generate(
        {
            0: KartWmInput(
                world_id=1, start=None, keys=frozenset({"up", "right", "drift"})
            )
        }
    )[0]

    assert isinstance(first, KartWmResult) and isinstance(second, KartWmResult)
    assert (first.world_id, first.index) == (1, 0)
    assert (second.world_id, second.index) == (1, 1)
    assert first.starts == {"anywhere": 10, "line": 2}
    assert backend.calls == [
        ("run", {0: start}, {}),
        ("run", {}, {0: [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]}),
    ]


def test_model_steps_every_asking_row_in_one_call() -> None:
    model, backend = _model()
    a, b = KartWmStart("anywhere", 0, 0), KartWmStart("line", 3, 1)
    model.generate(
        {0: KartWmInput(1, a, frozenset()), 2: KartWmInput(1, b, frozenset())}
    )
    backend.calls.clear()

    outcomes = model.generate(
        {
            0: KartWmInput(1, None, frozenset({"up"})),
            1: KartWmInput(4, a, frozenset()),
            2: KartWmInput(1, None, frozenset()),
        }
    )

    assert len(backend.calls) == 1
    _, started, stepped = backend.calls[0]
    assert started == {1: a} and set(stepped) == {0, 2}
    assert [outcomes[row].index for row in (0, 1, 2)] == [1, 0, 1]  # type: ignore[union-attr]


def test_a_row_without_a_start_fails_alone() -> None:
    model, backend = _model()
    a = KartWmStart("anywhere", 0, 0)
    model.generate({0: KartWmInput(1, a, frozenset())})

    outcomes = model.generate(
        {0: KartWmInput(1, None, frozenset()), 1: KartWmInput(1, None, frozenset())}
    )

    assert isinstance(outcomes[1], NoStart)
    assert isinstance(outcomes[0], KartWmResult)
    assert backend.calls[-1] == ("run", {}, {0: [0.0] * 8})


def test_a_position_without_starts_fails_alone() -> None:
    model, backend = _model()
    backend.starts = {"anywhere": 10, "line": 0}

    outcomes = model.generate(
        {0: KartWmInput(1, KartWmStart("line", 0, 0), frozenset())}
    )

    assert isinstance(outcomes[0], NoStart)
    assert backend.calls == []


def test_model_reset_drops_the_row() -> None:
    model, backend = _model()
    start = KartWmStart(position="anywhere", draw=0, seed=0)
    model.generate({1: KartWmInput(world_id=1, start=start, keys=frozenset())})

    model.reset(1)

    assert backend.calls[-1] == ("clear", 1)
    assert isinstance(
        model.generate({1: KartWmInput(1, None, frozenset())})[1], NoStart
    )


def test_graph_sizes_cover_every_batch_up_to_the_rows() -> None:
    assert kart_wm_backend.graph_sizes(1) == [1]
    assert kart_wm_backend.graph_sizes(20) == [1, 2, 4, 8, 16, 20]
    assert kart_wm_backend.graph_sizes(16) == [1, 2, 4, 8, 16]


class _FakeModel:
    rows = 2
    starts = STARTS

    def __init__(self) -> None:
        self.resets: list[int] = []
        self.error: Exception | None = None

    def generate(self, inputs: dict[int, KartWmInput]) -> dict[int, Any]:
        if self.error is not None:
            raise self.error
        return {
            row: KartWmResult(FRAME, i.world_id, 0, STARTS) for row, i in inputs.items()
        }

    def reset(self, row: int) -> None:
        self.resets.append(row)


def _server() -> tuple[KartWmServer, _FakeModel]:
    server = KartWmServer()
    model = _FakeModel()
    server.model = model  # type: ignore[assignment]
    return server, model


def test_server_answers_each_request_in_order_by_slot() -> None:
    server, _ = _server()
    requests = [
        ServerRequest(
            slot=1,
            generation=1,
            payload=KartWmInput(5, None, frozenset()),
            session_id=None,
        ),
        ServerRequest(
            slot=0,
            generation=1,
            payload=KartWmInput(7, None, frozenset()),
            session_id=None,
        ),
    ]

    results = server.step(requests)

    assert [r.world_id for r in results] == [5, 7]  # type: ignore[union-attr]


def test_server_refuses_a_slot_beyond_the_batch_and_empties_rows() -> None:
    server, model = _server()
    server.session_opened(1, 1)
    server.session_closed(1, 1)
    with pytest.raises(ValueError, match="max_batch"):
        server.session_opened(2, 1)
    assert model.resets == [1, 1]


def test_an_engine_failure_makes_the_server_unhealthy() -> None:
    server, model = _server()
    model.error = RuntimeError("CUDA error")
    request = ServerRequest(
        slot=0, generation=1, payload=KartWmInput(1, None, frozenset()), session_id=None
    )

    with pytest.raises(RuntimeError):
        server.step([request])

    assert server.health().status is HealthStatus.UNHEALTHY
    with pytest.raises(RuntimeError, match="restarting"):
        server.step([request])


@pytest.mark.parametrize("module", [kart_wm_model, kart_wm_backend, kart_wm_assets])
def test_model_half_imports_nothing_from_the_runtime(module: Any) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported |= {
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert not any(name.split(".")[0] == "reactor_runtime" for name in imported)
