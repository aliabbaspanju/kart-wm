"""Reactor ModelServer half for aap/mkds-wm: steps up to max_batch sessions together on one GPU."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from reactor_runtime import get_weights_path
from reactor_runtime.core import Health, HealthStatus
from reactor_runtime.model_server import ModelServer, ServerRequest

from mkds_ipc import MkdsInput, MkdsResult
from mkds_model import MkdsModel

log = logging.getLogger(__name__)

REPORT_EVERY = 10.0  # seconds between throughput log lines


class MkdsServer(ModelServer[MkdsInput, MkdsResult]):
    """Holds all four MKDS course models + VAE once and batches active sessions together."""

    def __init__(self) -> None:
        super().__init__()
        self.model = MkdsModel()
        self.broken: str | None = None
        self._since = time.monotonic()
        self._steps = 0
        self._requests = 0
        self._busy = 0.0

    def load(self, config_path: Path | None) -> None:
        t0 = time.monotonic()
        self.model.load(get_weights_path(), rows=self.max_batch)
        self._since = time.monotonic()
        log.info(
            "mkds-wm model server ready: %d rows, tracks %s (loaded in %.1fs)",
            self.model.rows,
            self.model.tracks,
            time.monotonic() - t0,
        )

    def session_opened(self, slot: int, generation: int) -> None:
        if slot >= self.model.rows:
            raise ValueError(
                f"slot {slot} has no row: runtime.model_server.max_batch is {self.model.rows}, "
                "and model.resources.sessions.count must not be above it"
            )
        self.model.reset(slot)
        log.info("session runtime %d opened (generation %d)", slot, generation)

    def session_closed(self, slot: int, generation: int) -> None:
        if slot < self.model.rows:
            self.model.reset(slot)
        log.info("session runtime %d closed (generation %d)", slot, generation)

    def step(
        self, requests: list[ServerRequest[MkdsInput]]
    ) -> list[MkdsResult | Exception]:
        if self.broken is not None:
            raise RuntimeError(
                f"the engine failed and the model server is restarting: {self.broken}"
            )
        start = time.monotonic()
        try:
            outcomes = self.model.generate(
                {request.slot: request.payload for request in requests}
            )
        except Exception as exc:
            self.broken = repr(exc)
            raise
        self._report(len(requests), start, time.monotonic())
        return [outcomes[request.slot] for request in requests]

    def health(self) -> Health:
        if self.broken is not None:
            return Health(HealthStatus.UNHEALTHY, self.broken)
        return Health.healthy()

    def _report(self, requests: int, start: float, end: float) -> None:
        self._steps += 1
        self._requests += requests
        self._busy += end - start
        window = end - self._since
        if window < REPORT_EVERY:
            return
        log.info(
            "%d steps in %.0f s: %.1f sessions per step, mean step %.1f ms, busy %.0f%%",
            self._steps,
            window,
            self._requests / self._steps,
            1000.0 * self._busy / self._steps,
            100.0 * self._busy / window,
        )
        self._since, self._steps, self._requests, self._busy = end, 0, 0, 0.0
