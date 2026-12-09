"""Hardened local batched WebSocket server for Mario Kart DS World Model.

Reuses deploy/reactor/mkds_model.py (bf16 + CUDA graphs, ~1.5 GB VRAM) to serve
up to LOCAL_MAX_PLAYERS concurrent races at 15 fps over WebSocket, behind a
Cloudflare Tunnel (wss://) with HMAC-SHA256 single-use admission tokens issued
by /api/reactor-queue/ on Vercel.

Security controls:
- Binds strictly to 127.0.0.1 (loopback only; never exposed to LAN/WAN directly).
- Enforces WebSocket Origin allowlist (alipanju.com, *.vercel.app, localhost).
- Requires short-lived single-use HMAC-SHA256 admission tokens (LOCAL_GPU_SECRET)
  so visitors cannot bypass the Redis FIFO queue or open multiple connections.
- Hard player cap, 1 KiB max WS message size, per-socket rate limit, 30 s idle
  timeout, 5 min max session duration, zero file/shell/admin endpoints.
- Heartbeats availability to Upstash Redis with a 15 s TTL (and deletes its key
  on clean shutdown), so stopping this process fails over cleanly to Reactor.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import logging
import os
import queue
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from PIL import Image

DEPLOY_DIR = Path(__file__).resolve().parent
REACTOR_DIR = DEPLOY_DIR / "reactor"
if str(REACTOR_DIR) not in sys.path:
    sys.path.insert(0, str(REACTOR_DIR))

from mkds_ipc import DEFAULT_TRACK, KEYS, TRACKS, MkdsInput, MkdsResult, MkdsStart  # noqa: E402
from mkds_model import MkdsModel  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [local-gpu] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("local-gpu")

HOST = "127.0.0.1"
PORT = int(os.environ.get("LOCAL_GPU_PORT", "8765"))
MAX_PLAYERS = int(os.environ.get("LOCAL_MAX_PLAYERS", "10"))
FPS = 15
FRAME_PERIOD = 1.0 / FPS
JPEG_QUALITY = int(os.environ.get("LOCAL_JPEG_QUALITY", "84"))
IDLE_SECONDS = 30.0
SESSION_SECONDS = 300.0
MAX_MSG_BYTES = 1024
MAX_MSGS_PER_SEC = 35
TOKEN_MAX_TTL = 60
REDIS_NODE_KEY = "mkds:local:node"
REDIS_TTL_SECONDS = 15

_extra_origins = [
    re.escape(o.strip().rstrip("/"))
    for o in os.environ.get("LOCAL_ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]
_origin_patterns = [
    r"^https://[a-z0-9-]+\.vercel\.app$",
    r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    *[f"^{p}$" for p in _extra_origins],
]
ALLOWED_ORIGIN_RE = re.compile("|".join(_origin_patterns), re.IGNORECASE)
VALID_JTI_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")
KEY_NAMES = list(KEYS)  # ("up", "down", "left", "right", "drift", "item")


@dataclass
class PlayerSlot:
    row: int
    ws: web.WebSocketResponse
    send_q: asyncio.Queue[bytes | str]
    track: str = DEFAULT_TRACK
    world_id: int = 1
    seed: int = 0
    started_sent: bool = False
    keys: frozenset[str] = field(default_factory=frozenset)
    connected_at: float = field(default_factory=time.monotonic)
    last_input: float = field(default_factory=time.monotonic)
    last_stats: float = 0.0
    step_trained: int = 100000
    closed: bool = False


class TokenVerifier:
    """Verifies short-lived single-use HMAC-SHA256 admission tokens."""

    def __init__(self, secret: str) -> None:
        self._secret = secret.encode("utf-8")
        self._used: dict[str, float] = {}
        self._lock = threading.Lock()

    def verify_and_consume(self, token: str) -> tuple[bool, str]:
        if not token or len(token) > 256:
            return False, "missing token"
        parts = token.split(".")
        if len(parts) != 3:
            return False, "malformed token"
        jti, exp_s, sig = parts
        if not VALID_JTI_RE.match(jti):
            return False, "invalid jti"
        try:
            exp = int(exp_s)
        except ValueError:
            return False, "invalid exp"

        now = time.time()
        if exp < now - 5:
            return False, "expired token"
        if exp > now + TOKEN_MAX_TTL:
            return False, "ttl too long"

        expected = hmac.new(self._secret, f"{jti}.{exp_s}".encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            return False, "bad signature"

        with self._lock:
            # Prune expired replay entries.
            cutoff = now - (TOKEN_MAX_TTL + 30)
            if len(self._used) > 256:
                self._used = {k: v for k, v in self._used.items() if v > cutoff}
            if jti in self._used:
                return False, "replayed token"
            self._used[jti] = now
        return True, jti


class LocalGpuServer:
    def __init__(self, weights_dir: Path, max_players: int, secret: str) -> None:
        self.weights_dir = weights_dir
        self.max_players = max_players
        self.verifier = TokenVerifier(secret)

        self.model = MkdsModel()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.slots: dict[int, PlayerSlot] = {}
        self.free_rows: list[int] = list(range(max_players))
        self.slots_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.gpu_thread: threading.Thread | None = None
        self.encode_thread: threading.Thread | None = None
        self.encode_q: queue.Queue[list[tuple[PlayerSlot, Any, int, bool]]] = queue.Queue(maxsize=2)
        self.encode_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jpeg")
        self.current_fps: float = float(FPS)

        self.redis_url = (os.environ.get("KV_REST_API_URL") or "").strip().rstrip("/")
        self.redis_token = (os.environ.get("KV_REST_API_TOKEN") or "").strip()
        self.public_ws_url = (os.environ.get("LOCAL_PUBLIC_WS_URL") or "").strip()

    def load_model(self) -> None:
        t0 = time.monotonic()
        log.info("Loading MkdsModel (max_batch=%d) from %s ...", self.max_players, self.weights_dir)
        self.model.load(self.weights_dir, self.max_players)
        log.info("MkdsModel ready in %.1fs", time.monotonic() - t0)

    def active_count(self) -> int:
        with self.slots_lock:
            return len(self.slots)

    def _allocate_slot(self, ws: web.WebSocketResponse) -> PlayerSlot | None:
        with self.slots_lock:
            if not self.free_rows:
                return None
            row = self.free_rows.pop(0)
            slot = PlayerSlot(
                row=row,
                ws=ws,
                send_q=asyncio.Queue(maxsize=3),
                seed=int(time.time_ns() & 0x7FFFFFFF),
            )
            self.slots[row] = slot
            return slot

    def _release_slot(self, slot: PlayerSlot) -> None:
        with self.slots_lock:
            slot.closed = True
            if self.slots.get(slot.row) is slot:
                del self.slots[slot.row]
                self.free_rows.append(slot.row)
                self.free_rows.sort()

    def _enqueue_from_gpu(self, slot: PlayerSlot, item: bytes | str) -> None:
        if slot.closed or self.loop is None:
            return

        def _put() -> None:
            if slot.closed:
                return
            q = slot.send_q
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                pass

        self.loop.call_soon_threadsafe(_put)

    @staticmethod
    def _encode_jpeg(frame: Any) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=JPEG_QUALITY)
        return buf.getvalue()

    def _encode_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                batch = self.encode_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if not batch:
                continue
            # Encode all frames in this step in parallel on CPU while GPU runs the next step.
            jpegs = (
                [self._encode_jpeg(batch[0][1])]
                if len(batch) == 1
                else list(self.encode_pool.map(self._encode_jpeg, [item[1] for item in batch]))
            )
            fps_val = round(self.current_fps, 1)
            for (slot, _frame, step_trained, send_stats), jpg in zip(batch, jpegs):
                if slot.closed:
                    continue
                self._enqueue_from_gpu(slot, jpg)
                if send_stats:
                    self._enqueue_from_gpu(slot, json.dumps({"fps": fps_val, "step": step_trained}))

    def _gpu_loop(self) -> None:
        log.info("GPU batch loop started (max_batch=%d, target=%d fps)", self.max_players, FPS)
        step_times: list[float] = []
        last_log = time.monotonic()
        batch_sizes: list[int] = []

        while not self.stop_event.is_set():
            t0 = time.monotonic()
            inputs: dict[int, MkdsInput] = {}
            active_slots: dict[int, PlayerSlot] = {}
            stale_rows: list[int] = []

            with self.slots_lock:
                for row, slot in list(self.slots.items()):
                    if slot.closed:
                        stale_rows.append(row)
                        continue
                    if not slot.started_sent:
                        continue
                    inputs[row] = MkdsInput(
                        world_id=slot.world_id,
                        start=MkdsStart(track=slot.track, seed=slot.seed),
                        keys=slot.keys,
                    )
                    active_slots[row] = slot

            for row in stale_rows:
                self.model.reset(row)

            if not inputs:
                time.sleep(0.02)
                continue

            try:
                outcomes = self.model.generate(inputs)
            except Exception:
                log.exception("model.generate failed")
                time.sleep(0.05)
                continue

            now = time.monotonic()
            batch: list[tuple[PlayerSlot, Any, int, bool]] = []
            for row, res in outcomes.items():
                slot = active_slots.get(row)
                if slot is None or slot.closed or not isinstance(res, MkdsResult):
                    continue
                slot.step_trained = res.step_trained
                send_stats = (now - slot.last_stats) >= 1.0
                if send_stats:
                    slot.last_stats = now
                batch.append((slot, res.frame, res.step_trained, send_stats))

            if batch:
                if self.encode_q.full():
                    try:
                        self.encode_q.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.encode_q.put_nowait(batch)
                except queue.Full:
                    pass

            elapsed = time.monotonic() - t0
            step_times.append(elapsed)
            batch_sizes.append(len(inputs))
            if now - last_log >= 10.0 and step_times:
                n = len(step_times)
                mean_ms = (sum(step_times) / n) * 1000.0
                mean_b = sum(batch_sizes) / n
                self.current_fps = min(float(FPS), n / max(0.001, now - last_log))
                log.info(
                    "%d steps in 10s: %.1f players/step, mean %.1f ms, %.1f fps",
                    n, mean_b, mean_ms, self.current_fps,
                )
                step_times.clear()
                batch_sizes.clear()
                last_log = now

            sleep_for = FRAME_PERIOD - (time.monotonic() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {"ok": True, "active": self.active_count(), "capacity": self.max_players}
        )

    async def handle_ws(self, request: web.Request) -> web.StreamResponse:
        origin = request.headers.get("Origin", "")
        if not origin or not ALLOWED_ORIGIN_RE.match(origin):
            log.warning("Rejected WS from disallowed origin: %r", origin)
            return web.Response(status=403, text="Forbidden origin")

        token = request.query.get("token", "")
        ok, info = self.verifier.verify_and_consume(token)
        if not ok:
            log.warning("Rejected WS (%s)", info)
            return web.Response(status=401, text="Unauthorized")

        if self.active_count() >= self.max_players:
            return web.Response(status=503, text="Full")

        ws = web.WebSocketResponse(max_msg_size=MAX_MSG_BYTES, heartbeat=20.0)
        await ws.prepare(request)

        slot = self._allocate_slot(ws)
        if slot is None:
            await ws.close(code=1013, message=b"Full")
            return ws

        log.info("Slot %d opened (active=%d/%d)", slot.row, self.active_count(), self.max_players)

        async def sender() -> None:
            try:
                while not slot.closed and not ws.closed:
                    now = time.monotonic()
                    if now - slot.last_input > IDLE_SECONDS:
                        await ws.send_str(json.dumps({"error": "idle"}))
                        break
                    if now - slot.connected_at > SESSION_SECONDS:
                        await ws.send_str(
                            json.dumps({"error": "Session limit reached (5 min). Press Play again to rejoin."})
                        )
                        break
                    try:
                        item = await asyncio.wait_for(slot.send_q.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if isinstance(item, bytes):
                        await ws.send_bytes(item)
                    else:
                        await ws.send_str(item)
            except (ConnectionResetError, RuntimeError):
                pass
            finally:
                if not ws.closed:
                    await ws.close()

        send_task = asyncio.create_task(sender())
        msg_window_start = time.monotonic()
        msg_count = 0

        try:
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                        break
                    continue

                now = time.monotonic()
                if now - msg_window_start >= 1.0:
                    msg_window_start = now
                    msg_count = 0
                msg_count += 1
                if msg_count > MAX_MSGS_PER_SEC:
                    continue

                try:
                    data: dict[str, Any] = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue

                slot.last_input = now

                # Initial handshake: {"code": "", "kart": "yoshi_falls.mario_1", ...}
                if "kart" in data and not slot.started_sent:
                    raw_kart = str(data.get("kart") or "")
                    track = raw_kart.split(".")[0]
                    if track not in TRACKS:
                        track = DEFAULT_TRACK
                    with self.slots_lock:
                        slot.track = track
                        slot.world_id += 1
                        slot.seed = int(time.time_ns() & 0x7FFFFFFF)
                        slot.keys = frozenset()
                        slot.started_sent = True
                    continue

                if "keys" in data and isinstance(data["keys"], list):
                    raw_keys = data["keys"]
                    pressed = frozenset(
                        KEY_NAMES[i]
                        for i in range(min(len(raw_keys), len(KEY_NAMES)))
                        if raw_keys[i]
                    )
                    with self.slots_lock:
                        slot.keys = pressed
                    continue

                cmd = data.get("cmd")
                if cmd == "restart":
                    with self.slots_lock:
                        slot.world_id += 1
                        slot.seed = int(time.time_ns() & 0x7FFFFFFF)
                        slot.started_sent = True
                elif isinstance(cmd, str) and cmd.startswith("kart:"):
                    track = cmd[5:].split(".")[0]
                    if track not in TRACKS:
                        track = DEFAULT_TRACK
                    with self.slots_lock:
                        slot.track = track
                        slot.world_id += 1
                        slot.seed = int(time.time_ns() & 0x7FFFFFFF)
                        slot.keys = frozenset()
                        slot.started_sent = True
        finally:
            self._release_slot(slot)
            send_task.cancel()
            try:
                await send_task
            except asyncio.CancelledError:
                pass
            self.model.reset(slot.row)
            log.info("Slot %d closed (active=%d/%d)", slot.row, self.active_count(), self.max_players)

        return ws

    async def _redis_cmd(self, session: aiohttp.ClientSession, *cmd: str) -> None:
        if not self.redis_url or not self.redis_token:
            return
        async with session.post(
            f"{self.redis_url}/pipeline",
            headers={
                "Authorization": f"Bearer {self.redis_token}",
                "Content-Type": "application/json",
            },
            json=[list(cmd)],
            timeout=aiohttp.ClientTimeout(total=5),
        ) as resp:
            if resp.status >= 400:
                text = await resp.text()
                log.warning("Redis HTTP %d: %s", resp.status, text[:200])

    async def heartbeat_loop(self) -> None:
        if not (self.redis_url and self.redis_token and self.public_ws_url):
            log.warning("Redis heartbeat disabled (missing KV_REST_API_URL / KV_REST_API_TOKEN / LOCAL_PUBLIC_WS_URL)")
            return
        log.info("Publishing Redis heartbeat for %s (capacity=%d)", self.public_ws_url, self.max_players)
        async with aiohttp.ClientSession() as http:
            try:
                while not self.stop_event.is_set():
                    payload = json.dumps(
                        {
                            "active": self.active_count(),
                            "capacity": self.max_players,
                            "wsUrl": self.public_ws_url,
                            "updatedAt": int(time.time() * 1000),
                        }
                    )
                    try:
                        await self._redis_cmd(http, "SET", REDIS_NODE_KEY, payload, "EX", str(REDIS_TTL_SECONDS))
                    except Exception as e:
                        log.warning("Redis heartbeat error: %s", e)
                    await asyncio.sleep(4.0)
            finally:
                try:
                    await self._redis_cmd(http, "DEL", REDIS_NODE_KEY)
                    log.info("Removed %s from Redis on shutdown", REDIS_NODE_KEY)
                except Exception:
                    pass

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.load_model()

        self.encode_thread = threading.Thread(target=self._encode_loop, name="jpeg-encode", daemon=True)
        self.encode_thread.start()
        self.gpu_thread = threading.Thread(target=self._gpu_loop, name="gpu-batch", daemon=True)
        self.gpu_thread.start()

        app = web.Application()
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/ws", self.handle_ws)

        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, HOST, PORT)
        await site.start()
        log.info("Listening on http://%s:%d (loopback only)", HOST, PORT)

        hb_task = asyncio.create_task(self.heartbeat_loop())

        stop_fut = self.loop.create_future()

        def _on_signal() -> None:
            if not stop_fut.done():
                stop_fut.set_result(None)

        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(sig, _on_signal)

        try:
            await stop_fut
        finally:
            log.info("Shutting down local GPU server...")
            self.stop_event.set()
            self.encode_pool.shutdown(wait=False)
            hb_task.cancel()
            try:
                await hb_task
            except asyncio.CancelledError:
                pass
            await runner.cleanup()


def main() -> None:
    secret = (os.environ.get("LOCAL_GPU_SECRET") or "").strip()
    if len(secret) < 32:
        log.error("LOCAL_GPU_SECRET must be set (>= 32 chars) for secure admission tokens")
        sys.exit(2)
    weights_dir = Path(os.environ.get("MKDS_WEIGHTS_DIR", str(DEPLOY_DIR / "bundle")))
    server = LocalGpuServer(weights_dir=weights_dir, max_players=MAX_PLAYERS, secret=secret)
    asyncio.run(server.run())


if __name__ == "__main__":
    main()
