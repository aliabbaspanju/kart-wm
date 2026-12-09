# Hosting the player

`deploy/export.py` packs one or more checkpoints into `deploy/bundle/` (bf16 EMA weights,
one second of start-line latents per course and kart, and the VAE) plus the page's
assets (kart portraits and short generated previews). Nothing from the ROM is needed at
serve time.

```bash
uv run python -m deploy.export --model yoshi_falls=runs/mkds-base-100k/ckpt.pt --steps 4
```

You can also download the pre-exported Mario Kart DS checkpoints directly from
[alipanju/kart-wm](https://huggingface.co/alipanju/kart-wm) (which already include
`weights.pt`, `stats.json`, and `starts.pt`).

## 1. Batched serving on Reactor (recommended)

`deploy/reactor/` serves all four Mario Kart DS courses in one batched `ModelServer`
(native bf16 + power-of-two CUDA graph buckets, 4 denoising steps, up to 14 concurrent
players at 15 fps on one RTX 6000 Pro) over WebRTC.

```bash
# Edit deploy/reactor/reactor.yaml with your own org/project name, then:
cd deploy/reactor
reactor weights push ../bundle
reactor deploy production --gpu NVIDIA_RTX6000_PRO --immediate
```

For the SuperTuxKart single-track Reactor workspace + Next.js client, see
[demo/README.md](../demo/README.md).

## 2. Web frontend + Redis FIFO queue (`deploy/api/` + `deploy/site/`)

`deploy/api/` contains Vercel serverless functions for token minting, live slot counts,
and a strict first-in-first-out (FIFO) queue backed by Upstash Redis:

| Route | Purpose |
|---|---|
| `api/reactor-token.js` | Mints short-lived Reactor WebRTC JWTs (`REACTOR_API_KEY`) |
| `api/reactor-status.js` | Cached live slot + queue counts (Reactor + optional local GPU) |
| `api/reactor-queue.js` | Strict FIFO queue in Redis sorted sets with 12 s admission leases |

Required Vercel environment variables:
- `REACTOR_API_KEY`, `REACTOR_PROJECT_ID`, `REACTOR_ACCOUNT_ID`, `REACTOR_MODEL_NAME`
- `KV_REST_API_URL`, `KV_REST_API_TOKEN` (from Upstash Redis / Vercel KV)
- `LOCAL_GPU_SECRET` (optional: 32+ byte random secret for local GPU overflow)

## 3. Optional local GPU overflow (`deploy/local_server.py`)

`deploy/local_server.py` wraps `deploy/reactor/mkds_model.py` in a hardened loopback-only
WebSocket server (`127.0.0.1:8765`) behind a Cloudflare Quick Tunnel (`deploy/run_local_gpu.sh`):
- Enforces WebSocket `Origin` allowlist (`LOCAL_ALLOWED_ORIGINS`) and single-use 25 s
  HMAC-SHA256 admission tokens (`LOCAL_GPU_SECRET`) signed by `api/reactor-queue.js`.
- Heartbeats availability to Upstash Redis with a 15 s TTL (and removes its key on clean
  exit), so stopping the script fails over seamlessly back to Reactor.

```bash
# Store LOCAL_GPU_SECRET, KV_REST_API_URL, KV_REST_API_TOKEN, LOCAL_ALLOWED_ORIGINS
# in ~/.config/mkds-local/env (chmod 600), then:
deploy/run_local_gpu.sh
```

## 4. Local or Modal single-player fallback

```bash
# Run the player and the page together on your own GPU: http://127.0.0.1:8770
uv run --with fastapi --with "uvicorn[standard]" --with modal python -m deploy.modal_app

# Or deploy on Modal (one GPU container per player, L4 first)
modal deploy deploy/modal_app.py
```

Modal options (env vars at deploy time): `MKDS_ACCESS_CODE` (empty = open),
`MKDS_WARM_SPARES` (idle loaded containers kept warm), and `POSTHOG_KEY` (optional).
