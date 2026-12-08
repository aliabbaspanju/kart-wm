# Agent instructions for `demo/`

This folder serves the SuperTuxKart model on Reactor, several sessions per
GPU, and holds a browser client for it (`client/`). Read
[README.md](./README.md) for what it does and how it is built, and
[MAINTAINING.md](./MAINTAINING.md) for every pin, the rules of the shape and
the checks; this file is the short list of rules that a change must not break.

## Three pieces, kept apart

- `kart_wm.py` is the application half, one per session runtime. It owns the
  commands, the lifecycle hooks and the three step hooks, and reaches the
  model through a `ModelClient` held as `self._engine`. `process_input()`
  refuses a step with `ApplicationError`; `generate()` is one line,
  `self._engine.step(input)`; `process_output()` maps the result to
  `main_video`, resets the row on `ResetRequired`, and re-raises any other
  error. A command refuses with `CommandError(code, message)` and names every
  code in its description.
- `kart_wm_server.py` is the model server adapter, once per instance. It loads
  the model with `max_batch` rows, gives each slot its row, refuses a slot
  beyond the batch, and latches an engine failure into `health()`. It holds
  no client logic and reads no session state.
- `kart_wm_model.py`, `kart_wm_backend.py` and `kart_wm_assets.py` are the
  model half. They import nothing from `reactor_runtime`; a test checks it.
  New information reaches the model only through `KartWmInput`, and the
  application reads the model only through `KartWmResult`. Both stay frozen
  dataclasses of plain data.

The runtime's
[`application-model-isolation`](https://github.com/reactor-team/reactor-runtime/blob/main/skills/application-model-isolation/SKILL.md)
skill states the split in full.

## The batch

- One race per row. Every piece of per-race state in the backend has a row
  dimension, is written when the row starts, and is read and written for the
  stepped rows only. A row never reads another row.
- Each row draws its noise from its own generator, in upstream's order: the
  past's noise, then the new frame's.
- A row that cannot step fails alone with `NoStart`; the others step. An
  exception out of the batched call is an engine failure: let it reach
  `KartWmServer`, which reports the model server unhealthy.
- `_FrameGraph._run()` is upstream `game_wms.fast.FrameGraph._run()` with a
  batch dimension. Change it only with upstream, and keep `check_gpu.py`
  passing.
- A new race is a new `world_id` on the input. Its `KartWmStart` rides on the
  input until a result reports that id applied.
- Per-session defaults reset in `@session_started`, never in `@connected`.

## The size

- `runtime.model_server.max_batch` sets the rows, the largest CUDA graph and
  the sessions per instance. Set it to exactly the sessions an instance runs,
  and only to a count whose `bench.py` step is at most about 58 ms on the GPU
  the deploy's `--gpu` names. `max_batch: 1` is one session on any GPU.
- The GPU is chosen with `reactor deploy --gpu`. Do not add
  `model.resources.gpu`, `cpu` or `memory` to `reactor.yaml`; a deploy does
  not apply them.
- Keep `batch_window` longer than a step.
- A new GPU or a new count updates the Sizing table in the README.

## Weights and startup

- Nothing the container runs downloads: no `snapshot_download`,
  `from_pretrained` with a repository id, URL fetch or `git clone` outside
  `prepare_weights.py` and `reactor.yaml`'s `build.run`.
- `load()` reads the weights folder read-only and raises an error naming
  `prepare_weights.py` when a file is missing.
- Every source is pinned by full commit, and `reactor.yaml`, `kart_wm.yaml`
  and the README agree on each one.
- `build.runtime_env` keeps `HF_HUB_OFFLINE: "1"`, and `.dockerignore` keeps
  `weights/` and `client/`.

## The client contract

Commands, parameters, messages, descriptions and the track are what clients
are built against. Change them on purpose only, and in the same change: bump
`model.version`, diff the rendered schema, regenerate
`client/lib/kart_wm/client.ts` and `client.react.tsx` (never edit them by
hand), and update the README and the client's legend.
`tests/test_kart_wm_client.py` fails while the generated client is stale. A
change to the model server or the backend leaves the schema byte-identical.

## Before you finish

```sh
PYTHONPATH=. python -m pytest tests/ -q
python -m reactor_runtime.schema --path . --out /tmp/kart-wm-schema.json
reactor validate
(cd client && pnpm typecheck && pnpm build)
```

A change to the backend, the model half, a pin, the weights layout or
`max_batch` also needs a GPU: `check_gpu.py`, `bench.py`, and
`serve_local.sh` loaded with `load_test.py <max_batch>`
([MAINTAINING.md](./MAINTAINING.md#checking-a-change)). Say in the PR which of
these ran, on which GPU, and what they printed.

Never print or commit a Hugging Face token, a Reactor API key or a session
token.
