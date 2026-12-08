# Maintaining the Reactor port

What this folder pins, how to keep its shape, and how to check a change
before it ships. [AGENTS.md](./AGENTS.md) holds the same rules in the form a
coding agent follows; keep the two in step.

## What is pinned, and where

Every source is pinned by full commit. A pin that appears twice must say the
same thing in both places; `tests/test_kart_wm_weights.py` checks the ones a
test can read.

| Pin | Where | Moves when |
| --- | --- | --- |
| Model code (`game_wms/`) commit | `reactor.yaml` `build.run` and `kart_wm.yaml` `source.revision` | `game_wms/model.py`, `sample.py`, `fast.py`, `data.py`, `encode.py` or `tuxkart/` changes in a way the served model needs |
| Checkpoint repository and revision | `kart_wm.yaml` `checkpoint` | a new SuperTuxKart model is published on Hugging Face |
| VAE repository and revision | `kart_wm.yaml` `vae` | rarely; the checkpoint was trained on this VAE's latents |
| Reactor Runtime release | `reactor.yaml` `build.runtime_version`, and the install line in the README's Tests section | a new runtime release is wanted |
| Python dependencies | `requirements.txt` | the root `uv.lock` moves torch or diffusers, or the runtime needs newer ones |
| CUDA base image | `reactor.yaml` `build.cuda_version` | torch moves to another CUDA major |
| Sessions per instance | `reactor.yaml` `runtime.model_server.max_batch` and `batch_window`; the GPU is the deploy's `--gpu`, not a manifest key | the GPU changes, or the step time does; see [Changing the size](#changing-the-size) |
| JS SDK | `client/package.json` | a new `@reactor-team/js-sdk` release is wanted |

The image fetches `game_wms/` from GitHub at the pinned commit instead of
copying it from this checkout: the build context is this folder, and the
remote builder behind `reactor deploy` reads nothing outside it. A change to
`game_wms/` therefore reaches Reactor only once it is pushed and the pin moves
to its commit.

## Keeping the shape

The README's [How it is built](./README.md#how-it-is-built) shows the three
pieces. Each change belongs in one of them:

| Change | Where |
| --- | --- |
| A command, a message, a field a client sets, what a viewer sees on connect | `kart_wm.py` and `kart_wm_types.py` |
| How a session's state becomes a step | `kart_wm.py` `process_input()`, and a field on `KartWmInput` |
| How rows map to sessions, step logging, health | `kart_wm_server.py` |
| What one race holds, and how a row starts, steps or fails | `kart_wm_model.py` |
| The GPU work: tensors, graphs, noise, decode | `kart_wm_backend.py` |

The rules that keep the batch correct:

- **Only plain data crosses.** `KartWmInput` and `KartWmResult` are frozen
  dataclasses of ids, key sets and a CPU frame. They go through shared memory
  sized by `model.resources.sessions.shared_memory`; a larger frame or a new
  field may need a larger block.
- **New information reaches the model on the input.** Add the field to
  `KartWmInput`, fill it in `process_input()`, and read it in
  `KartWmModel.generate()` per row. Never make the model server read session
  state, and never let the application read an attribute of the model; what
  the application needs rides on `KartWmResult`.
- **Every piece of per-race state is indexed by row.** The backend holds one
  tensor with a row for each race (past latents, past keys) and one noise
  generator per row. A new piece of state gets a row dimension, is written in
  `_start()`, read and written for the stepped rows only in `_step()`, and is
  dropped in `clear()`. A row never reads another row.
- **Noise is drawn per row, in upstream's order.** The past's noise, then the
  new frame's, from the row's own generator. Changing the order or sharing a
  generator changes every race's frames and fails `check_gpu.py`.
- **Graph shapes are fixed at load.** Graphs are captured for each size from
  `graph_sizes(rows)`; the window (15 past frames), the 8 keys and the step
  count are baked into them. A change to any of these needs a recapture,
  which `load()` does, and a new `bench.py` run.
- **A failure is per row, or per instance.** A row that cannot step returns
  `NoStart` and the others step. An exception out of the batched call means
  the GPU state is unknown: `KartWmServer` latches it into `health()`, and the
  deployment restarts the model server. Do not catch it to keep stepping.
- **Session lifetime is the runtime's.** The model server empties a row in
  `session_opened` and `session_closed`; the application empties its own row
  with `ModelClient.reset()` at session start and end, and after
  `ResetRequired`. Per-session defaults reset in `@session_started`, never in
  `@connected`.

## Moving a pin

**Model code.** Push the change, then set the new commit in both
`reactor.yaml` and `kart_wm.yaml`. `kart_wm_backend.py` imports
`build_model`, `ClipDataset`, `LatentStats`, `from_vae_output`,
`ACTION_KEYS`, `race_starts`, `N_CONTEXT` and `LINE_METERS`, and
`check_gpu.py` imports `FrameGraph` and `DecodeGraph`; a change to any of
their signatures or meanings needs the backend changed with it. The batched
frame step in `_FrameGraph._run()` is upstream's `FrameGraph._run()` with a
batch dimension: when upstream changes it, change the copy the same way and
run `check_gpu.py`, which compares the two. Load stops with an error if
`ACTION_KEYS` stops matching the eight keys the contract publishes.

**Checkpoint.** Set the new revision in `kart_wm.yaml`, rebuild the weights
folder with `prepare_weights.py`, then run `check_gpu.py` and `bench.py`. A
checkpoint with a window other than 16 frames, or another key count, stops
`load()` with an error; the CUDA graphs are captured for exactly 15 past
frames and 8 keys. A change to the files the folder holds, or to where
`load()` reads them, is at least a minor `model.version` bump, because a
deploy with the previous `--weights` folder fails on it.

**Runtime.** Set `build.runtime_version`, install the same release where the
tests run, and run the checks below. Read the runtime's release notes for
changes to `ReactorApp`, `ModelServer`, `ModelClient`, `InputField` or the
schema, and for the names of the `runtime.model_server` and
`model.resources.sessions` keys.

**Python dependencies.** For CUDA 13 the build resolves a package from the
PyTorch index first whenever that index carries it, and takes no other
version of it. Pin such packages (`tqdm`, `numpy`, `pillow`) to a version
that index publishes, or the build fails with "no version of ... found".
torch from PyPI is a CUDA 13.0 build, which `build.cuda_version` matches.

**JS SDK.** Bump `client/package.json`, then `pnpm install`, `pnpm typecheck`
and `pnpm build`. Regenerate the client if the generator's template changed.

## Changing what a client sees

A command, a parameter, a message, a field description or the track is the
client contract. A change to it:

1. bumps `model.version` in `reactor.yaml`: a patch for a description, at
   least a minor for anything else;
2. renders the schema before and after and diffs the two, so only the
   intended surface moves:

   ```sh
   PYTHONPATH=. python -m reactor_runtime.schema --path . \
     --version "$(python -c 'import yaml; print(yaml.safe_load(open("reactor.yaml"))["model"]["version"])')" \
     --out /tmp/kart-wm-schema.json
   ```

3. regenerates the browser client's typed model client from that schema, as
   [client/lib/kart_wm/README.md](./client/lib/kart_wm/README.md) shows, and
   updates the client code that calls it;
4. updates the README's "Inputs and controls" and "Output and messages", and
   the client's legend and README.

`tests/test_kart_wm_client.py` fails while the client is out of date. A
change inside the model server or the backend moves no client surface; its
schema must render byte-identical.

## Changing the size

The README's [Sizing](./README.md#sizing-from-one-session-to-a-full-gpu)
section has the measured counts per GPU and the steps for another GPU. In
short: `max_batch` sets the rows, the largest graph and the session count;
set it to the largest count whose `bench.py` step is at most about 58 ms, and
to exactly the number of sessions an instance runs, because a step pays for
the smallest graph that holds its sessions. `max_batch: 1` serves one session
in about 1.7 GB on any CUDA 13 GPU. Deploy with `--gpu` set to the GPU the
count was measured on, and update the Sizing table when you measure a new GPU.
`reactor.yaml` carries no `model.resources.gpu`, `cpu` or `memory`: a deploy
takes the GPU from `--gpu` and sizes CPU and memory from it.

Keep `batch_window` longer than a step. The runtime counts the window from a
batch's first request, and a shorter window can let the sessions settle into
groups that take turns, each step half full; at a window of 20 ms, 20
sessions on a B200 ran at 12.4 fps instead of 15.

## Checking a change

Without a GPU, from this folder:

```sh
PYTHONPATH=. python -m pytest tests/ -q
python -m reactor_runtime.schema --path . --out /tmp/kart-wm-schema.json
reactor validate
(cd client && pnpm install && pnpm typecheck && pnpm build)
```

With a GPU, in the image `reactor build` makes, or anywhere
`requirements.txt` and the pinned runtime are installed:

| Run | When | Passes when |
| --- | --- | --- |
| `python check_gpu.py --weights /weights` | a change to `kart_wm_backend.py`, `kart_wm_model.py` or the source or checkpoint pin | every line reads `ok` |
| `python bench.py --weights /weights 1 8 <max_batch>` | the same, a new GPU, or a new `max_batch` | the step at `max_batch` is at most about 58 ms |
| `./serve_local.sh /weights`, then `python load_test.py <max_batch>` | anything that ships | every session gets 15.0 fps; `load_test.py` exits 0 |
| `./serve_local.sh /weights`, then the browser client | anything that ships | the steps below |

`load_test.py` needs `pip install reactor-sdk==1.15.0` and runs on the
machine that runs `serve_local.sh`. The model server logs the sessions per
step, the step time and the GPU share every 10 seconds.

In the browser: connect, drive, reset from the line, pause, resume. A healthy
run loads in about 10 seconds, shows the first frame within a second of
connecting, and holds 15 fps with no dropped frames. Connect a second time to
the same session runtime: the second session must behave like the first.

## Things that look wrong but are not

- **`n_karts` is `None` in the checkpoint.** The SuperTuxKart model is not
  kart-conditioned; the backend reads it as 0.
- **The first frame of a race is not generated.** It is the last of the 15
  real frames the race starts from, as in the upstream player.
- **Steps and guidance are not client settings.** The frame step is a CUDA
  graph captured for one step count with guidance 1, as in the hosted Modal
  player. Change `inference.denoising_steps` in `kart_wm.yaml` to trade speed
  for quality.
- **`max_batch` sessions cost the same as fewer, up to the next graph.** 17
  sessions step as 20 when `max_batch` is 20; that is the price of fixed
  graph shapes.
- **`model.resources.sessions` has no `count`.** The CLI sets it to
  `max_batch`, so every session runtime has a row. An older CLI warns that the
  key is unknown; the runtime still reads it.
- **`accelerate` warning at load.** diffusers suggests it for faster VAE
  loading; the VAE is 160 MB and loads in well under a second without it.
