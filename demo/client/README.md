# kart-wm browser client

A small [Next.js](https://nextjs.org) app for driving the kart-wm model in the
browser: the generated race in the middle, the keys the model holds drawn over
it, buttons to restart and pause, and touch buttons on phones and tablets.

It uses [`@reactor-team/js-sdk`](https://www.npmjs.com/package/@reactor-team/js-sdk)
with a typed client generated from the model's schema
([lib/kart_wm/](./lib/kart_wm/README.md)). Connection settings come from the
environment described in [`.env.example`](./.env.example).

## Run it

Build the weights folder and start the model as the
[workspace README](../README.md#run) shows:

```sh
cd demo
reactor build
docker run --rm --gpus device=0 --network host --shm-size 4g \
  -v "$PWD/weights:/weights:ro" --entrypoint bash reactor-local/demo:dev \
  -c 'cd /app && ./serve_local.sh /weights'
```

Then start the app:

```sh
cd client
pnpm install
pnpm dev
```

Open [http://localhost:3000](http://localhost:3000) and select **Connect**. A
race starts at once; hold the arrow keys to drive.

On a small GPU, or to run one race only, start a single session instead:
`./serve_local.sh /weights 1`, or `max_batch: 1` in `reactor.yaml` (see
[Sizing](../README.md#sizing-from-one-session-to-a-full-gpu)).

The default model URL is `http://localhost:8080`, session 0 of the instance.
Each session runtime serves one session, so to drive a second race in the
same batch, run a second copy of the app pointed at session 1:

```sh
cp .env.example .env
# REACTOR_LOCAL_URL=http://localhost:8081
```

## Controls

| Keys | Model key | Effect |
| --- | --- | --- |
| `↑` / `W` | `up` | Gas |
| `↓` / `S` | `down` | Brake and reverse |
| `←` `→` / `A` `D` | `left`, `right` | Steer |
| `Space` | `drift` | Drift |
| `N` | `nitro` | Nitro |
| `F` | `fire` | Use an item |
| `R` | `rescue` | Back on the track |
| `Backspace` | — | New race (`reset`) |
| `P` | — | Pause or resume (`set_paused`) |

A press and a release are one `set_key_state` each; holding a key sends
nothing more, because the model holds a key until it is released. Leaving the
tab releases every key, so the kart does not drive on by itself. `reset`
releases every key on the model; the app sends the keys you still hold again
once it answers, so you can keep the gas down through a restart.

The on-screen buttons appear on touch screens. Each finger is tracked on its
own, so gas and steering can be held together.

## Hosted model

Once you have deployed the workspace (`reactor deploy production --weights
./weights --gpu NVIDIA_RTX6000_PRO`), give the app an API key and the
deployed name:

```sh
cp .env.example .env
# REACTOR_API_KEY=rk_...
# REACTOR_MODEL_NAME=your-org/kart-wm
```

The key stays on the server. `app/api/token/route.ts` exchanges it for a
short-lived token scoped to that one model, and the browser connects with the
token.

## How it works

- `app/page.tsx` reads the environment per request and passes the browser only
  the mode, the model name and the URL.
- `components/App.tsx` sets up the SDK's `ReactorProvider`.
- `components/Workspace.tsx` connects, sends the commands, and keeps the held
  keys from the model's `state_update` messages, which every viewer of the
  session receives.
- `components/useDriveKeys.ts` turns keyboard and touch input into one held
  set and sends a command for each change.
- `components/Stage.tsx` shows the `main_video` track; the model draws 128×128
  frames and the browser scales them up.

A command's answer is read from the awaited call (`await model.reset(...)`
resolves with `race_restarted`). A refused command resolves `undefined` and
its error arrives as the SDK's `lastError`, which the app shows as a toast.

## Checks

```sh
pnpm typecheck
pnpm build
```

## License

MIT, like the rest of this repository, except the files taken from the
Apache-2.0 [Reactor Cookbook](https://github.com/reactor-team/reactor-cookbook)
demo, which keep their Apache-2.0 notice at the top: `app/api/token/route.ts`,
`app/globals.css`, `app/page.tsx`, `components/App.tsx`,
`components/Header.tsx`, `components/Toasts.tsx`, `components/ui.tsx` and
`lib/config.ts`. [LICENSE-APACHE](./LICENSE-APACHE) and [NOTICE](./NOTICE) hold
the license text and the notice it requires.
