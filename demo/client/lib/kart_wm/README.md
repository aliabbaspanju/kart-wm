# Generated model client

`client.ts` and `client.react.tsx` are generated from the model's schema, so
every command, parameter and message the app uses is checked against what the
model serves. Do not edit them by hand.

`client.ts` holds the command parameters, the message types and the track
list. `client.react.tsx` holds the React layer: `useKartWm()` for the typed
commands, one hook per message, and the `KartWmMainVideoView` component. Both
import from `@reactor-team/js-sdk`, which the app depends on directly.

The `KartWm` prefix is the model's name, pascal-cased: `model.name` in
`reactor.yaml` is `kart-wm`. Renaming the model renames this whole surface.

## Regenerating

Render the schema from the model's source, without weights or a GPU, then run
the Reactor codegen (`@reactor-team/codegen`, the `reactor-codegen` command)
on it:

```sh
# from demo/, the folder that holds reactor.yaml
PYTHONPATH=. python -m reactor_runtime.schema --path . --version v0.1.0 \
  --out /tmp/kart-wm-schema.json

reactor-codegen --schema /tmp/kart-wm-schema.json \
  --standalone --react --output client/lib/kart_wm/client.ts
```

Install the runtime release that `build.runtime_version` names, and pass
`--version` the `model.version` from `reactor.yaml`: the generator stamps it
into `MODEL_VERSION`, and `tests/test_kart_wm_client.py` checks both. Render
from the source rather than reading `/schema` off a running container: the
container does not stamp `model.version` into it.

The generator writes a proprietary copyright line at the top of both files.
These files are MIT, like the repository, so replace that line in each with:

```ts
// Copyright (c) 2026 Reactor Technologies, Inc.
// SPDX-License-Identifier: MIT
```

Then check the app:

```sh
cd client
pnpm typecheck
pnpm build
```
