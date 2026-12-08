"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { useKartWm, useKartWmStateUpdate } from "@/lib/kart_wm/client.react";
import type { DemoConfig } from "@/lib/config";
import { KART_KEYS, type KartKey } from "@/lib/controls";

import { Header } from "./Header";
import { RacePanel, type StartPosition } from "./RacePanel";
import { Stage } from "./Stage";
import { notify } from "./Toasts";
import { TouchPad } from "./TouchPad";
import { useDriveKeys } from "./useDriveKeys";

/**
 * Put a readable sentence in front of the failures a reader is likely to hit.
 *
 * A container serves one session at a time and holds a closed one open for about
 * a minute in case the client comes back, so leaving the page without
 * disconnecting is the most common reason a reconnect is refused.
 */
function explain(message: string): string {
  if (message.includes("orphaned")) {
    return "An earlier session is still closing. The model accepts one session at a time and releases a dropped one after about a minute — try again shortly, and use Disconnect to leave straight away.";
  }
  return message;
}

export function Workspace({ config }: { config: DemoConfig }) {
  const model = useKartWm();
  const { status, lastError } = model;
  const connected = status === "ready";

  // The keys the model holds, as it reports them. Every viewer of the session
  // shares them, so they are drawn from `state_update`, which the model sends
  // to each viewer as it joins and broadcasts after every change.
  const [modelKeys, setModelKeys] = useState<KartKey[]>([]);
  const [paused, setPaused] = useState(false);
  const [busy, setBusy] = useState(false);

  useKartWmStateUpdate((message) => {
    const held = new Set(message.pressed_keys);
    setModelKeys(KART_KEYS.filter((key) => held.has(key)));
  });

  const keys = useDriveKeys({
    enabled: connected,
    onKey: (key, pressed) => void model.setKeyState({ key, pressed }),
    onAction: (action) =>
      action === "reset" ? void restart("anywhere") : void togglePause(),
  });

  const restart = useCallback(
    async (start: StartPosition) => {
      setBusy(true);
      try {
        // A refusal resolves `undefined` and arrives as `lastError` instead.
        const reply = await model.reset({ start });
        if (reply) {
          notify(
            "info",
            reply.start === "line"
              ? "New race from the start/finish line."
              : "New race from another point of the lap.",
          );
          keys.resync();
        }
      } finally {
        setBusy(false);
      }
    },
    [model, keys],
  );

  const togglePause = useCallback(async () => {
    const next = !paused;
    await model.setPaused({ paused: next });
    setPaused(next);
  }, [model, paused]);

  const previousStatus = useRef(status);
  useEffect(() => {
    if (previousStatus.current !== status && status === "disconnected") {
      setModelKeys([]);
      setPaused(false);
    }
    previousStatus.current = status;
  }, [status]);

  useEffect(() => {
    if (lastError) notify("error", explain(lastError.message));
  }, [lastError]);

  const connect = useCallback(() => {
    void model.connect().catch((error: unknown) => {
      notify(
        "error",
        error instanceof Error ? error.message : "Could not connect",
      );
    });
  }, [model]);

  return (
    <div className="flex h-dvh flex-col overflow-hidden">
      <Header
        config={config}
        status={status}
        onConnect={connect}
        onDisconnect={() => void model.disconnect()}
      />

      <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <section className="flex min-h-0 min-w-0 flex-1 flex-col items-center justify-center gap-3 p-3">
          <Stage
            config={config}
            status={status}
            held={modelKeys}
            paused={paused}
          />
          <TouchPad
            enabled={connected}
            held={keys.held}
            onPress={keys.press}
            onRelease={keys.release}
          />
        </section>

        <aside className="flex w-full shrink-0 flex-col gap-3 overflow-y-auto border-edge p-3 lg:w-[22rem] lg:border-l">
          <RacePanel
            enabled={connected && !busy}
            paused={paused}
            onRestart={(start) => void restart(start)}
            onTogglePause={() => void togglePause()}
          />
        </aside>
      </main>
    </div>
  );
}
