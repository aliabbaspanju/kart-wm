"use client";

import { KartWmMainVideoView } from "@/lib/kart_wm/client.react";
import type { DemoConfig } from "@/lib/config";
import type { KartKey } from "@/lib/controls";

import { cx } from "./ui";

/** What to say over the video when there is nothing to watch yet. */
function placeholder(
  status: string,
  config: DemoConfig,
): { title: string; detail: string } | null {
  if (status === "ready") return null;
  if (status === "connecting" || status === "waiting") {
    return {
      title: "Opening a session",
      detail:
        config.mode === "local"
          ? "A local container serves one session at a time, so this waits for any earlier session to close."
          : "The race starts as soon as a worker picks up the session.",
    };
  }
  if (status === "error") {
    return {
      title: "Could not connect",
      detail:
        config.mode === "local"
          ? `Check that a container is serving on ${config.apiUrl}, the port passed to \`reactor run --port\`. A session left open by an earlier page also refuses a new one for about a minute.`
          : "Check the API key and that the model name matches a deployed model.",
    };
  }
  return {
    title: "Not connected",
    detail:
      config.mode === "local"
        ? `Connect to the model container on ${config.apiUrl}. A race starts at once.`
        : `Connect to ${config.modelName}. A race starts at once.`,
  };
}

/** One cell of the key display drawn over the picture. */
function Cell({
  on,
  children,
  wide,
}: {
  on: boolean;
  children: React.ReactNode;
  wide?: boolean;
}) {
  return (
    <div
      className={cx(
        "grid h-7 place-items-center rounded border text-[10px] font-bold",
        wide ? "px-2" : "w-7",
        on
          ? "border-pending bg-pending text-canvas"
          : "border-white/60 bg-black/40 text-white/80",
      )}
    >
      {children}
    </div>
  );
}

/** The keys the model holds, laid out like the arrow keys. */
function KeyHud({ held }: { held: readonly KartKey[] }) {
  const on = (key: KartKey) => held.includes(key);
  return (
    <div className="pointer-events-none absolute bottom-3 right-3 flex flex-col items-center gap-1">
      <Cell on={on("up")}>▲</Cell>
      <div className="flex gap-1">
        <Cell on={on("left")}>◀</Cell>
        <Cell on={on("down")}>▼</Cell>
        <Cell on={on("right")}>▶</Cell>
      </div>
      <div className="flex gap-1">
        <Cell wide on={on("drift")}>
          DRIFT
        </Cell>
        <Cell wide on={on("nitro")}>
          NITRO
        </Cell>
      </div>
    </div>
  );
}

export function Stage({
  config,
  status,
  held,
  paused,
}: {
  config: DemoConfig;
  status: string;
  held: readonly KartKey[];
  paused: boolean;
}) {
  const overlay = placeholder(status, config);
  const live = status === "ready";

  return (
    // The model draws square 128 px frames; the browser scales them up.
    <div className="relative aspect-square w-full max-w-[min(100%,calc(100dvh-14rem))] overflow-hidden rounded-lg border border-edge bg-black">
      <KartWmMainVideoView
        className="absolute inset-0 size-full"
        videoObjectFit="contain"
      />

      {overlay ? (
        <div className="absolute inset-0 flex items-center justify-center p-8">
          <div className="max-w-sm text-center">
            <p className="text-sm font-medium text-ink-dim">{overlay.title}</p>
            <p className="mt-2 text-xs leading-relaxed text-ink-faint">
              {overlay.detail}
            </p>
          </div>
        </div>
      ) : null}

      {live && paused ? (
        <div className="pointer-events-none absolute inset-0 grid place-items-center bg-black/40">
          <span className="rounded-md border border-white/20 bg-black/60 px-3 py-1.5 text-xs font-semibold tracking-[0.14em] text-white">
            PAUSED
          </span>
        </div>
      ) : null}

      {live ? (
        <>
          <span className="pointer-events-none absolute left-3 top-3 rounded-md border border-white/10 bg-black/50 px-2 py-1 text-[11px] text-white/70 backdrop-blur">
            every frame is generated · 15 fps
          </span>
          <KeyHud held={held} />
        </>
      ) : null}
    </div>
  );
}
