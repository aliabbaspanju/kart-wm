"use client";

import { KEY_LABEL, type KartKey } from "@/lib/controls";

import { cx } from "./ui";

/** The keys the pad offers, left cluster then right cluster. */
const STEER: KartKey[] = ["left", "right"];
const PEDALS: KartKey[] = ["drift", "nitro", "down", "up"];

/**
 * On-screen buttons for phones and tablets, shown on touch screens only.
 *
 * Each finger is its own source, so gas and steering can be held at once, and
 * a button releases when its finger lifts or leaves it.
 */
export function TouchPad({
  enabled,
  held,
  onPress,
  onRelease,
}: {
  enabled: boolean;
  held: readonly KartKey[];
  onPress: (source: string, key: KartKey) => void;
  onRelease: (source: string) => void;
}) {
  const button = (key: KartKey) => {
    const source = `touch:${key}`;
    return (
      <button
        key={key}
        type="button"
        disabled={!enabled}
        onPointerDown={(event) => {
          event.preventDefault();
          event.currentTarget.setPointerCapture(event.pointerId);
          onPress(source, key);
        }}
        onPointerUp={() => onRelease(source)}
        onPointerCancel={() => onRelease(source)}
        onLostPointerCapture={() => onRelease(source)}
        onContextMenu={(event) => event.preventDefault()}
        className={cx(
          "h-14 min-w-14 touch-none select-none rounded-xl border px-3 text-xs font-bold",
          "disabled:opacity-40",
          held.includes(key)
            ? "border-pending bg-pending text-canvas"
            : "border-edge bg-panel-raised text-ink",
        )}
      >
        {KEY_LABEL[key]}
      </button>
    );
  };

  return (
    <div className="hidden w-full max-w-xl justify-between gap-3 pointer-coarse:flex">
      <div className="flex gap-2">{STEER.map(button)}</div>
      <div className="flex gap-2">{PEDALS.map(button)}</div>
    </div>
  );
}
