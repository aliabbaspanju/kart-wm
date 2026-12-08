import type { KartWmSetKeyStateParams } from "./kart_wm/client";

/** One of the eight keys the model was trained on. */
export type KartKey = NonNullable<KartWmSetKeyStateParams["key"]>;

/** The model's key layout, in the order `state_update` reports it. */
export const KART_KEYS: readonly KartKey[] = [
  "up",
  "down",
  "left",
  "right",
  "drift",
  "nitro",
  "fire",
  "rescue",
];

/** What each key does in the game, for the legend and the touch pad. */
export const KEY_LABEL: Record<KartKey, string> = {
  up: "Gas",
  down: "Brake",
  left: "Left",
  right: "Right",
  drift: "Drift",
  nitro: "Nitro",
  fire: "Item",
  rescue: "Rescue",
};

/**
 * Keyboard bindings, by `KeyboardEvent.code` so they follow the key's position
 * rather than the layout's letter. Arrows and WASD both drive, as in the game.
 */
export const KEY_BY_CODE: Record<string, KartKey> = {
  ArrowUp: "up",
  KeyW: "up",
  ArrowDown: "down",
  KeyS: "down",
  ArrowLeft: "left",
  KeyA: "left",
  ArrowRight: "right",
  KeyD: "right",
  Space: "drift",
  KeyN: "nitro",
  KeyF: "fire",
  KeyR: "rescue",
};

/** Keys that run a command instead of holding a model key. */
export const ACTION_BY_CODE: Record<string, "reset" | "pause"> = {
  Backspace: "reset",
  KeyP: "pause",
};

/** True when keyboard input is meant for a form field, not the race. */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    target.tagName === "INPUT" ||
    target.tagName === "TEXTAREA" ||
    target.tagName === "SELECT"
  );
}
