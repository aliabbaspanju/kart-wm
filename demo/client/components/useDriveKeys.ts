"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  ACTION_BY_CODE,
  KART_KEYS,
  KEY_BY_CODE,
  type KartKey,
  isTypingTarget,
} from "@/lib/controls";

interface Options {
  /** Input is ignored until a race is live. */
  enabled: boolean;
  /** Called once per key whose held state changed. */
  onKey: (key: KartKey, pressed: boolean) => void;
  /** Called for a key bound to a command rather than a model key. */
  onAction: (action: "reset" | "pause") => void;
}

/**
 * Track the keys this tab holds and send one command per change.
 *
 * The model holds a key until it is released, so pressing and releasing are one
 * command each and holding sends nothing. Several sources can hold the same key
 * (ArrowUp and W, or a finger on the touch pad); the key is released only when
 * the last source lets go. `press` and `release` are exposed so the touch pad
 * drives the same set as the keyboard.
 */
export function useDriveKeys({ enabled, onKey, onAction }: Options) {
  const sources = useRef(new Map<string, KartKey>());
  const heldRef = useRef(new Set<KartKey>());
  const [held, setHeld] = useState<KartKey[]>([]);
  const handlers = useRef({ onKey, onAction });

  useEffect(() => {
    handlers.current = { onKey, onAction };
  });

  const commit = useCallback(() => {
    const next = new Set(sources.current.values());
    for (const key of KART_KEYS) {
      if (next.has(key) !== heldRef.current.has(key)) {
        handlers.current.onKey(key, next.has(key));
      }
    }
    heldRef.current = next;
    setHeld(KART_KEYS.filter((key) => next.has(key)));
  }, []);

  const press = useCallback(
    (source: string, key: KartKey) => {
      if (sources.current.get(source) === key) return;
      sources.current.set(source, key);
      commit();
    },
    [commit],
  );

  const release = useCallback(
    (source: string) => {
      if (!sources.current.delete(source)) return;
      commit();
    },
    [commit],
  );

  const releaseAll = useCallback(() => {
    if (sources.current.size === 0) return;
    sources.current.clear();
    commit();
  }, [commit]);

  /**
   * Send every key this tab still holds. `reset` releases all keys on the model,
   * but a key the player kept pressed fires no new keydown, so it is sent again.
   */
  const resync = useCallback(() => {
    for (const key of heldRef.current) handlers.current.onKey(key, true);
  }, []);

  useEffect(() => {
    if (!enabled) {
      releaseAll();
      return;
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target)) return;
      const action = ACTION_BY_CODE[event.code];
      if (action) {
        event.preventDefault();
        if (!event.repeat) handlers.current.onAction(action);
        return;
      }
      const key = KEY_BY_CODE[event.code];
      if (!key) return;
      event.preventDefault();
      press(event.code, key);
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (!KEY_BY_CODE[event.code]) return;
      event.preventDefault();
      release(event.code);
    };
    // A window that loses focus sees no keyup, so the kart would keep driving
    // on a key the player can no longer release.
    const onBlur = () => releaseAll();

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    document.addEventListener("visibilitychange", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      document.removeEventListener("visibilitychange", onBlur);
      releaseAll();
    };
  }, [enabled, press, release, releaseAll]);

  return useMemo(
    () => ({ held, press, release, releaseAll, resync }),
    [held, press, release, releaseAll, resync],
  );
}
