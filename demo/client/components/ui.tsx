// Copyright 2026 Reactor Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0
// From the Reactor Cookbook demo at models/echo-wm/demo in
// https://github.com/reactor-team/reactor-cookbook, modified for kart-wm.
// Licensed under the Apache License, Version 2.0: see LICENSE-APACHE and
// NOTICE in demo/client/.

"use client";

import type { ReactNode } from "react";

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

export function Panel({
  title,
  hint,
  children,
  disabled,
}: {
  title: string;
  hint?: ReactNode;
  children: ReactNode;
  disabled?: boolean;
}) {
  return (
    <section
      className={cx(
        "rounded-lg border border-edge bg-panel p-4 transition-opacity",
        disabled && "pointer-events-none opacity-40",
      )}
    >
      <header className="mb-3">
        <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-ink-dim">
          {title}
        </h2>
        {hint ? (
          <p className="mt-1 text-[11px] leading-relaxed text-ink-faint">
            {hint}
          </p>
        ) : null}
      </header>
      {children}
    </section>
  );
}

type ButtonTone = "default" | "primary" | "danger";

export function Button({
  children,
  onClick,
  disabled,
  tone = "default",
  full,
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  tone?: ButtonTone;
  full?: boolean;
  title?: string;
}) {
  const tones: Record<ButtonTone, string> = {
    default:
      "border-edge bg-panel-raised text-ink hover:border-ink-faint hover:bg-edge",
    primary:
      "border-transparent bg-ink text-canvas hover:bg-white disabled:bg-ink-faint",
    danger:
      "border-edge bg-panel-raised text-alert hover:border-alert hover:bg-edge",
  };
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      disabled={disabled}
      className={cx(
        "inline-flex h-8 items-center justify-center gap-2 rounded-md border px-3 text-xs font-medium transition-colors",
        "disabled:cursor-not-allowed disabled:opacity-40",
        tones[tone],
        full && "w-full",
      )}
    >
      {children}
    </button>
  );
}

export function Pill({
  children,
  tone = "neutral",
  title,
}: {
  children: ReactNode;
  tone?: "neutral" | "live" | "pending" | "alert";
  title?: string;
}) {
  const tones = {
    neutral: "border-edge text-ink-dim",
    live: "border-live/40 text-live",
    pending: "border-pending/40 text-pending",
    alert: "border-alert/40 text-alert",
  } as const;
  return (
    <span
      title={title}
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium",
        tones[tone],
      )}
    >
      {children}
    </span>
  );
}

export function Dot({
  tone,
  pulse,
}: {
  tone: "idle" | "live" | "pending" | "alert";
  pulse?: boolean;
}) {
  const tones = {
    idle: "bg-ink-faint",
    live: "bg-live",
    pending: "bg-pending",
    alert: "bg-alert",
  } as const;
  return (
    <span
      className={cx(
        "inline-block size-1.5 shrink-0 rounded-full",
        tones[tone],
        pulse && "animate-pulse",
      )}
    />
  );
}
