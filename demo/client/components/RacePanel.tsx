"use client";

import { Button, Panel } from "./ui";

/** Where `reset` starts the new race. */
export type StartPosition = "anywhere" | "line";

/** Keyboard legend: what a player presses, and what the model hears. */
const LEGEND: [string, string][] = [
  ["↑ / W", "Gas"],
  ["↓ / S", "Brake and reverse"],
  ["← → / A D", "Steer"],
  ["Space", "Drift"],
  ["N", "Nitro"],
  ["F", "Use an item"],
  ["R", "Rescue (back on the track)"],
  ["Backspace", "New race"],
  ["P", "Pause or resume"],
];

export function RacePanel({
  enabled,
  paused,
  onRestart,
  onTogglePause,
}: {
  enabled: boolean;
  paused: boolean;
  onRestart: (start: StartPosition) => void;
  onTogglePause: () => void;
}) {
  return (
    <>
      <Panel
        title="Race"
        hint="Each race starts from one second of real driving taken from a held-out drive; everything after that is drawn by the model."
        disabled={!enabled}
      >
        <div className="grid grid-cols-2 gap-2">
          <Button full onClick={() => onRestart("anywhere")}>
            New race
          </Button>
          <Button full onClick={() => onRestart("line")}>
            From the line
          </Button>
        </div>
        <div className="mt-2">
          <Button full tone={paused ? "primary" : "default"} onClick={onTogglePause}>
            {paused ? "Resume" : "Pause"}
          </Button>
        </div>
      </Panel>

      <Panel
        title="Controls"
        hint="Keys are shared by everyone watching the session. Leaving the tab releases them."
      >
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-xs">
          {LEGEND.map(([keys, action]) => (
            <div key={keys} className="contents">
              <dt>
                <kbd className="rounded border border-edge bg-panel-raised px-1.5 py-0.5 font-mono text-[11px] text-ink">
                  {keys}
                </kbd>
              </dt>
              <dd className="text-ink-dim">{action}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 text-[11px] leading-relaxed text-ink-faint">
          Nitro, items and rescue are rare in the training data, so their effect
          is weak. The model knows one track, one kart and no opponents.
        </p>
      </Panel>
    </>
  );
}
