import { useId, useState, type ReactNode } from "react";
import type { Lab } from "../engine/useLab.ts";
import { count } from "./format.ts";

export function Choice<T extends string>(props: {
  label: string;
  value: T;
  options: readonly { value: T; label: ReactNode }[];
  onChange(value: T): void;
}) {
  const name = useId();
  return (
    <fieldset className="choice">
      <legend>{props.label}</legend>
      <div>
        {props.options.map((o) => (
          <label key={o.value}>
            <input type="radio" name={name} checked={o.value === props.value} onChange={() => props.onChange(o.value)} />
            <span>{o.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Slider(props: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  show?: string;
  onChange(value: number): void;
}) {
  const id = useId();
  // A label around all three would name the output, which comes first, and not the slider.
  return (
    <div className="slider">
      <label htmlFor={id}>{props.label}</label>
      <output htmlFor={id}>{props.show ?? props.value}</output>
      <input
        id={id} type="range" min={props.min} max={props.max} step={props.step} value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
      />
    </div>
  );
}

/** Copies the address, which holds the settings of the lab. */
export function CopyLink() {
  const [said, setSaid] = useState("");
  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(location.href);
      setSaid("Copied. Whoever opens it sees these settings.");
    } catch {
      setSaid("Your browser did not allow it. The address of this page is the link.");
    }
  };
  return (
    <div className="row">
      <button type="button" onClick={copy}>Copy a link to this</button>
      <span className="note" role="status">{said}</span>
    </div>
  );
}

/** Start, stop, one step, start over, and how far along it is. */
export function Transport({ lab, limit, onSkip }: { lab: Lab<any, any>; limit?: number; onSkip?(): void }) {
  const done = limit !== undefined && lab.steps >= limit;
  return (
    <div className="transport">
      <button type="button" className="primary" disabled={!lab.frame || done} onClick={() => lab.run(!lab.running)}>
        {lab.running ? "Pause" : done ? "Finished" : lab.steps > 0 ? "Continue" : "Train"}
      </button>
      <button type="button" disabled={lab.running || !lab.frame || done} onClick={lab.step}>
        One step
      </button>
      <button type="button" disabled={!lab.frame} onClick={lab.reset}>
        Start over
      </button>
      {onSkip && !done && (
        <button type="button" disabled={!lab.frame} onClick={onSkip}>
          Skip to trained
        </button>
      )}
      <p className="progress">
        <b>{count(lab.steps)}</b> {lab.steps === 1 ? "step" : "steps"}
        {lab.running && lab.rate > 0 && <span> at {count(Math.round(lab.rate))} a second</span>}
      </p>
      {lab.error && <p role="alert">{lab.error}</p>}
    </div>
  );
}
