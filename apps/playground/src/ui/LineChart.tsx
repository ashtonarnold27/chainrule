import { useState, type PointerEvent } from "react";
import { useSize } from "./Canvas.tsx";
import { count, number, ticks } from "./format.ts";

export interface Line {
  label: string;
  values: readonly number[];
  /** The main line is drawn in full ink, others lighter. */
  main?: boolean;
}

export interface Reference {
  label: string;
  value: number;
}

const HEIGHT = 200;
const M = { top: 14, right: 96, bottom: 26, left: 36 };

/** Pushes labels apart so that none overlap, keeping their order. */
function spread(ys: readonly number[], gap: number): number[] {
  const order = ys.map((_, i) => i).toSorted((a, b) => ys[a]! - ys[b]!);
  const out = [...ys];
  for (let i = 1; i < order.length; i++) {
    out[order[i]!] = Math.max(out[order[i]!]!, out[order[i - 1]!]! + gap);
  }
  const over = Math.max(0, Math.max(...out) - (HEIGHT - M.bottom));
  return out.map((y) => y - over);
}

export function LineChart(props: { title: string; steps: readonly number[]; lines: Line[]; references?: Reference[] }) {
  const { steps, references = [] } = props;
  const lines = props.lines.filter((l) => l.values.some(Number.isFinite));
  const [ref, { width }] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);

  const highest = Math.max(...lines.flatMap((l) => l.values.filter(Number.isFinite)), ...references.map((r) => r.value));
  const scale = ticks(highest);
  const top = scale.at(-1)!;
  const last = Math.max(steps.at(-1) ?? 0, 1);
  const right = Math.max(width - M.right, M.left + 1);
  const x = (step: number): number => M.left + (step / last) * (right - M.left);
  const y = (value: number): number => HEIGHT - M.bottom - (value / top) * (HEIGHT - M.top - M.bottom);
  const path = (values: readonly number[]): string =>
    values.map((v, i) => (Number.isFinite(v) ? `${x(steps[i]!).toFixed(1)},${y(v).toFixed(1)}` : "")).filter(Boolean).join(" ");

  const at = hover === null ? null : Math.min(hover, steps.length - 1);
  const point = (e: PointerEvent): void => {
    const step = ((e.clientX - e.currentTarget.getBoundingClientRect().left - M.left) / (right - M.left)) * last;
    let best = 0;
    for (let i = 1; i < steps.length; i++) if (Math.abs(steps[i]! - step) < Math.abs(steps[best]! - step)) best = i;
    setHover(steps.length > 0 ? best : null);
  };
  const ends = lines.map((l) => ({ label: l.label, y: y(l.values.at(-1)!) }));
  const placed = spread([...ends, ...references.map((r) => ({ label: r.label, y: y(r.value) }))].map((e) => e.y), 15);
  const shown = at ?? steps.length - 1;

  return (
    <figure className="chart" ref={ref}>
      <figcaption>
        {props.title}
        <span className="reading">
          {steps.length > 0 && `Step ${count(steps[shown]!)}: ${lines.map((l) => `${l.label.toLowerCase()} ${number(l.values[shown]!, 3)}`).join(", ")}`}
        </span>
      </figcaption>
      {width > 0 && (
        <svg width={width} height={HEIGHT} onPointerMove={point} onPointerLeave={() => setHover(null)} aria-hidden="true">
          {scale.map((t) => (
            <g key={t}>
              <line className="grid" x1={M.left} x2={right} y1={y(t)} y2={y(t)} />
              <text className="tick" x={M.left - 8} y={y(t) + 4} textAnchor="end">{Number(t.toPrecision(3))}</text>
            </g>
          ))}
          {steps.length > 0 ? (
            <>
              <text className="tick" x={M.left} y={HEIGHT - 6}>0</text>
              <text className="tick" x={right} y={HEIGHT - 6} textAnchor="end">{count(last)} {last === 1 ? "step" : "steps"}</text>
            </>
          ) : (
            <text className="tick" x={M.left} y={HEIGHT - 6}>Fills in during training</text>
          )}
          {references.map((r, i) => (
            <g key={r.label}>
              <line className="reference" x1={M.left} x2={right} y1={y(r.value)} y2={y(r.value)} />
              <text className="end" x={right + 10} y={placed[lines.length + i]! + 4}>{r.label}</text>
            </g>
          ))}
          {lines.map((l, i) => (
            <g key={l.label} className={l.main ? "main" : "side"}>
              <polyline points={path(l.values)} />
              <circle cx={x(steps.at(-1)!)} cy={ends[i]!.y} r={4} />
              <text className="end" x={right + 10} y={placed[i]! + 4}>{l.label}</text>
              {at !== null && Number.isFinite(l.values[at]) && <circle cx={x(steps[at]!)} cy={y(l.values[at]!)} r={4} />}
            </g>
          ))}
          {at !== null && <line className="cross" x1={x(steps[at]!)} x2={x(steps[at]!)} y1={M.top} y2={HEIGHT - M.bottom} />}
        </svg>
      )}
      <details hidden={steps.length === 0}>
        <summary>As a table</summary>
        <table>
          <thead>
            <tr><th scope="col">Step</th>{lines.map((l) => <th key={l.label} scope="col">{l.label}</th>)}</tr>
          </thead>
          <tbody>
            {steps.map((s, i) => ({ s, i })).filter(({ i }) => i % Math.ceil(steps.length / 10) === 0 || i === steps.length - 1).map(({ s, i }) => (
              <tr key={s}><td>{count(s)}</td>{lines.map((l) => <td key={l.label}>{number(l.values[i]!, 3)}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
