import { useCallback, useEffect, useMemo, useState, type PointerEvent } from "react";
import { useLab } from "../../engine/useLab.ts";
import { Heatmap } from "../../ui/Canvas.tsx";
import { Choice, Transport } from "../../ui/Controls.tsx";
import { percent } from "../../ui/format.ts";
import { LineChart } from "../../ui/LineChart.tsx";
import {
  HOURS, LIMIT, type AdditionCommand, type AdditionConfig, type AdditionFrame, type Clock, type Parts,
} from "./session.ts";

const DECAY = 3;

export default function Addition() {
  const [decay, setDecay] = useState<"on" | "off">("on");
  const [sum, setSum] = useState({ a: 45, b: 30 });
  const [parts, setParts] = useState<Parts>("all");
  const config = useMemo<AdditionConfig>(() => ({ decay: decay === "on" ? DECAY : 0, seed: 1 }), [decay]);
  const lab = useLab<AdditionFrame, AdditionCommand, AdditionConfig>("addition", config);
  const { frame, tell } = lab;
  const ask = useCallback(() => tell({ ...sum, parts }), [tell, sum, parts]);
  useEffect(ask, [ask, config]);

  return (
    <div className="lab">
      <div className="intro">
        <h1>First it learns by heart. Then it learns to add.</h1>
        <p>
          The sums are on a clock with {HOURS} hours, so 45 + 30 is 16. The network practises half of them. Soon it knows
          that half perfectly and every other sum wrong. Keep training, and it finds out how adding works.
        </p>
      </div>

      <div className="bar">
        <Transport
          lab={{ ...lab, reset: () => { lab.reset(); ask(); } }} limit={LIMIT}
          onSkip={decay === "on" ? () => void lab.skip().then(ask) : undefined}
        />
        <Choice
          label="Pull weights towards zero" value={decay} onChange={(v: "on" | "off") => setDecay(v)}
          options={[{ value: "on", label: "Yes" }, { value: "off", label: "No" }]}
        />
      </div>

      <section className="stage addition" aria-label="Inside the network">
        <Table frame={frame} sum={sum} onSum={setSum} />
        <div>
          <p className="caption">How it pictures the numbers</p>
          <div className="clocks">
            {frame?.clocks.map((c, i) => (
              // oxlint-disable-next-line react/no-array-index-key -- the strongest clock changes, its place does not
              <Dial key={i} clock={c} a={frame.a} b={frame.b} />
            ))}
          </div>
          <p className="note">
            Each dot is one of the numbers 0 to {HOURS - 1}. At first they are scattered. Then they line up in circles,
            and adding becomes turning: the thin hands are {sum.a} and {sum.b}, the thick one is their sum.
            The fainter a circle, the less it counts.
          </p>
        </div>
      </section>

      <div className="below">
        <section className="settings" aria-label="Settings">
          <Choice
            label="Let it use" value={parts} onChange={(v: Parts) => setParts(v)}
            options={[
              { value: "all", label: "Everything" }, { value: "clocks", label: "Only the circles" },
              { value: "rest", label: "All but the circles" },
            ]}
          />
          <p className="note">
            This changes its answers and not its training. If the circles are the method, they should be enough, and
            without them it should fail.
          </p>
          {decay === "off" && (
            <p className="note">
              Knowing by heart takes large weights, and a method gets by with small ones. With nothing pulling the weights
              down, there is no reason to look for the method.
            </p>
          )}
        </section>
        <section className="results" aria-label="Results">
          <dl className="figures">
            <div><dt>Right on practised sums</dt><dd>{percent(frame?.right.seen ?? NaN)}</dd></div>
            <div><dt>Right on all other sums</dt><dd>{percent(frame?.right.unseen ?? NaN)}</dd></div>
          </dl>
          <LineChart
            title="Right answers, in percent" steps={frame?.history.steps ?? []}
            lines={[
              { label: "Practised", values: frame?.history.series.seen ?? [] },
              { label: "Other", values: frame?.history.series.unseen ?? [], main: true },
            ]}
          />
        </section>
      </div>
    </div>
  );
}

function Table({ frame, sum, onSum }: {
  frame: AdditionFrame | null;
  sum: { a: number; b: number };
  onSum(sum: { a: number; b: number }): void;
}) {
  const point = (e: PointerEvent<HTMLElement>): void => {
    if (e.type === "pointermove" && e.pointerType !== "mouse") return;
    const box = e.currentTarget.getBoundingClientRect();
    const cell = (at: number, size: number): number => Math.max(0, Math.min(HOURS - 1, Math.floor((at / size) * HOURS)));
    onSum({ a: cell(e.clientY - box.top, box.height), b: cell(e.clientX - box.left, box.width) });
  };
  const best = frame?.answers[0];
  const right = (sum.a + sum.b) % HOURS;
  const field = (name: "a" | "b", label: string) => (
    <input
      type="number" min={0} max={HOURS - 1} aria-label={label} value={sum[name]}
      onChange={(e) => onSum({ ...sum, [name]: Math.max(0, Math.min(HOURS - 1, Math.floor(Number(e.target.value)))) })}
    />
  );
  return (
    <div>
      <p className="caption">All {HOURS} × {HOURS} sums</p>
      <div className="sums" onPointerDown={point} onPointerMove={point}>
        {frame && <Heatmap values={frame.sure} size={HOURS} label="How sure the network is of each right answer" />}
        <i aria-hidden="true" style={{ top: `${(sum.a / HOURS) * 100}%`, left: `${(sum.b / HOURS) * 100}%` }} />
      </div>
      <p className="note">Red where it is sure of the right answer. Point at a sum to ask for it.</p>
      <p className="ask">
        {field("a", "First number")} + {field("b", "Second number")} =
        <b>{best?.sum ?? "–"}</b>
        <span>
          {best && `${percent(best.probability)} sure, ${best.sum === right ? "right" : `but it is ${right}`}. ${frame.practised ? "Practised" : "Never practised"}.`}
        </span>
      </p>
    </div>
  );
}

/** One circle, with hands for both numbers and their sum. */
function Dial({ clock, a, b }: { clock: Clock; a: number; b: number }) {
  const at = (n: number): [number, number] => {
    const [up, across] = [clock.xy[2 * n]!, clock.xy[2 * n + 1]!];
    // Before there is a circle, some dots lie far out. They wait at the edge.
    const size = 40 * Math.min(1, 1.33 / Math.hypot(up, across));
    return [across * size, -up * size];
  };
  const sum = (a + b) % HOURS;
  const hand = (n: number, className: string) => {
    const [x, y] = at(n);
    return <line className={className} x1="0" y1="0" x2={x.toFixed(1)} y2={y.toFixed(1)} />;
  };
  return (
    <figure style={{ opacity: Math.max(0.3, Math.min(1, clock.share * 9)) }}>
      <svg viewBox="-58 -58 116 116" role="img" aria-label={`The numbers in circle ${clock.turns}`}>
        {Array.from({ length: HOURS }, (_, n) => {
          const [x, y] = at(n);
          return <circle key={n} className={n === sum ? "sum" : n === a || n === b ? "part" : ""} cx={x.toFixed(1)} cy={y.toFixed(1)} r={n === sum ? 4 : n === a || n === b ? 3 : 1.7} />;
        })}
        {hand(a, "part")}
        {hand(b, "part")}
        {hand(sum, "sum")}
      </svg>
      <figcaption>+1 is {clock.turns}/{HOURS} turn</figcaption>
    </figure>
  );
}
