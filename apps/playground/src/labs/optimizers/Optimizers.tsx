import { useEffect, useMemo, useReducer, useRef, useState, type PointerEvent } from "react";
import { paint, prepare, useSize } from "../../ui/Canvas.tsx";
import { Choice, Slider } from "../../ui/Controls.tsx";
import { compact, count, number } from "../../ui/format.ts";
import { usePalette, type Palette } from "../../ui/palette.ts";
import { Race, RACERS, type RacerId } from "./race.ts";
import { curvature, heights, SURFACES, type Surface } from "./surfaces.ts";

const LIMIT = 400;
const PER_SECOND = 30;
const SPEEDS = [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5];

export default function Optimizers() {
  const [id, setId] = useState(SURFACES[0]!.id);
  const surface = SURFACES.find((s) => s.id === id)!;
  const [start, setStart] = useState(surface.start);
  const [speed, setSpeed] = useState(3);
  const [running, setRunning] = useState(true);
  const [round, setRound] = useState(0);
  const [only, setOnly] = useState<RacerId | null>(null);
  const [, redraw] = useReducer((n: number) => n + 1, 0);
  // A new object whenever any of these change, which is also what "Race again" does.
  // oxlint-disable-next-line react/exhaustive-deps
  const race = useMemo(() => new Race(surface, start, SPEEDS[speed]), [surface, start, speed, round]);
  const bend = useMemo(() => curvature(surface, ...start), [surface, start]);
  const { steps } = race;
  const done = steps >= LIMIT;

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => {
      if (race.steps >= LIMIT) return;
      race.step();
      redraw();
    }, 1000 / PER_SECOND);
    return () => clearInterval(timer);
  }, [race, running]);

  return (
    <div className="lab">
      <div className="intro">
        <h1>Five ways down a hill</h1>
        <p>
          Training is walking downhill in thousands of dimensions at once. Here are two, so you can watch. Click
          anywhere on the map to start the race from there.
        </p>
      </div>
      <div className="bar">
        <div className="transport">
          <button type="button" className="primary" disabled={done} onClick={() => setRunning(!running)}>
            {done ? "Finished" : running ? "Pause" : "Continue"}
          </button>
          <button type="button" disabled={running || done} onClick={() => { race.step(); redraw(); }}>One step</button>
          <button type="button" onClick={() => { setRound(round + 1); setRunning(true); }}>Race again</button>
          <p className="progress"><b>{count(steps)}</b> {steps === 1 ? "step" : "steps"}</p>
        </div>
        <Choice
          label="Landscape" value={id} options={SURFACES.map((s) => ({ value: s.id, label: s.title }))}
          onChange={(v) => {
            setId(v);
            setStart(SURFACES.find((s) => s.id === v)!.start);
            setRunning(true);
          }}
        />
      </div>
      <section className="stage hills" aria-label="The race">
        <div>
          <Map surface={surface} race={race} steps={steps} only={only} onStart={(p) => { setStart(p); setRunning(true); }} />
          <div className="ground">
            <p>{surface.note}</p>
            <div>
              <h2>At the start</h2>
              <p>
                Slope ({number(bend.slope[0])}, {number(bend.slope[1])}). {describeBend(...bend.bends)}
            </p>
            </div>
          </div>
        </div>
        <div className="racers">
          <table>
            <thead><tr><th scope="col">Optimizer</th><th scope="col">Height now</th></tr></thead>
            <tbody>
              {RACERS.map(({ id: racer, title, idea }, i) => (
                <tr key={racer} className={only && only !== racer ? "dim" : ""} onPointerEnter={() => setOnly(racer)} onPointerLeave={() => setOnly(null)}>
                  <th scope="row"><i className={`key ${racer}`} />{title}<small>{idea}</small></th>
                  <td>{race.racers[i]!.height > 1e9 || !Number.isFinite(race.racers[i]!.height) ? "Flew off" : compact(race.racers[i]!.height)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Slider label="Learning rates" value={speed} min={0} max={SPEEDS.length - 1} step={1} show={`${SPEEDS[speed]}×`} onChange={(v) => { setSpeed(v); setRunning(true); }} />
        </div>
      </section>
    </div>
  );
}

/** Puts the two curvatures into words. `most` is the larger one, with its sign. */
function describeBend(most: number, least: number): string {
  if (most > 0 && least < 0) {
    return `The ground curves up one way (${compact(most)}) and down the other (${compact(least)}), like a saddle.`;
  }
  if (most <= 0) return `The ground curves down every way (${compact(most)} and ${compact(least)}), like the top of a hill.`;
  const ratio = most / least;
  return `The ground curves up every way, by ${compact(most)} at most and ${compact(least)} at least. ${
    ratio > 1.5 ? `That is a ratio of ${compact(ratio)}. The higher it is, the harder for plain descent.` : "It is nearly round, which is easy for everyone."
  }`;
}

function Map(props: { surface: Surface; race: Race; steps: number; only: RacerId | null; onStart(p: [number, number]): void }) {
  const { surface, race, steps, only } = props;
  const [box, { width }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();
  const [left, right, bottom, top] = surface.view;
  const height = Math.round(width * Math.min(0.78, Math.max(0.62, (top - bottom) / (right - left))));

  // The ground does not change during a race, so it is drawn once and kept.
  const ground = useMemo(() => (width === 0 ? null : terrain(surface, width, height, palette)), [surface, width, height, palette]);

  useEffect(() => {
    if (!ground) return;
    const g = prepare(canvas.current!, width, height);
    g.drawImage(ground, 0, 0, width, height);
    const style = getComputedStyle(canvas.current!);
    const px = (x: number): number => ((x - left) / (right - left)) * width;
    const py = (y: number): number => ((top - y) / (top - bottom)) * height;
    const heads: { title: string; x: number; y: number }[] = [];
    race.racers.forEach(({ id, path }, i) => {
      g.globalAlpha = only && only !== id ? 0.15 : 1;
      g.strokeStyle = g.fillStyle = style.getPropertyValue(`--${id}`);
      g.lineWidth = 2;
      g.lineJoin = "round";
      g.beginPath();
      for (let k = 0; k < path.length; k += 2) g.lineTo(px(path[k]!), py(path[k + 1]!));
      g.stroke();
      const [x, y] = [px(path.at(-2)!), py(path.at(-1)!)];
      g.beginPath();
      g.arc(x, y, 6, 0, 2 * Math.PI);
      g.fill();
      g.strokeStyle = palette.surface;
      g.stroke();
      if (!only || only === id) heads.push({ title: RACERS[i]!.title, x, y });
    });
    g.globalAlpha = 1;
    g.font = `500 13px ${style.fontFamily}`;
    g.lineWidth = 4;
    g.strokeStyle = palette.surface;
    g.fillStyle = palette.ink;
    // A name sits beside its dot while the dot is on its own. In a crowd, the table's keys have to do.
    for (const h of heads) {
      if (h.x < 0 || h.x > width || h.y < 12 || h.y > height) continue;
      if (heads.some((o) => o !== h && Math.abs(o.y - h.y) < 20 && Math.abs(o.x - h.x) < 120)) continue;
      const flip = h.x > width - 110;
      g.textAlign = flip ? "right" : "left";
      const x = h.x + (flip ? -12 : 12);
      g.strokeText(h.title, x, h.y + 4);
      g.fillText(h.title, x, h.y + 4);
    }
  }, [ground, race, steps, only, width, height, palette, left, right, bottom, top]);

  const place = (e: PointerEvent): void => {
    const r = e.currentTarget.getBoundingClientRect();
    props.onStart([
      left + ((e.clientX - r.left) / r.width) * (right - left),
      top - ((e.clientY - r.top) / r.height) * (top - bottom),
    ]);
  };
  return (
    <div className="map" ref={box} onPointerDown={place} style={{ height }}>
      <canvas ref={canvas} role="img" aria-label="Map of the landscape with the path of each optimizer. A stronger shade is higher." />
    </div>
  );
}

const BANDS = 14;

/** The map without the race: steps of shade, stronger where it is higher, with smooth edges. */
function terrain(surface: Surface, width: number, height: number, palette: Palette): HTMLCanvasElement {
  const scale = window.devicePixelRatio || 1;
  const [columns, rows] = [Math.round(width * scale), Math.round(height * scale)];
  const z = heights(surface, columns, rows);
  const { low, high } = z.reduce((r, v) => ({ low: Math.min(r.low, v), high: Math.max(r.high, v) }), { low: Infinity, high: -Infinity });
  // The power packs bands together near the bottom, where the differences that matter are small.
  const band = z.map((v) => ((v - low) / (high - low)) ** 0.42 * BANDS);
  const shades = band.map((b, i) => {
    const across = Math.abs(b - band[i % columns === 0 ? i + 1 : i - 1]!);
    const down = Math.abs(b - band[i < columns ? i + columns : i - columns]!);
    // How far past the edge of its band this pixel is, in pixels: the last one is blended.
    const past = (b - Math.floor(b)) / Math.max(Math.hypot(across, down), 1e-6);
    return ((Math.floor(b) - 1 + Math.min(past, 1)) / BANDS) * 0.34;
  });
  return paint(shades, columns, palette.inkRamp);
}
