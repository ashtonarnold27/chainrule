import { useCallback, useEffect, useId, useMemo, useState, type CSSProperties } from "react";
import { useLab } from "../../engine/useLab.ts";
import { Heatmap } from "../../ui/Canvas.tsx";
import { Slider, Transport } from "../../ui/Controls.tsx";
import { count } from "../../ui/format.ts";
import { LineChart } from "../../ui/LineChart.tsx";
import { loadDigits } from "../digits/data.ts";
import type { DigitData } from "../digits/session.ts";
import { AREA, LIMIT, SHEET, SIDE, type HandwritingConfig, type HandwritingFrame, type Wish } from "./session.ts";

const MOST = 6;
const STEPS = [1, 2, 4, 8, 16, 32];
const GUIDANCE = [0, 1, 2, 4, 8];
/** How long the walk from noise to digit takes on screen, in milliseconds. */
const SHOW = 2200;

export default function Handwriting() {
  const [data, setData] = useState<DigitData | null>(null);
  const [failed, setFailed] = useState(false);
  const [number, setNumber] = useState("2027");
  const [noise, setNoise] = useState(3);
  const [steps, setSteps] = useState(4);
  const [guidance, setGuidance] = useState(2);
  /** How far along the walk to look, from 0 to 1. */
  const [time, setTime] = useState(1);
  const [playing, setPlaying] = useState(false);
  const field = useId();

  useEffect(() => {
    loadDigits().then(setData, () => setFailed(true));
  }, []);
  const config = useMemo<HandwritingConfig | null>(() => data && { data, seed: 1 }, [data]);
  const lab = useLab<HandwritingFrame, Wish, HandwritingConfig>("handwriting", config);
  const { frame, tell } = lab;

  const wish = useCallback(
    () => tell({ digits: Array.from(number, Number), noise, steps: STEPS[steps]!, guidance: GUIDANCE[guidance]! }),
    [tell, number, noise, steps, guidance],
  );
  useEffect(() => {
    if (config) wish();
  }, [config, wish]);

  useEffect(() => {
    if (!playing) return;
    const began = performance.now();
    let timer = requestAnimationFrame(function advance(now) {
      const next = Math.min(1, Math.max(0, now - began) / SHOW);
      setTime(next);
      if (next < 1) timer = requestAnimationFrame(advance);
      else setPlaying(false);
    });
    return () => cancelAnimationFrame(timer);
  }, [playing]);

  const digits = frame?.digits ?? [];
  const last = frame && digits.length > 0 ? frame.stages.length / (digits.length * AREA) - 1 : 0;
  const stage = Math.round(time * last);
  return (
    <div className="lab">
      <div className="intro">
        <h1>Ask for a number and watch it appear out of noise</h1>
        <p>
          This network learns which way to nudge every pixel so that noise turns into a digit. After half a
          minute or so of training it has a handwriting of its own. The same idea, much larger, is behind
          today's image generators.
        </p>
      </div>

      <div className="bar">
        <Transport lab={{ ...lab, reset: () => { lab.reset(); wish(); } }} limit={LIMIT} onSkip={() => void lab.skip().then(wish)} />
        {failed && <p role="alert">The digits could not be loaded. Check your connection and reload the page.</p>}
      </div>

      <section className="stage handwriting" aria-label="Your number">
        <div>
          <p className="caption">{stage === last ? "Its handwriting" : stage === 0 ? "Pure noise" : `Step ${stage} of ${last}`}</p>
          <div className="number" style={{ "--n": Math.max(4, digits.length) } as CSSProperties}>
            {digits.map((digit, i) => (
              // oxlint-disable-next-line react/no-array-index-key -- a digit is its place in the number
              <figure key={i}>
                <Ink values={frame!.stages} index={stage * digits.length + i} label={`A written ${digit}`} />
                <figcaption><Ink values={frame!.closest} index={i} label={`The closest real digit to this ${digit}`} /></figcaption>
              </figure>
            ))}
          </div>
          {digits.length > 0 && (
            <p className="note">Small: the most similar of the 8,000 real digits it learned from, to check
              that it is not just copying.</p>
          )}
          <div className="scrub">
            <button type="button" disabled={!frame || playing || digits.length === 0} onClick={() => setPlaying(true)}>Watch it appear</button>
            <Slider
              label="From noise to digit" value={time} min={0} max={1} step={0.01} show={`${Math.round(time * 100)}%`}
              onChange={(v) => { setPlaying(false); setTime(v); }}
            />
          </div>
        </div>
        <div className="settings">
          <form onSubmit={(e) => e.preventDefault()}>
            <label htmlFor={field}>Write this number</label>
            <input
              id={field} inputMode="numeric" autoComplete="off" value={number} maxLength={MOST}
              onChange={(e) => setNumber(e.target.value.replaceAll(/\D/g, "").slice(0, MOST))}
            />
          </form>
          <button type="button" disabled={!frame} onClick={() => setNoise(noise + 1)}>Write it differently</button>
          <Slider label="Steps from noise to digit" value={steps} min={0} max={STEPS.length - 1} step={1} show={String(STEPS[steps])} onChange={setSteps} />
          <Slider label="How strictly to obey" value={guidance} min={0} max={GUIDANCE.length - 1} step={1} show={String(GUIDANCE[guidance])} onChange={setGuidance} />
          <p className="note">{remark(STEPS[steps]!, GUIDANCE[guidance]!)}</p>
        </div>
      </section>

      <div className="below">
        <section className="results" aria-label="Results">
          <dl className="figures">
            <div><dt>Read as the digit asked for</dt><dd>{frame ? `${frame.recognised} of ${SHEET}` : "–"}</dd></div>
            <div><dt>Weights to learn</dt><dd>{frame ? count(frame.parameters) : "–"}</dd></div>
          </dl>
          <LineChart title="Loss" steps={frame?.history.steps ?? []} lines={[{ label: "Learning", values: frame?.history.series.loss ?? [], main: true }]} />
        </section>
        <section aria-label="Practice sheet">
          <h2>Practice sheet</h2>
          <div className="sheet">
            {Array.from({ length: SHEET }, (_, i) => (
              // oxlint-disable-next-line react/no-array-index-key -- a place on the sheet
              frame ? <Ink key={i} values={frame.sheet} index={i} label={`Practice ${i % 10}`} /> : <span key={i} />
            ))}
          </div>
          <p className="note">
            Always from the same noise, so any change is something it learned. Each one is read by finding the most
            similar real digit. That simple reader gets 94% of real unseen digits right.
          </p>
        </section>
      </div>
    </div>
  );
}

function remark(steps: number, guidance: number): string {
  if (guidance === 0) return "At 0 it ignores your number and writes whatever the noise suggests.";
  if (steps === 1) return "In a single step it can only guess the average digit, so the strokes blur.";
  if (guidance >= 8) return "Pushed this hard, every digit becomes a bold cliché.";
  return "Try a single step, or strictness 0.";
}

/** One 14 x 14 picture. Noise lighter than paper or darker than ink is cut off. */
function Ink({ values, index, label }: { values: Float32Array; index: number; label: string }) {
  const picture = useMemo(
    () => values.slice(index * AREA, (index + 1) * AREA).map((v) => Math.max(0, (v + 1) / 2)),
    [values, index],
  );
  return <Heatmap values={picture} size={SIDE} ink label={label} />;
}
