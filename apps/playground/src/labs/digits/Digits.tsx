import { useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../../engine/useLab.ts";
import { Heatmap } from "../../ui/Canvas.tsx";
import { Transport } from "../../ui/Controls.tsx";
import { count, percent } from "../../ui/format.ts";
import { LineChart } from "../../ui/LineChart.tsx";
import { loadDigits } from "./data.ts";
import { DrawPad } from "./DrawPad.tsx";
import type { DigitData, DigitsCommand, DigitsConfig, DigitsFrame, Maps } from "./session.ts";

const LIMIT = 2500;

export default function Digits() {
  const [data, setData] = useState<DigitData | null>(null);
  const [failed, setFailed] = useState(false);
  const [picture, setPicture] = useState<Float32Array>(() => new Float32Array(784));
  const [example, setExample] = useState(0);
  const [why, setWhy] = useState(false);

  useEffect(() => {
    loadDigits().then(setData, () => setFailed(true));
  }, []);
  const config = useMemo<DigitsConfig | null>(() => data && { data, seed: 1, lr: 3e-3 }, [data]);
  const lab = useLab<DigitsFrame, DigitsCommand, DigitsConfig>("digits", config);
  const { frame, tell } = lab;

  /** What the person last put on the pad. */
  const chosen = useRef<Float32Array | null>(null);
  const look = (next: Float32Array): void => {
    chosen.current = next;
    setPicture(next);
    tell({ look: next });
  };
  const showExample = (index: number): void => {
    if (!data) return;
    setExample(index);
    look(image(data, index));
  };
  // The first example goes up as soon as there is a network to show it to, unless someone was quicker.
  const ready = frame !== null;
  useEffect(() => {
    if (!data) return;
    const first = chosen.current ?? image(data, 0);
    setPicture(first);
    tell({ look: first });
  }, [data, ready, tell]);

  const best = frame ? frame.guess.indexOf(Math.max(...frame.guess)) : 0;
  return (
    <div className="lab">
      <div className="intro">
        <h1>Teach it to read, then test it with your own handwriting</h1>
        <p>
          A small convolutional network learns from 8,000 handwritten digits, usually past 90% in the first few
          hundred steps. Draw on the pad at any time and follow your digit through the layers.
        </p>
      </div>

      <div className="bar">
        <Transport
          lab={{ ...lab, reset: () => { lab.reset(); tell({ look: picture }); } }} limit={LIMIT}
          onSkip={() => void lab.skip().then(() => tell({ look: chosen.current ?? picture }))}
        />
        {failed && <p role="alert">The digits could not be loaded. Check your connection and reload the page.</p>}
      </div>

      <section className="stage digits" aria-label="Your digit on its way through the network">
        <div className="input">
          <p className="caption">{why ? `What counts for and against a ${best}` : "Draw a digit"}</p>
          <DrawPad picture={picture} evidence={why ? (frame?.evidence ?? null) : null} onDraw={look} />
          <div className="row">
            <button type="button" disabled={!data} onClick={() => look(new Float32Array(784))}>Clear</button>
            <button type="button" disabled={!data} onClick={() => showExample((example + 1) % (data?.test ?? 1))}>Next example</button>
          </div>
          <label className="check">
            <input type="checkbox" checked={why} onChange={(e) => setWhy(e.target.checked)} />
            Show which ink decides
          </label>
        </div>
        <div>
          <p className="caption">Eight filters find strokes</p>
          <Layer maps={frame?.first} filters={frame?.filters} columns={2} name="Filter" />
        </div>
        <div>
          <p className="caption">Sixteen more find shapes in those</p>
          <Layer maps={frame?.second} columns={4} name="Shape" />
        </div>
        <div className="guesses">
          <p className="caption">Its guess</p>
          <ol>
            {Array.from({ length: 10 }, (_, digit) => {
              const p = frame?.guess[digit] ?? 0;
              return (
                // oxlint-disable-next-line react/no-array-index-key -- the digit is the index
                <li key={digit} className={frame && digit === best ? "best" : ""}>
                  <b>{digit}</b>
                  <span><i style={{ width: `${p * 100}%` }} /></span>
                  <em>{percent(p)}</em>
                </li>
              );
            })}
          </ol>
        </div>
      </section>

      <div className="below">
        <section className="results" aria-label="Results">
          <dl className="figures">
            <div><dt>Right on 1,000 unseen digits</dt><dd>{percent(frame?.accuracy ?? NaN)}</dd></div>
            <div><dt>Weights to learn</dt><dd>{frame ? count(frame.parameters) : "–"}</dd></div>
          </dl>
          <LineChart title="Loss" steps={frame?.history.steps ?? []} lines={[{ label: "Learning", values: frame?.history.series.loss ?? [], main: true }]} />
        </section>
        <section className="mistakes" aria-label="Mistakes">
          <h2>{frame ? `${count(frame.mistakeCount)} still wrong, worst first` : "Mistakes"}</h2>
          <ul>
            {data && frame?.mistakes.map((m) => (
              <li key={m.index}>
                <button type="button" onClick={() => showExample(m.index)}>
                  <Heatmap values={data.pixels} offset={(data.train + m.index) * 784} size={28} gain={1 / 255} ink label={`A ${m.label}`} />
                  <span>{m.label}, read as {m.guess}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}

function image(data: DigitData, testIndex: number): Float32Array {
  const start = (data.train + testIndex) * 784;
  return Float32Array.from(data.pixels.subarray(start, start + 784), (v) => v / 255);
}

function Layer(props: { maps?: Maps; filters?: Maps; columns: number; name: string }) {
  const { maps, filters } = props;
  const top = useMemo(() => maps?.values.reduce((m, v) => Math.max(m, v), 1e-6) ?? 1, [maps]);
  const strongest = useMemo(() => filters?.values.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-6) ?? 1, [filters]);
  if (!maps) return <div className="maps empty" style={{ gridTemplateColumns: `repeat(${props.columns}, 1fr)` }} />;
  return (
    <div className="maps" style={{ gridTemplateColumns: `repeat(${props.columns}, 1fr)` }}>
      {Array.from({ length: maps.channels }, (_, c) => (
        // oxlint-disable-next-line react/no-array-index-key -- a channel is its position
        <div key={c}>
          {filters && (
            <Heatmap className="filter" values={filters.values} offset={c} stride={filters.channels} size={filters.size} gain={1 / strongest} label={`${props.name} ${c + 1}'s weights`} />
          )}
          <Heatmap values={maps.values} offset={c} stride={maps.channels} size={maps.size} gain={1 / top} label={`${props.name} ${c + 1}'s output`} />
        </div>
      ))}
    </div>
  );
}
