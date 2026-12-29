import { Random, type ActivationName } from "chainrule";
import { useCallback, useEffect, useMemo, useState } from "react";
import { linked, useLink } from "../../engine/link.ts";
import { useLab } from "../../engine/useLab.ts";
import { Choice, CopyLink, Slider, Transport } from "../../ui/Controls.tsx";
import { number, percent } from "../../ui/format.ts";
import { LineChart } from "../../ui/LineChart.tsx";
import { DATASETS, sample } from "./datasets.ts";
import { Field } from "./Field.tsx";
import { Network, type Spot } from "./Network.tsx";
import { fromLink, MOST_LAYERS, MOST_NEURONS, RATES, START, toLink, type Source } from "./link.ts";
import type { ShapesCommand, ShapesConfig, ShapesFrame } from "./session.ts";

export default function Shapes() {
  const [opening] = useState(() => fromLink(linked()));
  const [source, setSource] = useState(opening.source);
  const [noise, setNoise] = useState(opening.noise);
  const [hidden, setHidden] = useState(opening.hidden);
  const [activation, setActivation] = useState(opening.activation);
  const [optimizer, setOptimizer] = useState(opening.optimizer);
  const [rate, setRate] = useState(opening.rate);
  const [drawn, setDrawn] = useState(opening.drawn);
  const [seed, setSeed] = useState(opening.seed);
  useLink("shapes", toLink({ source, noise, hidden, activation, optimizer, rate, drawn, seed }));
  const [spot, setSpot] = useState<Spot | null>(null);
  const [heldOut, setHeldOut] = useState(false);

  const points = useMemo(() => {
    if (source === "drawn") return { train: START.drawn, test: null };
    const rng = new Random(11);
    return { train: sample(source, 260, noise, rng), test: sample(source, 200, noise, rng) };
  }, [source, noise]);
  // The learning rate is left out on purpose: it changes a running network instead of restarting it.
  const [firstRate] = useState(RATES[rate]!);
  const config = useMemo<ShapesConfig>(
    () => ({ ...points, hidden, activation, optimizer, lr: firstRate, seed }),
    [points, hidden, activation, optimizer, firstRate, seed],
  );
  const lab = useLab<ShapesFrame, ShapesCommand, ShapesConfig>("shapes", config, true);
  const { tell } = lab;
  const { frame } = lab;

  // A new network starts at the first rate and with the first points. Bring it up to date.
  const brief = useCallback(() => {
    tell({ lr: RATES[rate]! });
    if (source === "drawn") tell({ train: drawn });
  }, [tell, rate, source, drawn]);
  useEffect(brief, [brief, config]);
  const add = (x: number, y: number, label: 0 | 1): void => {
    const next = { xy: Float32Array.of(...drawn.xy, x, y), label: Float32Array.of(...drawn.label, label) };
    setDrawn(next);
  };

  const looked = spot && frame?.neurons[spot.layer]?.[spot.neuron];
  return (
    <div className="lab">
      <div className="intro">
        <h1>Bend a plane until two shapes come apart</h1>
        <p>
          Each tile shows what one neuron answers at every point of the square. The first layer can only draw
          straight edges. Later layers combine them into curves. Point at a neuron to see its view up close.
        </p>
      </div>

      <div className="bar">
        {/* Other random weights each time, because a network can start unlucky and get stuck. */}
        <Transport lab={{ ...lab, reset: () => setSeed(seed + 1) }} />
        <Choice
          label="Points"
          value={source}
          onChange={(v: Source) => {
            setSource(v);
            setDrawn(START.drawn);
          }}
          options={[
            ...DATASETS.map((d) => ({ value: d.name as Source, label: d.title })),
            { value: "drawn" as Source, label: "Draw my own" },
          ]}
        />
      </div>

      <section className="stage shapes" aria-label="The network">
        <Network
          hidden={hidden}
          frame={frame}
          spot={spot}
          onSpot={setSpot}
          onNeurons={(layer, count) => setHidden(hidden.with(layer, count))}
          most={MOST_NEURONS}
        />
        <div className="answer">
          <p className="caption">
            {spot && looked ? `Layer ${spot.layer + 1}, neuron ${spot.neuron + 1}` : "The network's answer"}
          </p>
          <Field
            values={looked || frame?.field || null}
            train={source === "drawn" ? drawn : points.train}
            test={heldOut ? points.test : null}
            onAdd={source === "drawn" ? add : undefined}
          />
          {source !== "drawn" && (
            <label className="check">
              <input type="checkbox" checked={heldOut} onChange={(e) => setHeldOut(e.target.checked)} />
              Show the points it never learns from
            </label>
          )}
        </div>
      </section>

      <div className="below">
        <section className="settings" aria-label="Settings">
          <div className="stepper">
            <span>Hidden layers</span>
            <button type="button" aria-label="Fewer layers" disabled={hidden.length <= 1} onClick={() => setHidden(hidden.slice(0, -1))}>−</button>
            <output>{hidden.length}</output>
            <button type="button" aria-label="More layers" disabled={hidden.length >= MOST_LAYERS} onClick={() => setHidden([...hidden, 6])}>+</button>
          </div>
          <Choice
            label="Activation" value={activation} onChange={(v: ActivationName) => setActivation(v)}
            options={[
              { value: "tanh", label: "tanh" }, { value: "relu", label: "relu" },
              { value: "gelu", label: "gelu" }, { value: "linear", label: "none" },
            ]}
          />
          <Choice
            label="Optimizer" value={optimizer} onChange={(v: ShapesConfig["optimizer"]) => setOptimizer(v)}
            options={[
              { value: "adam", label: "Adam" }, { value: "momentum", label: "Momentum" }, { value: "sgd", label: "Plain" },
            ]}
          />
          <Slider
            label="Learning rate" value={rate} min={0} max={RATES.length - 1} step={1} show={String(RATES[rate])}
            onChange={setRate}
          />
          {source !== "drawn" && (
            <Slider label="Noise" value={noise} min={0} max={0.15} step={0.01} show={number(noise)} onChange={setNoise} />
          )}
          {activation === "linear" && (
            <p className="note">
              Without an activation, any number of layers collapses into one matrix. The answer can only be a
              straight line.
            </p>
          )}
          <CopyLink />
        </section>
        <section className="results" aria-label="Results">
          <dl className="figures">
            <div><dt>Right on its own points</dt><dd>{percent(frame?.accuracy ?? NaN)}</dd></div>
            {source !== "drawn" && <div><dt>Right on unseen points</dt><dd>{percent(frame?.testAccuracy ?? NaN)}</dd></div>}
          </dl>
          <LineChart
            title="Loss"
            steps={frame?.history.steps ?? []}
            lines={[
              { label: "Learned", values: frame?.history.series.train ?? [] },
              { label: "Unseen", values: frame?.history.series.test ?? [], main: true },
            ]}
          />
        </section>
      </div>
    </div>
  );
}
