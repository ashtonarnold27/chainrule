import { useCallback, useEffect, useMemo, useState } from "react";
import { useLab } from "../../engine/useLab.ts";
import { Heatmap } from "../../ui/Canvas.tsx";
import { Choice, Transport } from "../../ui/Controls.tsx";
import { number, percent } from "../../ui/format.ts";
import { LineChart } from "../../ui/LineChart.tsx";
import { shadeCss, usePalette } from "../../ui/palette.ts";
import {
  clean, CONTEXT, LETTERS, LIMIT, type HeadId, type LookupCommand, type LookupConfig, type LookupFrame,
} from "./session.ts";

export default function Lookup() {
  const [layers, setLayers] = useState<"1" | "2">("2");
  const [text, setText] = useState("GOLDFISHGOLDFI");
  const [removed, setRemoved] = useState<HeadId[]>([]);
  const config = useMemo<LookupConfig>(() => ({ layers: Number(layers), seed: 4 }), [layers]);
  const lab = useLab<LookupFrame, LookupCommand, LookupConfig>("lookup", config);
  const { frame, tell } = lab;

  const look = useCallback(() => tell({ text, removed }), [tell, text, removed]);
  useEffect(look, [look, config]);

  return (
    <div className="lab">
      <div className="intro">
        <h1>Catch a network discovering how to look things up</h1>
        <p>
          It only ever sees random letters that start to repeat. Nothing can be learned by heart, so it has to
          invent a method: find the last time this letter came up, and say what followed. The method appears
          quite suddenly, after 200 steps or so.
        </p>
      </div>

      <div className="bar">
        <Transport
          lab={{ ...lab, reset: () => { lab.reset(); look(); } }} limit={LIMIT}
          onSkip={layers === "2" ? () => void lab.skip().then(look) : undefined}
        />
        <Choice
          label="Layers" value={layers}
          onChange={(v: "1" | "2") => {
            setLayers(v);
            setRemoved([]);
          }}
          options={[{ value: "1", label: "One" }, { value: "2", label: "Two" }]}
        />
      </div>

      <Inside frame={frame} text={text} onText={(t) => setText(clean(t))} removed={removed} onRemoved={setRemoved} />

      <div className="below">
        <section className="results" aria-label="Results">
          <dl className="figures">
            <div><dt>Right where a row repeats</dt><dd>{percent(frame?.right ?? NaN)}</dd></div>
            <div><dt>Surprise there</dt><dd>{frame ? number(frame.surprise) : "–"}</dd></div>
          </dl>
          <p className="note">
            {removed.length > 0
              ? `Without ${removed.length === 1 ? "the removed head" : `${removed.length} removed heads`}. The chart shows the whole network.`
              : "Measured on 24 rows it never trains on."}
          </p>
        </section>
        <section aria-label="Progress">
          <LineChart
            title="Surprise at the repeated letters" steps={frame?.history.steps ?? []}
            lines={[{ label: "Unseen", values: frame?.history.series.surprise ?? [], main: true }]}
            references={[{ label: "Blind guess", value: Math.log(LETTERS) }]}
          />
        </section>
      </div>
    </div>
  );
}

/** Which of the two jobs a head does, if it clearly does one. */
function describe({ previous, lookup }: { previous: number; lookup: number }): string {
  if (Math.max(previous, lookup) < 0.15) return "no clear job";
  return lookup > previous ? `looks up ${percent(lookup)}` : `one back ${percent(previous)}`;
}

function Inside(props: {
  frame: LookupFrame | null;
  text: string;
  onText(text: string): void;
  removed: HeadId[];
  onRemoved(removed: HeadId[]): void;
}) {
  const { frame, text, removed } = props;
  const [chosen, setChosen] = useState<HeadId>({ layer: 1, head: 0 });
  const [at, setAt] = useState<number | null>(null);
  const { ramp } = usePalette();
  const letters = frame?.text ?? "";
  const n = letters.length;
  const position = Math.min(at ?? n - 1, n - 1);
  const layer = Math.min(chosen.layer, (frame?.jobs.length ?? 2) - 1);
  const weights = frame?.attention[layer]?.[chosen.head];
  const row = weights && position >= 0 ? weights.subarray(position * n, (position + 1) * n) : null;
  const top = row ? Math.max(...row, 1e-6) : 1;
  const isRemoved = (l: number, h: number): boolean => removed.some((r) => r.layer === l && r.head === h);
  const gone = isRemoved(layer, chosen.head);
  const guess = frame?.guesses[position];

  return (
    <section className="stage attention" aria-label="Attention">
      <div>
        <label className="caption" htmlFor="row">Write a word, then begin it again</label>
        <input id="row" value={text} maxLength={CONTEXT} onChange={(e) => props.onText(e.target.value)} autoComplete="off" spellCheck={false} />
        <div className="letters guessing" onPointerLeave={() => setAt(null)}>
          {[...letters].map((c, i) => {
            const { letter } = frame!.guesses[i]!;
            const right = letters[i + 1] === letter;
            return (
              <button
                // oxlint-disable-next-line react/no-array-index-key -- letters are told apart by position
                key={i} type="button" aria-label={`Position ${i + 1}, ${c}, expects ${letter}`}
                className={i === position ? "here" : i > position ? "later" : ""}
                style={{ background: row && i <= position ? shadeCss(ramp, (row[i]! / top) * 0.75) : undefined }}
                onPointerEnter={() => setAt(i)} onFocus={() => setAt(i)}
              >
                {c}
                <small className={right ? "right" : ""}>{letter}</small>
              </button>
            );
          })}
        </div>
        <p className="note">
          Below each letter: what it expects next, bold where that comes true. Shaded: where the chosen head looks from the framed letter.
        </p>
        {guess && (
          <p className="expects">
            After {letters.slice(Math.max(0, position - 7), position + 1)} it expects <b>{guess.letter}</b> <span>{percent(guess.probability)}</span>
          </p>
        )}
      </div>
      <div className="heads" role="group" aria-label="Attention heads">
        {frame?.jobs.map((jobs, l) => (
          // oxlint-disable-next-line react/no-array-index-key -- a layer is its position
          <div key={l}>
            <p>Layer {l + 1}</p>
            {jobs.map((job, h) => {
              return (
                <button
                  // oxlint-disable-next-line react/no-array-index-key -- a head is its position
                  key={h} type="button" aria-pressed={layer === l && chosen.head === h}
                  className={isRemoved(l, h) ? "removed" : ""}
                  aria-label={`Layer ${l + 1}, head ${h + 1}${isRemoved(l, h) ? ", removed" : ""}`} onClick={() => setChosen({ layer: l, head: h })}
                >
                  {n > 0 && <Heatmap values={frame.attention[l]![h]!} size={n} gain={2} label={`Attention of head ${h + 1}`} />}
                  <small>{isRemoved(l, h) ? "removed" : describe(job)}</small>
                </button>
              );
            })}
          </div>
        ))}
        <button
          type="button" disabled={!frame}
          onClick={() => props.onRemoved(gone ? removed.filter((r) => r.layer !== layer || r.head !== chosen.head) : [...removed, { layer, head: chosen.head }])}
        >
          {gone ? "Put this head back" : "Remove this head"}
        </button>
        <p className="note">
          “Looks up” is attention to what came next last time. “One back” is attention to the letter just before,
          which the second layer needs to know. Removing heads affects its answers, not its training.
        </p>
      </div>
    </section>
  );
}
