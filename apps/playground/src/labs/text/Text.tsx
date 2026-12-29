import { useEffect, useMemo, useState } from "react";
import { useLab } from "../../engine/useLab.ts";
import { Heatmap } from "../../ui/Canvas.tsx";
import { Slider, Transport } from "../../ui/Controls.tsx";
import { count, number, percent } from "../../ui/format.ts";
import { LineChart } from "../../ui/LineChart.tsx";
import { shadeCss, usePalette } from "../../ui/palette.ts";
import { CONTEXT, type TextCommand, type TextConfig, type TextFrame } from "./session.ts";

const LIMIT = 4000;
const PROMPT = "To be, or not to be, that is the question";
const SHORTEST = 2000;

export default function Text() {
  const [shakespeare, setShakespeare] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const [own, setOwn] = useState("");
  const [draft, setDraft] = useState("");
  const [prompt, setPrompt] = useState(PROMPT);
  const [temperature, setTemperature] = useState(0.7);

  useEffect(() => {
    fetch(new URL("data/shakespeare.txt", document.baseURI))
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(String(r.status)))))
      .then(setShakespeare, () => setFailed(true));
  }, []);
  const text = own || shakespeare;
  const config = useMemo<TextConfig | null>(() => (text ? { text, seed: 1 } : null), [text]);
  const lab = useLab<TextFrame, TextCommand, TextConfig>("text", config);
  const { frame, tell } = lab;
  const ready = frame !== null;
  // A new network has not heard about these yet.
  useEffect(() => {
    tell({ prompt });
    tell({ temperature });
  }, [ready, config, prompt, temperature, tell]);
  const brief = (): void => {
    tell({ prompt });
    tell({ temperature });
  };

  return (
    <div className="lab">
      <div className="intro">
        <h1>A tiny GPT learns to write, one character at a time</h1>
        <p>
          It starts knowing nothing, not even that words exist. First it finds the common letters, then spaces,
          then words, then who is speaking. It is the same design as the large models, about a million times smaller.
        </p>
      </div>

      <div className="bar">
        <Transport
          lab={{ ...lab, reset: () => { lab.reset(); brief(); } }} limit={LIMIT}
          onSkip={own ? undefined : () => void lab.skip().then(brief)}
        />
        {failed && !own && <p role="alert">The training text could not be loaded. Paste your own below, or reload the page.</p>}
      </div>

      <section className="stage writing" aria-label="What it writes">
        <div>
          <p className="caption">Writing now, {count(lab.steps)} steps in</p>
          <p className="manuscript">
            {frame?.writing.text}
            <i aria-hidden="true" />
          </p>
          <button type="button" disabled={!ready || lab.running} onClick={() => tell({ again: true })}>Write something else</button>
        </div>
        <ol aria-label="Earlier attempts, oldest first" tabIndex={0}>
          {frame?.earlier.toReversed().map((e) => (
            <li key={`${e.from}-${e.text.slice(0, 12)}`}>
              <span>{e.from === e.to ? `Step ${count(e.from)}` : `Steps ${count(e.from)}–${count(e.to)}`}</span>
              <p>{e.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <Attention frame={frame} prompt={prompt} onPrompt={setPrompt} />

      <div className="below">
        <section className="settings" aria-label="Settings">
          <Slider label="Daring" value={temperature} min={0.1} max={1.5} step={0.1} show={number(temperature, 1)} onChange={setTemperature} />
          <p className="note">Low, it always takes the likeliest letter and repeats itself. High, it gambles.</p>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setOwn(draft);
            }}
          >
            <label htmlFor="own-text">Teach it something else</label>
            <textarea
              id="own-text" rows={5} value={draft} onChange={(e) => setDraft(e.target.value)}
              placeholder="Paste a long text: song lyrics, code, your own essays. It never leaves this page."
            />
            <div className="row">
              <button type="submit" disabled={draft.length < SHORTEST}>Learn this</button>
              {own && <button type="button" onClick={() => setOwn("")}>Back to Shakespeare</button>}
              {draft.length > 0 && draft.length < SHORTEST && <span className="note">{count(SHORTEST - draft.length)} more characters needed</span>}
            </div>
          </form>
        </section>
        <section className="results" aria-label="Results">
          <dl className="figures">
            <div><dt>Weights to learn</dt><dd>{frame ? count(frame.parameters) : "–"}</dd></div>
            <div><dt>Looks back over</dt><dd>{CONTEXT} characters</dd></div>
          </dl>
          <LineChart
            title="Surprise at the next character"
            steps={frame?.history.steps ?? []}
            lines={[
              { label: "Learned", values: frame?.history.series.train ?? [] },
              { label: "Unseen", values: frame?.history.series.test ?? [], main: true },
            ]}
            references={frame ? [
              { label: "Blind guess", value: frame.uniform },
              { label: "By frequency", value: frame.frequency },
            ] : []}
          />
        </section>
      </div>
    </div>
  );
}

function Attention({ frame, prompt, onPrompt }: { frame: TextFrame | null; prompt: string; onPrompt(p: string): void }) {
  const [head, setHead] = useState({ layer: 0, head: 0 });
  const [at, setAt] = useState<number | null>(null);
  const { ramp } = usePalette();
  const shown = frame?.prompt ?? "";
  const length = shown.length;
  const position = Math.min(at ?? length - 1, length - 1);
  const weights = frame?.attention[head.layer]?.[head.head];
  const row = weights && position >= 0 ? weights.subarray(position * length, (position + 1) * length) : null;
  const top = row ? Math.max(...row) : 1;
  const visible = (c: string): string => (c === " " ? "space" : c === "\n" ? "new line" : c);

  return (
    <section className="stage attention" aria-label="Attention">
      <div>
        <label className="caption" htmlFor="prompt">Look inside: which earlier letters does it use?</label>
        <input id="prompt" value={prompt} maxLength={CONTEXT} onChange={(e) => onPrompt(e.target.value)} autoComplete="off" spellCheck={false} />
        <div className="letters" onPointerLeave={() => setAt(null)}>
          {[...shown].map((c, i) => (
            <button
              // oxlint-disable-next-line react/no-array-index-key -- letters are told apart by position
              key={i} type="button" aria-label={`Position ${i + 1}, ${visible(c)}`}
              className={i === position ? "here" : i > position ? "later" : ""}
              style={{ background: row && i <= position ? shadeCss(ramp, (row[i]! / top) * 0.75) : undefined }}
              onPointerEnter={() => setAt(i)} onFocus={() => setAt(i)}
            >
              {c === " " ? "\u00A0" : c}
            </button>
          ))}
        </div>
        {frame && position >= 0 && (
          <div className="next">
            <p>After “{shown.slice(Math.max(0, position - 11), position + 1)}” it expects</p>
            <ol>
              {frame.next[position]?.map(({ char, probability }) => (
                <li key={char}><b>{visible(char)}</b><span><i style={{ width: `${probability * 100}%` }} /></span><em>{percent(probability)}</em></li>
              ))}
            </ol>
          </div>
        )}
      </div>
      <div className="heads" role="group" aria-label="Attention heads">
        {frame?.attention.map((heads, layer) => (
          // oxlint-disable-next-line react/no-array-index-key -- a layer is its position
          <div key={layer}>
            <p>Layer {layer + 1}</p>
            {heads.map((values, h) => (
              <button
                // oxlint-disable-next-line react/no-array-index-key -- a head is its position
                key={h} type="button" aria-pressed={head.layer === layer && head.head === h}
                aria-label={`Layer ${layer + 1}, head ${h + 1}`} onClick={() => setHead({ layer, head: h })}
              >
                <Heatmap values={values} size={length} gain={2} label={`Attention of head ${h + 1}`} />
              </button>
            ))}
          </div>
        ))}
      </div>
    </section>
  );
}
