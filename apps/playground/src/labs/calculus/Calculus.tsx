import { useEffect, useMemo, useState } from "react";
import { linked, useLink } from "../../engine/link.ts";
import { Slider } from "../../ui/Controls.tsx";
import { compact, number } from "../../ui/format.ts";
import { FormulaError, FUNCTIONS, parse, variables } from "./expression.ts";
import { diagram, type Diagram } from "./graph.ts";

const EXAMPLES: { title: string; formula: string; at: Record<string, number> }[] = [
  { title: "One neuron", formula: "tanh(w*x + b)", at: { w: 0.8, x: 1.5, b: -0.5 } },
  { title: "Used twice", formula: "sin(x*y) + x^2", at: { x: 1.2, y: 0.8 } },
  { title: "Sigmoid by hand", formula: "1 / (1 + exp(-x))", at: { x: 0.5 } },
  { title: "Squared error", formula: "(w*x - t)^2", at: { w: 0.6, x: 2, t: 2 } },
  { title: "Bell curve", formula: "exp(-(x^2 + y^2))", at: { x: 0.6, y: -0.4 } },
];
const [CW, RH, R] = [138, 112, 27];

export default function Calculus() {
  const [formula, setFormula] = useState(() => linked().get("f") ?? EXAMPLES[0]!.formula);
  const [at, setAt] = useState<Record<string, number>>(EXAMPLES[0]!.at);
  useLink("calculus", formula === EXAMPLES[0]!.formula ? "" : new URLSearchParams({ f: formula }).toString());
  /** How many vertices the backward pass has reached. */
  const [done, setDone] = useState(1);
  const [playing, setPlaying] = useState(true);

  const parsed = useMemo(() => {
    try {
      return { expression: parse(formula), problem: null };
    } catch (error) {
      if (error instanceof FormulaError) return { expression: null, problem: error.message };
      throw error;
    }
  }, [formula]);
  const picture = useMemo(() => parsed.expression && diagram(parsed.expression, at), [parsed, at]);
  const total = picture?.order.length ?? 0;
  const reached = Math.min(done, total);

  useEffect(() => {
    if (!playing || reached >= total) return;
    const timer = setTimeout(() => setDone(reached + 1), 900);
    return () => clearTimeout(timer);
  }, [playing, reached, total]);
  const replay = (): void => {
    setDone(1);
    setPlaying(true);
  };
  const names = parsed.expression ? variables(parsed.expression) : [];

  return (
    <div className="lab">
      <div className="intro">
        <h1>The chain rule, one step at a time</h1>
        <p>
          Type any formula. Values are computed from left to right. Then the question “how much does the result
          depend on this?” travels back from right to left, multiplied by one local slope at every step. All
          training is this.
        </p>
      </div>
      <div className="bar formula">
        <label htmlFor="formula">f =</label>
        <input
          id="formula" value={formula} spellCheck={false} autoComplete="off" aria-invalid={parsed.problem !== null}
          aria-describedby="formula-help" onChange={(e) => { setFormula(e.target.value); replay(); }}
        />
        <div className="examples" role="group" aria-label="Examples">
          {EXAMPLES.map((x) => (
            <button key={x.title} type="button" aria-pressed={formula === x.formula} onClick={() => { setFormula(x.formula); setAt(x.at); replay(); }}>
              {x.title}
            </button>
          ))}
        </div>
        <p id="formula-help" role={parsed.problem ? "alert" : undefined} className="note">
          {parsed.problem ?? `Use + − * / ^ and ${FUNCTIONS.join(", ")}.`}
        </p>
      </div>

      <section className="stage calculus" aria-label="The graph">
        <div className="scroll">{picture && <Graph picture={picture} reached={reached} />}</div>
        <div className="walk">
          <div className="transport">
            <button type="button" className="primary" disabled={!picture || reached >= total} onClick={() => { setPlaying(false); setDone(reached + 1); }}>Next step back</button>
            <button type="button" disabled={!picture || reached >= total} onClick={() => setPlaying(!playing)}>{playing && reached < total ? "Pause" : "Play"}</button>
            <button type="button" disabled={!picture} onClick={replay}>From the start</button>
          </div>
          {picture && reached > 0 && <Explanation picture={picture} reached={reached} />}
        </div>
      </section>

      <div className="below">
        <section className="settings" aria-label="Variables">
          {names.map((n) => (
            <Slider key={n} label={<var>{n}</var>} value={at[n] ?? 1} min={-3} max={3} step={0.1} show={number(at[n] ?? 1, 1)} onChange={(v) => setAt({ ...at, [n]: v })} />
          ))}
          {names.length === 0 && picture && <p className="note">There is no variable in this formula, so nothing to differentiate.</p>}
        </section>
        {picture && names.length > 0 && (
          <section className="derivatives" aria-label="Derivatives">
            <table>
              <caption>First and second derivatives at this point</caption>
              <thead>
                <tr><th scope="col">With respect to</th><th scope="col">Slope</th>{names.map((n) => <th key={n} scope="col">then <var>{n}</var></th>)}</tr>
              </thead>
              <tbody>
                {names.map((n, i) => (
                  <tr key={n}><th scope="row"><var>{n}</var></th><td>{number(picture.first[i]!, 4)}</td>{names.map((m, j) => <td key={m}>{number(picture.second[i]?.[j] ?? NaN, 4)}</td>)}</tr>
                ))}
              </tbody>
            </table>
            <p className="note">
              The second derivatives come from running the same backward walk on the backward walk. The table is
              the same mirrored across its diagonal, as calculus promises.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}

function Graph({ picture, reached }: { picture: Diagram; reached: number }) {
  const { vertices, edges, order } = picture;
  const [width, height] = [picture.columns * CW + 20, (picture.rows - 1) * RH + 130];
  const x = (id: number): number => 10 + CW / 2 + vertices[id]!.column * CW;
  const y = (id: number): number => 56 + vertices[id]!.row * RH;
  const lit = new Set(order.slice(0, reached));
  const now = order[reached - 1];
  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width: width * 1.35, minWidth: Math.min(width, 520) }} role="img" aria-label="Every operation in the formula, with its value and its gradient">
      {edges.map((e, i) => {
        // An edge has carried its share back once the vertex it leads to is finished.
        const used = lit.has(e.to) && lit.has(e.from);
        const twins = edges.filter((o) => o.from === e.from && o.to === e.to);
        const bow = twins.length > 1 ? (twins.indexOf(e) - 0.5) * 34 : 0;
        const [x0, y0, x1, y1] = [x(e.from) + R, y(e.from), x(e.to) - R, y(e.to)];
        const [mx, my] = [(x0 + x1) / 2, (y0 + y1) / 2 + bow];
        return (
          // oxlint-disable-next-line react/no-array-index-key -- x*x has two edges with the same ends
          <g key={i} className={`edge ${used ? "lit" : ""} ${used && e.from === now ? "now" : ""}`}>
            <path d={`M${x0} ${y0}Q${mx} ${my + bow} ${x1} ${y1}`} />
            {used && <text x={mx} y={my + 5}>×{number(e.slope)}</text>}
          </g>
        );
      })}
      {vertices.map((v) => {
        const known = lit.has(v.id);
        const sign = known && v.gradient !== 0 ? (v.gradient > 0 ? "pos" : "neg") : "";
        const constant = v.label === "constant";
        return (
          <g key={v.id} transform={`translate(${x(v.id)} ${y(v.id)})`} className={`vertex ${sign} ${v.id === now ? "now" : ""} ${constant ? "constant" : ""}`}>
            <circle r={R} />
            <text className={/^[a-z]\w{0,1}$/i.test(v.label) ? "name" : "op"} dy="0.35em">{constant ? compact(v.value) : v.label}</text>
            {!constant && <text className="value" y={-R - 8}>{number(v.value)}</text>}
            {known && <text className="gradient" y={R + 18}>{number(v.gradient)}</text>}
          </g>
        );
      })}
    </svg>
  );
}

/** Says in words what the last step did. */
function Explanation({ picture, reached }: { picture: Diagram; reached: number }) {
  const { vertices, edges, order } = picture;
  const id = order[reached - 1]!;
  const vertex = vertices[id]!;
  if (reached === 1) {
    return <p className="explain">Start at the result. It changes exactly as much as itself, so its gradient is <b>1</b>.</p>;
  }
  const paths = edges.filter((e) => e.from === id);
  return (
    <p className="explain">
      {paths.length > 1 && <>This value is used {paths.length} times, so its effects add up. </>}
      Gradient of <var>{vertex.label}</var> ={" "}
      {paths.map((e, i) => (
        // oxlint-disable-next-line react/no-array-index-key -- x*x has two edges with the same ends
        <span key={i}>{i > 0 && " + "}{number(vertices[e.to]!.gradient)} × {number(e.slope)}</span>
      ))}{" "}
      = <b>{number(vertex.gradient)}</b>
      {reached === order.length && ". Every variable now knows which way to move."}
    </p>
  );
}
