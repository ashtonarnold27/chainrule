import { useEffect, useRef } from "react";
import { paint, prepare, useSize } from "../../ui/Canvas.tsx";
import { usePalette } from "../../ui/palette.ts";
import { TILE, type ShapesFrame } from "./session.ts";

export interface Spot {
  layer: number;
  neuron: number;
}

const HEAD = 40;

/** What each input "neuron" says: the coordinate itself. */
const inputs = [0, 1].map((axis) =>
  Float32Array.from({ length: TILE * TILE }, (_, i) =>
    axis === 0 ? (((i % TILE) + 0.5) / TILE) * 2 - 1 : 1 - ((Math.floor(i / TILE) + 0.5) / TILE) * 2),
);

export function Network(props: {
  hidden: number[];
  frame: ShapesFrame | null;
  spot: Spot | null;
  onSpot(spot: Spot | null): void;
  onNeurons(layer: number, count: number): void;
  most: number;
}) {
  const { hidden, frame, spot } = props;
  const [box, { width, height }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();

  const columns = [2, ...hidden];
  const room = height - HEAD;
  const tile = Math.max(18, Math.min(48, room / props.most - 8, (width / columns.length) * 0.5));
  const gap = (width - tile - 34) / columns.length;
  const place = (column: number, row: number): [number, number] => [
    2 + column * gap,
    HEAD + room / 2 + (row - (columns[column]! - 1) / 2) * Math.min(tile + 10, room / columns[column]!) - tile / 2,
  ];

  useEffect(() => {
    if (width === 0 || !frame) return;
    // A frame of the previous network can arrive just after its shape was changed.
    if (frame.neurons.length !== hidden.length || frame.neurons.some((n, i) => n.length !== hidden[i])) return;
    const g = prepare(canvas.current!, width, height);
    frame.weights.forEach(({ from, to, values }, layer) => {
      const last = layer === hidden.length;
      const top = values.reduce((m, v) => Math.max(m, Math.abs(v)), 1);
      for (let a = 0; a < from; a++) {
        for (let b = 0; b < to; b++) {
          const w = values[a * to + b]!;
          const near = !spot || (spot.layer === layer && spot.neuron === b) || (spot.layer === layer - 1 && spot.neuron === a);
          const [x0, y0] = place(layer, a);
          const [x1, y1] = last ? [width, HEAD + room / 2 - tile / 2 + (a - (from - 1) / 2) * 3] : place(layer + 1, b);
          const [sx, sy, ex, ey] = [x0 + tile, y0 + tile / 2, x1, y1 + tile / 2];
          const bend = (ex - sx) * 0.45;
          g.globalAlpha = (near ? 0.9 : 0.12) * Math.min(1, 0.15 + Math.abs(w) / top);
          g.strokeStyle = w > 0 ? palette.pos : palette.neg;
          g.lineWidth = 0.4 + 3.6 * (Math.abs(w) / top);
          g.beginPath();
          g.moveTo(sx, sy);
          g.bezierCurveTo(sx + bend, sy, ex - bend, ey, ex, ey);
          g.stroke();
        }
      }
    });
    g.globalAlpha = 1;
    [inputs, ...frame.neurons].forEach((neurons, column) =>
      neurons.forEach((values, row) => {
        const [x, y] = place(column, row);
        g.save();
        g.beginPath();
        g.roundRect(x, y, tile, tile, 6);
        g.fillStyle = palette.surface;
        g.fill();
        g.clip();
        g.drawImage(paint(values, TILE, palette.ramp, { gain: 0.9 }), x, y, tile, tile);
        g.restore();
        const chosen = spot?.layer === column - 1 && spot.neuron === row;
        g.strokeStyle = chosen ? palette.ink : palette.line;
        g.lineWidth = chosen ? 2 : 1;
        g.beginPath();
        g.roundRect(x, y, tile, tile, 6);
        g.stroke();
      }),
    );
  });

  return (
    <div className="network" ref={box}>
      <canvas ref={canvas} aria-hidden="true" />
      {width > 0 && (
        <>
          <p className="column" style={{ left: 0, width: tile + 8 }}>Input</p>
          {hidden.map((count, layer) => (
            // oxlint-disable-next-line react/no-array-index-key -- a layer is its position
            <div key={layer} className="column" style={{ left: place(layer + 1, 0)[0] + tile / 2 - 43 }}>
              <button type="button" aria-label={`Fewer neurons in layer ${layer + 1}`} disabled={count <= 1} onClick={() => props.onNeurons(layer, count - 1)}>−</button>
              <output aria-label={`Neurons in layer ${layer + 1}`}>{count}</output>
              <button type="button" aria-label={`More neurons in layer ${layer + 1}`} disabled={count >= props.most} onClick={() => props.onNeurons(layer, count + 1)}>+</button>
            </div>
          ))}
          {hidden.flatMap((count, layer) =>
            Array.from({ length: count }, (_, neuron) => {
              const [left, top] = place(layer + 1, neuron);
              const show = (): void => props.onSpot({ layer, neuron });
              return (
                <button
                  // oxlint-disable-next-line react/no-array-index-key -- a neuron is its position
                  key={`${layer}-${neuron}`} type="button" className="neuron"
                  aria-label={`Layer ${layer + 1}, neuron ${neuron + 1}`}
                  style={{ left, top, width: tile, height: tile }}
                  onPointerEnter={show} onFocus={show} onClick={show}
                  onPointerLeave={() => props.onSpot(null)} onBlur={() => props.onSpot(null)}
                />
              );
            }),
          )}
        </>
      )}
    </div>
  );
}
