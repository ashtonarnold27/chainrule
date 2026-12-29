import { useEffect, useRef, useState, type PointerEvent } from "react";
import { paint, prepare, useSize } from "../../ui/Canvas.tsx";
import { usePalette } from "../../ui/palette.ts";
import type { Points } from "./datasets.ts";

/** The square, coloured by the network's answer, with the points on top. */
export function Field(props: {
  values: Float32Array | null;
  train: Points;
  test: Points | null;
  onAdd?(x: number, y: number, label: 0 | 1): void;
}) {
  const { values, train, test, onAdd } = props;
  const [box, { width }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();
  const [label, setLabel] = useState<0 | 1>(1);
  const last = useRef<[number, number] | null>(null);

  useEffect(() => {
    if (width === 0) return;
    const g = prepare(canvas.current!, width, width);
    if (values) {
      g.imageSmoothingQuality = "high";
      // Lighter than the points, so that a point on the wrong side stands out.
      g.drawImage(paint(values, Math.sqrt(values.length), palette.ramp, { gain: 0.62 }), 0, 0, width, width);
      g.strokeStyle = palette.ink;
      g.lineWidth = 1.5;
      g.stroke(boundary(values, width));
    }
    const dots = ({ xy, label }: Points, hollow: boolean): void => {
      for (let i = 0; i < label.length; i++) {
        g.beginPath();
        g.arc(((xy[2 * i]! + 1) / 2) * width, ((1 - xy[2 * i + 1]!) / 2) * width, hollow ? 3 : 3.6, 0, 2 * Math.PI);
        const color = label[i] ? palette.pos : palette.neg;
        g.fillStyle = hollow ? palette.surface : color;
        g.strokeStyle = hollow ? color : palette.surface;
        g.lineWidth = hollow ? 1.8 : 1.2;
        g.fill();
        g.stroke();
      }
    };
    dots(train, false);
    if (test) dots(test, true);
  }, [values, train, test, width, palette]);

  const draw = (e: PointerEvent): void => {
    if (!onAdd || e.buttons === 0) return;
    const r = e.currentTarget.getBoundingClientRect();
    const [x, y] = [((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2];
    if (Math.max(Math.abs(x), Math.abs(y)) > 1) return;
    // Dragging leaves a trail with some air in it, not hundreds of points.
    if (e.type === "pointermove" && last.current && Math.hypot(x - last.current[0], y - last.current[1]) < 0.09) return;
    last.current = [x, y];
    onAdd(x, y, label);
  };

  return (
    <>
      <div ref={box} className={`field ${onAdd ? "drawable" : ""}`} onPointerDown={draw} onPointerMove={draw}>
        <canvas ref={canvas} role="img" aria-label="The square, divided between the two classes" />
      </div>
      {onAdd && (
        <div className="brushes">
          <span>Click or drag to add</span>
          {([1, 0] as const).map((c) => (
            <button key={c} type="button" aria-pressed={label === c} onClick={() => setLabel(c)}>
              <i className={c ? "pos" : "neg"} /> {c ? "Warm" : "Cool"} points
            </button>
          ))}
        </div>
      )}
    </>
  );
}

/** Where the values cross zero, by marching squares: each cell of four samples holds one or two segments. */
function boundary(values: Float32Array, size: number): Path2D {
  const n = Math.sqrt(values.length);
  const path = new Path2D();
  const scale = size / n;
  for (let row = 0; row < n - 1; row++) {
    for (let col = 0; col < n - 1; col++) {
      const i = row * n + col;
      const corners = [values[i]!, values[i + 1]!, values[i + n + 1]!, values[i + n]!];
      const crossings: [number, number][] = [];
      for (let side = 0; side < 4; side++) {
        const [a, b] = [corners[side]!, corners[(side + 1) % 4]!];
        if (a > 0 === b > 0) continue;
        const t = a / (a - b);
        crossings.push(side === 0 ? [t, 0] : side === 1 ? [1, t] : side === 2 ? [1 - t, 1] : [0, 1 - t]);
      }
      for (let k = 0; k + 1 < crossings.length; k += 2) {
        path.moveTo((col + 0.5 + crossings[k]![0]) * scale, (row + 0.5 + crossings[k]![1]) * scale);
        path.lineTo((col + 0.5 + crossings[k + 1]![0]) * scale, (row + 0.5 + crossings[k + 1]![1]) * scale);
      }
    }
  }
  return path;
}
