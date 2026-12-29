import { useEffect, useRef, useState, type PointerEvent } from "react";
import { usePalette } from "../../ui/palette.ts";
import { Heatmap } from "../../ui/Canvas.tsx";
import { centre } from "./data.ts";

const SIDE = 224;

/** Shows a 28 x 28 picture, and replaces it with whatever is drawn on top. */
export function DrawPad(props: { picture: Float32Array; evidence: Float32Array | null; onDraw(picture: Float32Array): void }) {
  const sketch = useRef<HTMLCanvasElement>(null);
  /** Where the pen last was, or null while it is up. */
  const last = useRef<[number, number] | null>(null);
  const [drawing, setDrawing] = useState(false);
  const { ink } = usePalette();
  const { picture, onDraw } = props;

  // A picture from elsewhere replaces the drawing. The pad's own pictures come back late, when the
  // pen may have moved on, so all of them have to be told apart, not only the last.
  const own = useRef(new WeakSet<Float32Array>());
  useEffect(() => {
    if (own.current.has(picture)) return;
    sketch.current!.getContext("2d")!.clearRect(0, 0, SIDE, SIDE);
  }, [picture]);

  const draw = (e: PointerEvent<HTMLCanvasElement>): void => {
    if (e.type === "pointerdown") {
      e.currentTarget.setPointerCapture(e.pointerId);
      last.current = null;
      setDrawing(true);
    } else if (!last.current) return;
    const r = e.currentTarget.getBoundingClientRect();
    const [x, y] = [((e.clientX - r.left) / r.width) * SIDE, ((e.clientY - r.top) / r.height) * SIDE];
    const g = e.currentTarget.getContext("2d", { willReadFrequently: true })!;
    g.strokeStyle = ink;
    g.lineWidth = 19;
    g.lineCap = g.lineJoin = "round";
    g.beginPath();
    g.moveTo(...(last.current ?? [x, y]));
    // Safari paints nothing for a line without length, and a tap should leave a dot.
    g.lineTo(x + 0.01, y);
    g.stroke();
    last.current = [x, y];
    const { data } = g.getImageData(0, 0, SIDE, SIDE);
    const drawn = centre(Float32Array.from({ length: SIDE * SIDE }, (_, i) => data[i * 4 + 3]! / 255), SIDE);
    own.current.add(drawn);
    onDraw(drawn);
  };
  const lift = (): void => {
    last.current = null;
    setDrawing(false);
  };

  return (
    <div className={`pad ${drawing ? "drawing" : ""}`}>
      {/* While drawing, the strokes stay where they are put. On release, they give way to the centred
          and shrunk picture that the network gets. */}
      <Heatmap values={props.evidence ?? picture} size={28} ink={!props.evidence} label="What the network is looking at" />
      <canvas
        ref={sketch} width={SIDE} height={SIDE}
        aria-label="Draw a digit here" role="img"
        onPointerDown={draw} onPointerMove={draw} onPointerUp={(e) => { draw(e); lift(); }} onPointerCancel={lift}
      />
    </div>
  );
}
