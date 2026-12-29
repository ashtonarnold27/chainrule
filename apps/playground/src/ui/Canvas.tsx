import { useEffect, useRef, useState, type CSSProperties, type RefObject } from "react";
import { shade, usePalette } from "./palette.ts";

/** The element's size in CSS pixels, kept up to date. */
export function useSize<T extends Element>(): [RefObject<T | null>, { width: number; height: number }] {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry!.contentRect;
      setSize({ width, height });
    });
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);
  return [ref, size];
}

/** Sizes a canvas for the screen's pixels and clears it. Draw in CSS pixels afterwards. */
export function prepare(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const scale = window.devicePixelRatio || 1;
  const [w, h] = [Math.round(width * scale), Math.round(height * scale)];
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const context = canvas.getContext("2d")!;
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, width, height);
  return context;
}

/** A small canvas holding one pixel per value, for scaling up. */
export function paint(
  values: ArrayLike<number>,
  width: number,
  ramp: Uint32Array,
  options: { offset?: number; stride?: number; height?: number; gain?: number } = {},
): HTMLCanvasElement {
  const { offset = 0, stride = 1, height = values.length / width, gain = 1 } = options;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d")!;
  const image = context.createImageData(width, height);
  const pixels = new Uint32Array(image.data.buffer);
  for (let i = 0; i < pixels.length; i++) pixels[i] = shade(ramp, values[offset + i * stride]! * gain);
  context.putImageData(image, 0, 0);
  return canvas;
}

/** A square grid of values as a picture. */
export function Heatmap(props: {
  values: ArrayLike<number>;
  size: number;
  offset?: number;
  stride?: number;
  gain?: number;
  /** For pictures of ink, which have no sign. */
  ink?: boolean;
  label: string;
  className?: string;
  style?: CSSProperties;
}) {
  const { values, size, offset, stride, gain } = props;
  const ref = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();
  const ramp = props.ink ? palette.inkRamp : palette.ramp;
  useEffect(() => {
    const canvas = ref.current!;
    canvas.width = canvas.height = size;
    canvas.getContext("2d")!.drawImage(paint(values, size, ramp, { offset, stride, gain, height: size }), 0, 0);
  }, [values, size, offset, stride, gain, ramp]);
  return <canvas ref={ref} role="img" aria-label={props.label} className={`heatmap ${props.className ?? ""}`} style={props.style} />;
}
