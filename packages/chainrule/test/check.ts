import { expect } from "vitest";
import { grad, type Tensor } from "../src/index.ts";

/** Largest difference between two lists of numbers, relative where they are large. */
export function worstError(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  expect(actual.length).toBe(expected.length);
  let worst = 0;
  for (let i = 0; i < actual.length; i++) {
    const error = Math.abs(actual[i]! - expected[i]!) / Math.max(1, Math.abs(expected[i]!));
    // NaN compares false with everything, so catch it by name.
    worst = Number.isNaN(error) ? Infinity : Math.max(worst, error);
  }
  return worst;
}

/**
 * Compares the gradient with one measured by nudging each input both ways. In 64 bits the two
 * should agree to about nine digits. Do it to the gradient itself and it checks second derivatives.
 */
export function checkGradient(f: (...xs: Tensor[]) => Tensor, inputs: Tensor[], tolerance = 1e-6): void {
  for (const x of inputs) {
    expect(x.dtype).toBe("f64");
    x.track();
  }
  const value = (): number => f(...inputs).sum().item();
  const analytic = grad(f(...inputs).sum(), inputs);
  const step = 1e-5;
  inputs.forEach((x, which) => {
    const measured = x.data.map((original, i) => {
      x.data[i] = original + step;
      const up = value();
      x.data[i] = original - step;
      const down = value();
      x.data[i] = original;
      return (up - down) / (2 * step);
    });
    expect(analytic[which]!.shape).toEqual(x.shape);
    expect(worstError(analytic[which]!.data, measured), `gradient of input ${which}`).toBeLessThan(tolerance);
  });
}
