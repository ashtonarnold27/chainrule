import type { Tensor } from "../tensor.ts";
import { Tensor as TensorClass } from "../tensor.ts";

/**
 * Something with parameters and a `forward`. Parameters and sub-modules are found by looking at
 * the instance's own properties, so a layer only has to assign them.
 */
export abstract class Module {
  training = true;

  abstract forward(x: Tensor): Tensor;

  /** Direct sub-modules, by property name (and index, inside arrays). */
  *children(): Generator<[string, Module]> {
    for (const [name, value] of Object.entries(this)) {
      if (value instanceof Module) yield [name, value];
      else if (Array.isArray(value)) {
        for (const [i, item] of value.entries()) if (item instanceof Module) yield [`${name}.${i}`, item];
      }
    }
  }

  /** Every trainable tensor, named by its path. One shared between layers is listed once. */
  namedParameters(prefix = "", seen = new Set<Tensor>()): Map<string, Tensor> {
    const found = new Map<string, Tensor>();
    for (const [name, value] of Object.entries(this)) {
      if (value instanceof TensorClass && value.requiresGrad && !value.node && !seen.has(value)) {
        seen.add(value);
        found.set(prefix + name, value);
      }
    }
    for (const [name, child] of this.children()) {
      for (const [path, p] of child.namedParameters(`${prefix}${name}.`, seen)) found.set(path, p);
    }
    return found;
  }

  parameters(): Tensor[] {
    return [...this.namedParameters().values()];
  }

  parameterCount(): number {
    return this.parameters().reduce((n, p) => n + p.size, 0);
  }

  /** Switches behaviour that differs between learning and use, such as dropout. */
  train(on = true): this {
    this.training = on;
    for (const [, child] of this.children()) child.train(on);
    return this;
  }
  eval(): this {
    return this.train(false);
  }

  /** A copy of every parameter, to save or to restore later. */
  state(): Record<string, { shape: number[]; data: Float32Array | Float64Array }> {
    return Object.fromEntries(
      [...this.namedParameters()].map(([name, p]) => [name, { shape: [...p.shape], data: p.data.slice() }]),
    );
  }

  loadState(state: ReturnType<Module["state"]>): this {
    const mine = this.namedParameters();
    for (const [name, p] of mine) {
      const saved = state[name];
      if (!saved) throw new Error(`The saved state has no "${name}".`);
      if (saved.shape.join() !== p.shape.join()) {
        throw new Error(`"${name}" was saved as [${saved.shape.join(", ")}], not [${p.shape.join(", ")}].`);
      }
    }
    // Everything is checked before anything is written, so a bad state changes nothing.
    for (const [name, p] of mine) p.data.set(state[name]!.data);
    return this;
  }
}
