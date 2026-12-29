/** Points of one or more curves over training steps, thinned as they pile up. */
export class History {
  steps: number[] = [];
  readonly series: Record<string, number[]> = {};
  readonly #limit: number;
  #stride = 1;

  constructor(names: readonly string[], limit = 400) {
    for (const name of names) this.series[name] = [];
    this.#limit = limit;
  }

  /** Whether this step is one worth measuring. */
  wants(step: number): boolean {
    return step % this.#stride === 0;
  }

  add(step: number, values: Record<string, number>): void {
    if (!this.wants(step)) return;
    this.steps.push(step);
    for (const [name, list] of Object.entries(this.series)) list.push(values[name] ?? NaN);
    if (this.steps.length < this.#limit) return;
    // Full: keep every second point and measure half as often from here on.
    this.#stride *= 2;
    const keep = this.steps.map((s) => s % this.#stride === 0);
    this.steps = this.steps.filter((_, i) => keep[i]);
    for (const name of Object.keys(this.series)) {
      this.series[name] = this.series[name]!.filter((_, i) => keep[i]);
    }
  }

  restore({ steps, series }: HistoryView): void {
    this.steps = steps;
    // JSON has no NaN and writes null.
    for (const name of Object.keys(this.series)) this.series[name] = (series[name] ?? []).map((v) => v ?? NaN);
  }

  view(): HistoryView {
    return { steps: this.steps, series: this.series };
  }
}

export interface HistoryView {
  steps: number[];
  series: Record<string, number[]>;
}
