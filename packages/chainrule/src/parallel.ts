import { type Tensor, Tensor as TensorClass } from "./tensor.ts";

/**
 * What every member of a crew can do: judge one shard, a piece of a batch, with its own copy of the
 * model. A loss must be the average over its shard, and depend on nothing but the shard and the weights.
 */
export interface Task<Shard> {
  readonly parameters: readonly Tensor[];
  loss(shard: Shard): Tensor;
}

/** One end of a MessageChannel, in a browser or in Node. */
export type Port = Pick<MessagePort, "postMessage" | "addEventListener" | "start" | "close">;

interface Order<Shard> {
  weights: Float32Array;
  shards: { index: number; shard: Shard }[];
}
type Reply = { index: number; loss: number; gradient: Float32Array<ArrayBuffer> }[] | { error: string };

function gather(tensors: readonly (Tensor | null)[], sizes: readonly Tensor[]): Float32Array<ArrayBuffer> {
  const out = new Float32Array(sizes.reduce((n, p) => n + p.size, 0));
  let at = 0;
  tensors.forEach((t, i) => {
    if (t) out.set(t.data, at);
    at += sizes[i]!.size;
  });
  return out;
}

function judge<Shard>(task: Task<Shard>, shard: Shard): { loss: number; gradient: Float32Array<ArrayBuffer> } {
  const { parameters } = task;
  for (const p of parameters) p.grad = null;
  const loss = task.loss(shard);
  loss.backward();
  return { loss: loss.item(), gradient: gather(parameters.map((p) => p.grad), parameters) };
}

/** Works for the crew at the other end of `port`: takes weights and shards, returns gradients. */
export function serve<Shard>(task: Task<Shard>, port: Port): void {
  port.addEventListener("message", ({ data }: MessageEvent<Order<Shard>>) => {
    let reply: Reply;
    try {
      let at = 0;
      for (const p of task.parameters) p.data.set(data.weights.subarray(at, (at += p.size)));
      reply = data.shards.map(({ index, shard }) => ({ index, ...judge(task, shard) }));
    } catch (error) {
      reply = { error: error instanceof Error ? error.message : String(error) };
    }
    // The gradients are handed over, not copied.
    port.postMessage(reply, "error" in reply ? [] : reply.map((r) => r.gradient.buffer));
  });
  port.start();
}

/**
 * Splits the work of a training step between processor cores ("data parallelism"). Each helper gets
 * the current weights and some shards of the batch. The average of their gradients is the gradient of
 * the whole batch, so the optimizer cannot tell the difference.
 *
 * Results do not depend on the number of helpers, down to the last bit, as long as the batch is always
 * cut into the same shards: each shard is judged alone and they are added up in their own order.
 */
export class Crew<Shard> {
  readonly #task: Task<Shard>;
  readonly #ports: readonly Port[];
  #waiting: { resolve(reply: Reply): void }[] = [];

  constructor(task: Task<Shard>, ports: readonly Port[] = []) {
    this.#task = task;
    this.#ports = ports;
    ports.forEach((port, i) => {
      port.addEventListener("message", ({ data }: MessageEvent<Reply>) => this.#waiting[i]?.resolve(data));
      port.start();
    });
  }

  /** Leaves in every parameter's `grad` the gradient of the average loss over all shards, and returns that loss. */
  async gradients(shards: readonly Shard[]): Promise<number> {
    const { parameters } = this.#task;
    if (shards.length === 0) throw new RangeError("There are no shards to share out.");
    if (this.#waiting.length > 0) throw new Error("The crew is still busy with the last batch.");
    const lanes: Order<Shard>["shards"][] = Array.from({ length: this.#ports.length + 1 }, () => []);
    shards.forEach((shard, index) => lanes[index % lanes.length]!.push({ index, shard }));
    // Helpers come first: this thread has the optimizer to run as well.
    const mine = lanes.pop()!;
    const weights = gather(parameters, parameters);
    const replies = lanes.map((lane, i) =>
      new Promise<Reply>((resolve) => {
        this.#waiting[i] = { resolve };
        if (lane.length === 0) resolve([]);
        else this.#ports[i]!.postMessage({ weights, shards: lane } satisfies Order<Shard>);
      }));
    const results: { loss: number; gradient: Float32Array }[] = [];
    try {
      for (const { index, shard } of mine) results[index] = judge(this.#task, shard);
      for (const reply of await Promise.all(replies)) {
        if ("error" in reply) throw new Error(reply.error);
        for (const { index, ...result } of reply) results[index] = result;
      }
    } finally {
      this.#waiting = [];
    }
    const total = new Float32Array(weights.length);
    let loss = 0;
    for (const result of results) {
      loss += result.loss / shards.length;
      for (let i = 0; i < total.length; i++) total[i] = total[i]! + result.gradient[i]! / shards.length;
    }
    let at = 0;
    for (const p of parameters) p.grad = new TensorClass(total.slice(at, (at += p.size)), p.shape);
    return loss;
  }

  close(): void {
    for (const port of this.#ports) port.close();
  }
}
