// Should a flow model predict the picture or the direction? See docs/experiments.md.
import { Adam, FlowModel, noGrad, Random, Tensor, warmupCosine, WeightAverage } from "../packages/chainrule/src/index.ts";
import { digits } from "./digits.ts";
import { round, study } from "./pool.ts";

const [AREA, BATCH, STEPS, MADE] = [196, 128, 1000, 200];

/**
 * The same network and the same loss, but its output now means the direction from noise to picture.
 * Everything else expects a picture, so the direction is walked to its end here.
 */
class DirectionModel extends FlowModel {
  override predict(x: Tensor, times: ArrayLike<number>, labels: ArrayLike<number>): Tensor {
    const left = new Tensor(Float32Array.from(times, (t) => 1 - t), [times.length, 1]);
    return x.add(super.predict(x, times, labels).mul(left));
  }
}

const configs = [32, 64, 128, 256].flatMap((width) =>
  (["picture", "direction"] as const).flatMap((target) => [1, 2, 3].map((seed) => ({ width, target, seed }))));

await study(import.meta.url, configs, ({ width, target, seed }) => {
  const { pictures, labels, train, test } = digits();
  const rng = new Random(seed);
  const Model = target === "picture" ? FlowModel : DirectionModel;
  const model = new Model({ size: AREA, classes: 10, width, blocks: 3 }, rng);
  const optimizer = new Adam(model.parameters(), { lr: 0 });
  const average = new WeightAverage(optimizer.parameters, 0.995);
  for (let step = 0; step < STEPS; step++) {
    const examples = new Float32Array(BATCH * AREA);
    const asked = Array.from({ length: BATCH }, (_, i) => {
      const pick = rng.int(train);
      examples.set(pictures.subarray(pick * AREA, (pick + 1) * AREA), i * AREA);
      return labels[pick]!;
    });
    optimizer.lr = warmupCosine(step, 3e-3, 50, STEPS, 3e-4);
    optimizer.zeroGrad();
    model.loss(new Tensor(examples, [BATCH, AREA]), asked, rng).backward();
    optimizer.step();
    average.update();
  }
  return average.use(() => {
    // The same unseen digits, noise and times for every model.
    const unseen = new Tensor(pictures.slice(train * AREA), [test, AREA]);
    const loss = noGrad(() => model.loss(unseen, labels.slice(train), new Random(99))).item();
    const wanted = Array.from({ length: MADE }, (_, i) => i % 10);
    const made = [...model.sample(new Random(98).normalTensor([MADE, AREA]), wanted, { steps: 16, guidance: 2 })].at(-1)!.data;
    let recognised = 0;
    for (let i = 0; i < MADE; i++) {
      let [best, least] = [0, Infinity];
      for (let p = 0; p < train; p++) {
        let distance = 0;
        for (let j = 0; j < AREA; j++) distance += (made[i * AREA + j]! - pictures[p * AREA + j]!) ** 2;
        if (distance < least) [best, least] = [p, distance];
      }
      recognised += Number(labels[best] === wanted[i]);
    }
    return { parameters: model.parameterCount(), loss: round(loss), recognised: round(recognised / MADE) };
  });
});
