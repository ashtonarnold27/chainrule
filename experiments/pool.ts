import { fork } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { fileURLToPath } from "node:url";

/**
 * Runs `work` for every configuration, each in its own process, as many at once as there are
 * processor cores, and saves all results as experiments/results/<name>.json. Call it once per file.
 */
export async function study<Config, Result>(
  url: string,
  configs: readonly Config[],
  work: (config: Config) => Result | Promise<Result>,
): Promise<void> {
  if (process.send) {
    process.once("message", async (config: Config) => {
      const result = await work(config);
      process.send!(result, undefined, undefined, () => process.exit());
    });
    return;
  }
  const file = fileURLToPath(url);
  const results: (Config & Result)[] = [];
  let next = 0;
  const lane = async (): Promise<void> => {
    while (next < configs.length) {
      const index = next++;
      const config = configs[index]!;
      const result = await new Promise<Result>((resolve, reject) => {
        const child = fork(file);
        child.once("message", (message) => resolve(message as Result));
        child.once("exit", (code) => reject(new Error(`${JSON.stringify(config)} stopped with code ${code}.`)));
        child.send(config as object);
      });
      results[index] = { ...config, ...result };
      console.log(JSON.stringify(config));
    }
  };
  await Promise.all(Array.from({ length: Math.min(availableParallelism(), configs.length) }, lane));
  const folder = new URL("./results/", import.meta.url);
  mkdirSync(folder, { recursive: true });
  const name = file.split(/[\\/]/).at(-1)!.replace(".ts", "");
  writeFileSync(new URL(`${name}.json`, folder), `[\n${results.map((r) => `  ${JSON.stringify(r)}`).join(",\n")}\n]\n`);
}

export const round = (value: number, digits = 4): number => Number(value.toFixed(digits));
