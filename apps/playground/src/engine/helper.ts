import { serve, type Task } from "chainrule";
import { additionTask } from "../labs/addition/session.ts";
import { digitsTask } from "../labs/digits/session.ts";
import { handwritingTask } from "../labs/handwriting/session.ts";
import { lookupTask } from "../labs/lookup/session.ts";
import { textTask } from "../labs/text/session.ts";

/** Another core for the training worker. It holds no state between batches but its copy of the model. */
export interface Job {
  lab: string;
  spec: unknown;
  port: MessagePort;
}

const tasks: Record<string, (spec: any) => Task<any>> = {
  addition: additionTask,
  digits: digitsTask,
  handwriting: handwritingTask,
  lookup: lookupTask,
  text: textTask,
};

self.addEventListener("message", ({ data }: MessageEvent<Job>) => serve(tasks[data.lab]!(data.spec), data.port));
