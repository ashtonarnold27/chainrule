// Compiles packages/kernels to WebAssembly and embeds it in the library as base64, so that
// using the library needs neither Rust nor a separate download. With --check, only verifies
// that the committed file matches the source.
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";

const crate = new URL("../packages/kernels/", import.meta.url);
const target = new URL("../packages/chainrule/src/backend/kernels.generated.ts", import.meta.url);

execFileSync("cargo", ["build", "--release", "--locked"], { cwd: crate, stdio: "inherit" });
const wasm = readFileSync(new URL("target/wasm32-unknown-unknown/release/kernels.wasm", crate));
const source = `// Generated from packages/kernels by \`npm run kernels\`. ${wasm.length} bytes of WebAssembly.
export const KERNELS_BASE64 =
  "${wasm.toString("base64")}";
`;

if (process.argv.includes("--check")) {
  if (readFileSync(target, "utf8") !== source) {
    console.error("kernels.generated.ts is out of date. Run `npm run kernels`.");
    process.exit(1);
  }
  console.log("kernels.generated.ts matches the Rust source.");
} else {
  writeFileSync(target, source);
  console.log(`Embedded ${wasm.length} bytes.`);
}
