import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // Relative addresses, so that the build works from any folder.
  base: "./",
  plugins: [react()],
  worker: { format: "es" },
  build: { target: "es2024" },
});
