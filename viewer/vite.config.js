import { defineConfig } from "vite";
export default defineConfig({
  base: "./",
  worker: { format: "es" },
  optimizeDeps: { exclude: ["@mujoco/mujoco"] },
  build: { target: "es2022", assetsInlineLimit: 0 },
});
