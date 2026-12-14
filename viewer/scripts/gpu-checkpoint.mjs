import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const viewerRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(viewerRoot, "..");
const npmBin = process.platform === "win32" ? "npm.cmd" : "npm";

const args = new Set(process.argv.slice(2));
const skipBuild = args.has("--skip-build");
const includeBrowserSmoke = args.has("--browser-smoke");

function run(label, command, commandArgs, cwd = viewerRoot) {
  console.log(`\n== ${label}`);
  console.log(`${command} ${commandArgs.join(" ")}`);
  const result = spawnSync(command, commandArgs, {
    cwd,
    stdio: "inherit",
    shell: process.platform === "win32" && command.endsWith(".cmd"),
  });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`${label} failed with exit code ${result.status}`);
  }
}

const webgpuExe = path.join(repoRoot, "build-webgpu-dawn-nmake3", "avbd_headless_server.exe");
if (!fs.existsSync(webgpuExe)) {
  throw new Error(`Missing WebGPU headless executable: ${webgpuExe}`);
}

run("headless benchmark syntax", "node", ["--check", path.join("scripts", "headless-benchmark.mjs")]);
JSON.parse(fs.readFileSync(path.join(viewerRoot, "package.json"), "utf8"));
console.log("package json ok");

if (!skipBuild) {
  run("three.js viewer build", npmBin, ["run", "build"]);
}

run("AVBD GPU solver 5k sphere pour", npmBin, ["run", "benchmark:gpu-avbd-5k"]);
run("AVBD GPU solver 20k sphere pour", npmBin, ["run", "benchmark:gpu-avbd-20k"]);
run("AVBD GPU solver soft body", npmBin, ["run", "benchmark:gpu-avbd-softbody"]);
// 300 mutually overlapping spheres need 300 colors; must stay on the GPU path.
run("AVBD GPU solver past 256 colors", npmBin, ["run", "benchmark:gpu-avbd-colors"]);
run("AVBD GPU solver vs CPU reference", npmBin, ["run", "benchmark:gpu-avbd-compare"]);
run("Pyramid ends standing and at rest on CPU and GPU", npmBin, ["run", "check:pyramid-rest"]);
// Sphere friction against closed-form sliding and rolling answers, both backends.
run("Sphere friction vs theory (GPU)", npmBin, ["run", "check:sphere-friction"]);
run("Sphere friction vs theory (CPU)", npmBin, ["run", "check:sphere-friction:cpu"]);
run("Box friction on the tilt ramp vs theory (GPU)", npmBin, ["run", "check:tilt-ramp"]);
run("Box friction on the tilt ramp vs theory (CPU)", npmBin, ["run", "check:tilt-ramp:cpu"]);
run("Friction on a belt and a vibrating pan vs theory (GPU)", npmBin, ["run", "check:moving-surface"]);
run("Friction on a belt and a vibrating pan vs theory (CPU)", npmBin, ["run", "check:moving-surface:cpu"]);
run("A dropped mixed pile comes to rest (GPU)", npmBin, ["run", "check:pile-settle"]);
run("A dropped mixed pile comes to rest (CPU)", npmBin, ["run", "check:pile-settle:cpu"]);

if (includeBrowserSmoke) {
  run("sample viewer smoke", npmBin, ["run", "smoke:samples"]);
}

console.log("\nGPU playable checkpoint passed.");
