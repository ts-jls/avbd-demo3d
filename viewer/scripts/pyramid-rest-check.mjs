// A dropped pyramid of boxes must end standing and at rest, the same on the
// CPU solver and the GPU solver.
//
// The two solvers work through the bodies in a different order within a step.
// Both orders are valid, but a pyramid that is still settling is sensitive to
// it, so box-by-box positions drift apart by more than any useful limit while
// both pyramids stay sound. This check compares what matters instead: the
// outline of the settled pile, its height, and that nothing is still moving.
//
// Usage:
//   node scripts/pyramid-rest-check.mjs --exe <server exe> [--frames 1200]

import { spawnSync } from "node:child_process";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const exe = args.get("exe");
if (!exe) {
  console.error("pyramid-rest-check: --exe is required");
  process.exit(2);
}
const FRAMES = Number(args.get("frames") ?? 1200); // 20 s

const SPEED_LIMIT = 0.02; // m/s: the fastest box at the end
const SINK_LIMIT = 0.03; // metres a box may rest below the ground top
const OUTLINE_LIMIT = 0.05; // metres the two settled outlines may differ by, per side

function run(backend) {
  const serverArgs = ["--benchmark-scene", "Pyramid", "--benchmark-frames", String(FRAMES), "--no-stream"];
  if (backend !== "cpu") {
    serverArgs.push("--physics-backend", backend);
  }
  const result = spawnSync(exe, serverArgs, { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  const line = result.stdout.split("\n").find((text) => text.includes('"type":"headlessBenchmark"'));
  if (!line) {
    throw new Error(`no benchmark result from the ${backend} run`);
  }
  return JSON.parse(line);
}

let failed = false;
function report(ok, text) {
  failed ||= !ok;
  console.log(`${ok ? "ok  " : "FAIL"} ${text}`);
}

const cpu = run("cpu");
const gpu = run("webgpu-avbd");

for (const [name, result] of [["cpu", cpu], ["gpu", gpu]]) {
  report(result.finalMaxSpeed <= SPEED_LIMIT, `${name} at rest: fastest box ${result.finalMaxSpeed.toFixed(4)} m/s, limit ${SPEED_LIMIT}`);
  report(
    result.finalMaxGroundBodyPenetration <= SINK_LIMIT,
    `${name} on the ground: deepest box ${(result.finalMaxGroundBodyPenetration * 1000).toFixed(1)} mm in, limit ${SINK_LIMIT * 1000} mm`,
  );
}
report((gpu.webgpuRuntimeFallbacks ?? 0) === 0, `gpu run used the GPU throughout (${gpu.webgpuRuntimeFallbacks ?? 0} fallbacks)`);

const sides = ["x min", "y min", "z min", "x max", "y max", "top"];
const cpuOutline = [...cpu.finalDynamicAabbMin, ...cpu.finalDynamicAabbMax];
const gpuOutline = [...gpu.finalDynamicAabbMin, ...gpu.finalDynamicAabbMax];
sides.forEach((side, i) => {
  const difference = Math.abs(cpuOutline[i] - gpuOutline[i]);
  report(
    difference <= OUTLINE_LIMIT,
    `outline ${side.padEnd(5)} cpu ${cpuOutline[i].toFixed(3)} gpu ${gpuOutline[i].toFixed(3)}, differ by ${(difference * 1000).toFixed(1)} mm, limit ${OUTLINE_LIMIT * 1000} mm`,
  );
});

console.log(failed ? "pyramid-rest-check FAILED" : "pyramid-rest-check ok");
process.exit(failed ? 1 : 0);
