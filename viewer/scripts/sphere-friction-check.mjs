// Sphere friction check against closed-form answers.
//
// Runs "Sphere Friction Ramp" (45 degree ramp, five spheres whose pair
// friction with the ramp is 0, 0.1, 0.2, 0.5 and 0.9) and compares each
// sphere's acceleration down the ramp and its spin with rigid-body theory:
//   sliding (mu < 2/7 tan):  a = g (sin - mu cos),  spin rate = 5 mu g cos / (2 r)
//   rolling (mu >= 2/7 tan): a = 5/7 g sin,         spin rate = a / r
//
// Usage:
//   node scripts/sphere-friction-check.mjs --exe <server exe> [--backend webgpu-avbd|cpu] [--port 18870]

import { spawn } from "node:child_process";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const exe = args.get("exe");
const backend = args.get("backend") ?? "webgpu-avbd";
const port = Number(args.get("port") ?? 18870);
const tolerance = Number(args.get("tolerance") ?? 0.08);
// Spin gets a looser bound: the solver's first-order rotation update loses a
// little spin every step (about w^3 dt / 8), which is not a friction error.
const spinTolerance = Number(args.get("spin-tolerance") ?? 0.12);
if (!exe) {
  console.error("sphere-friction-check: --exe is required");
  process.exit(2);
}

const G = 10;
const DT = 1 / 60;
const ANGLE = Math.PI / 4;
const RADIUS = 0.5;
const MU = [0, 0.1, 0.2, 0.5, 0.9];
const TANGENT = [Math.cos(ANGLE), 0, -Math.sin(ANGLE)];
const STEPS = 90;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function expected(mu) {
  const sin = Math.sin(ANGLE);
  const cos = Math.cos(ANGLE);
  if (mu < (2 / 7) * Math.tan(ANGLE)) {
    return { mode: "slide", accel: G * (sin - mu * cos), spinAccel: (5 * mu * G * cos) / (2 * RADIUS) };
  }
  const accel = (5 / 7) * G * sin;
  return { mode: "roll", accel, spinAccel: accel / RADIUS };
}

// Rotation angle between two unit quaternions.
function angleBetween(a, b) {
  const dot = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * Math.acos(Math.min(1, dot));
}

async function connect() {
  for (let attempt = 0; attempt < 60; attempt++) {
    try {
      return await new Promise((resolve, reject) => {
        const socket = new WebSocket(`ws://127.0.0.1:${port}`);
        socket.addEventListener("open", () => resolve(socket));
        socket.addEventListener("error", () => reject(new Error("connect failed")));
      });
    } catch {
      await sleep(250);
    }
  }
  throw new Error("server did not start listening");
}

const serverArgs = ["--port", String(port), "--scene", "Sphere Friction Ramp", "--paused"];
if (backend !== "cpu") {
  serverArgs.push("--physics-backend", backend);
}
const server = spawn(exe, serverArgs, { stdio: "ignore" });

let failed = false;
try {
  const socket = await connect();
  const frames = [];
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timed out waiting for snapshots")), 60000);
    socket.addEventListener("message", (event) => {
      if (typeof event.data !== "string") {
        return;
      }
      const message = JSON.parse(event.data);
      if (message.type !== "snapshot") {
        return;
      }
      frames.push(message.bodies.filter((body) => body.shape === "sphere" && body.dynamic));
      if (frames.length > STEPS) {
        clearTimeout(timer);
        resolve();
      } else {
        socket.send(JSON.stringify({ type: "command", command: "step" }));
      }
    });
  });
  socket.close();

  // Order spheres by their y position, which is the order of MU.
  const order = frames[0].map((body, index) => ({ index, y: body.position[1] })).sort((a, b) => a.y - b.y);
  const along = (frame, index) => {
    const p = frames[frame][index].position;
    const p0 = frames[0][index].position;
    return (p[0] - p0[0]) * TANGENT[0] + (p[1] - p0[1]) * TANGENT[1] + (p[2] - p0[2]) * TANGENT[2];
  };

  const rows = [];
  order.forEach(({ index }, k) => {
    const want = expected(MU[k]);
    // Second difference of distance over frames 30/60/90 gives acceleration.
    const span = 30 * DT;
    const accel = (along(90, index) - 2 * along(60, index) + along(30, index)) / (span * span);
    // Spin rate over two windows gives angular acceleration.
    const spin = (from, to) => angleBetween(frames[from][index].rotation, frames[to][index].rotation) / ((to - from) * DT);
    const spinAccel = (spin(70, 80) - spin(40, 50)) / (30 * DT);
    const accelError = Math.abs(accel - want.accel) / want.accel;
    const spinError = want.spinAccel > 0 ? Math.abs(spinAccel - want.spinAccel) / want.spinAccel : Math.abs(spinAccel) / 1.0;
    const ok = accelError <= tolerance && spinError <= spinTolerance;
    failed = failed || !ok;
    rows.push({
      mu: MU[k],
      mode: want.mode,
      accel: Number(accel.toFixed(3)),
      accelExpected: Number(want.accel.toFixed(3)),
      spinAccel: Number(spinAccel.toFixed(3)),
      spinAccelExpected: Number(want.spinAccel.toFixed(3)),
      ok,
    });
  });
  console.log(JSON.stringify({ backend, tolerance, spinTolerance, rows }, null, 2));
} catch (error) {
  console.error(`sphere-friction-check FAILED: ${error.message}`);
  failed = true;
} finally {
  server.kill();
}
if (failed) {
  console.error("sphere-friction-check FAILED");
  process.exit(1);
}
console.log("sphere-friction-check ok");
