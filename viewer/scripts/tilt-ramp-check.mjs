// Box friction check on the tilting ramp, against closed-form answers.
//
// Runs "Friction Tilt Ramp" (five boxes whose pair friction with the ramp is
// 0.2, 0.4, 0.6, 0.8 and 1.0), raises the ramp to a series of angles with the
// "rampAngle" command, and checks at each angle that:
//   - the ramp reaches the commanded angle,
//   - every box with mu > tan(angle) stays put,
//   - every box with mu < tan(angle) accelerates at g (sin - mu cos).
//
// Usage:
//   node scripts/tilt-ramp-check.mjs --exe <server exe> [--backend webgpu-avbd|cpu] [--port 18871]

import { spawn } from "node:child_process";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const exe = args.get("exe");
const backend = args.get("backend") ?? "webgpu-avbd";
const port = Number(args.get("port") ?? 18871);
const tolerance = Number(args.get("tolerance") ?? 0.08);
if (!exe) {
  console.error("tilt-ramp-check: --exe is required");
  process.exit(2);
}

const G = 10;
const DT = 1 / 60;
const MU = [0.2, 0.4, 0.6, 0.8, 1.0];
// Each angle sits between two slip thresholds (11.3, 21.8, 31.0, 38.7, 45 degrees).
const ANGLES = [8, 17, 27, 35];
const RATE = 8; // degrees per second, the scene's top lift speed
const RAMP_TIME = 2.5; // extra seconds for the lift to speed up and slow down
const SETTLE = 90; // frames after the ramp arrives before measuring
const WINDOW = 20; // frames per half of the measurement
const HOLD_LIMIT = 0.02; // metres a held box may creep during the measurement
const ANGLE_LIMIT = 0.1; // degrees between commanded and actual ramp angle

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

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

function rotate(q, v) {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}

const serverArgs = ["--port", String(port), "--scene", "Friction Tilt Ramp", "--paused"];
if (backend !== "cpu") {
  serverArgs.push("--physics-backend", backend);
}
const server = spawn(exe, serverArgs, { stdio: "ignore" });

let failed = false;
try {
  const socket = await connect();
  let onSnapshot = null;
  socket.addEventListener("message", (event) => {
    if (typeof event.data !== "string") {
      return;
    }
    const message = JSON.parse(event.data);
    if (message.type === "snapshot" && onSnapshot) {
      onSnapshot(message);
    }
  });
  const nextSnapshot = () =>
    new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("timed out waiting for a snapshot")), 30000);
      onSnapshot = (message) => {
        clearTimeout(timer);
        onSnapshot = null;
        resolve(message);
      };
    });
  const send = (command, value) => socket.send(JSON.stringify({ type: "command", command, value }));
  const step = async () => {
    const pending = nextSnapshot();
    send("step");
    return pending;
  };

  // The ramp is the long dynamic box; the test boxes are the small ones,
  // ordered by y, which is the order of MU.
  const pick = (snapshot) => {
    const dynamic = snapshot.bodies.filter((body) => body.shape === "box" && body.dynamic);
    const ramp = dynamic.find((body) => body.size[0] > 10);
    const boxes = dynamic.filter((body) => body !== ramp);
    return { ramp, boxes };
  };
  const first = pick(await nextSnapshot());
  if (!first.ramp || first.boxes.length !== MU.length) {
    throw new Error(`expected a ramp and ${MU.length} boxes, found ${first.boxes.length} boxes`);
  }
  const ids = first.boxes
    .slice()
    .sort((a, b) => a.position[1] - b.position[1])
    .map((body) => body.id);

  const rows = [];
  let previousAngle = 0;
  for (const angle of ANGLES) {
    send("rampAngle", angle);
    const travel = Math.ceil((Math.abs(angle - previousAngle) / RATE + RAMP_TIME) * 60) + SETTLE;
    previousAngle = angle;
    for (let i = 0; i < travel; i++) {
      await step();
    }
    const samples = [];
    for (let i = 0; i <= 2 * WINDOW; i++) {
      const { ramp, boxes } = pick(await step());
      samples.push({ ramp, boxes: new Map(boxes.map((body) => [body.id, body])) });
    }
    const rampDir = rotate(samples[WINDOW].ramp.rotation, [1, 0, 0]);
    const actualAngle = (Math.atan2(rampDir[2], rampDir[0]) * 180) / Math.PI;
    const angleOk = Math.abs(actualAngle - angle) <= ANGLE_LIMIT;
    failed = failed || !angleOk;

    const theta = (angle * Math.PI) / 180;
    const down = [-Math.cos(theta), 0, -Math.sin(theta)];
    const along = (sample, id) => {
      const p = samples[sample].boxes.get(id)?.position;
      const p0 = samples[0].boxes.get(id)?.position;
      if (!p || !p0) {
        return NaN;
      }
      return (p[0] - p0[0]) * down[0] + (p[2] - p0[2]) * down[2];
    };
    const span = WINDOW * DT;
    ids.forEach((id, k) => {
      const mu = MU[k];
      const slides = mu < Math.tan(theta);
      const accel = (along(2 * WINDOW, id) - 2 * along(WINDOW, id)) / (span * span);
      const moved = along(2 * WINDOW, id);
      let ok;
      let accelExpected = 0;
      if (slides) {
        // A box that slipped at an earlier angle may already have left the ramp.
        const onRamp = samples[2 * WINDOW].boxes.get(id)?.position[2] > 1.5;
        if (!onRamp) {
          return;
        }
        accelExpected = G * (Math.sin(theta) - mu * Math.cos(theta));
        ok = Math.abs(accel - accelExpected) / accelExpected <= tolerance;
      } else {
        ok = Math.abs(moved) <= HOLD_LIMIT;
      }
      failed = failed || !ok;
      rows.push({
        angle,
        mu,
        expect: slides ? "slide" : "hold",
        moved: Number(moved.toFixed(4)),
        accel: Number(accel.toFixed(3)),
        accelExpected: Number(accelExpected.toFixed(3)),
        ok,
      });
    });
    rows.push({ angle, rampAngle: Number(actualAngle.toFixed(3)), ok: angleOk });
  }
  socket.close();
  const slideRows = rows.filter((row) => row.expect === "slide").length;
  if (slideRows < 3) {
    console.error(`tilt-ramp-check: only ${slideRows} sliding boxes were measured`);
    failed = true;
  }
  console.log(JSON.stringify({ backend, tolerance, rows }, null, 2));
} catch (error) {
  console.error(`tilt-ramp-check FAILED: ${error.message}`);
  failed = true;
} finally {
  server.kill();
}
if (failed) {
  console.error("tilt-ramp-check FAILED");
  process.exit(1);
}
console.log("tilt-ramp-check ok");
