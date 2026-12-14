// Friction on moving surfaces, against what Coulomb friction predicts.
//
// Runs "Moving Surface Check": a conveyor belt and a vibrating pan, each
// carrying five boxes whose pair friction with the surface is 0.2, 0.4, 0.6,
// 0.8 and 1.0.
//
// Belt: starts the belt with "beltSpeed" and checks that every box speeds up
// at mu * g and then rides at belt speed.
//
// Pan: starts the pan with "vibrationAmplitude" and checks that the pan makes
// the commanded stroke at the commanded frequency, and that every box travels
// as far as a one-dimensional Coulomb model driven by the pan's recorded
// motion says it should.
//
// Usage:
//   node scripts/moving-surface-check.mjs --exe <server exe> [--backend webgpu-avbd|cpu] [--port 18872]

import { spawn } from "node:child_process";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const exe = args.get("exe");
const backend = args.get("backend") ?? "webgpu-avbd";
const port = Number(args.get("port") ?? 18872);
const tolerance = Number(args.get("tolerance") ?? 0.03);
if (!exe) {
  console.error("moving-surface-check: --exe is required");
  process.exit(2);
}

const G = 10;
const DT = 1 / 60;
const MU = [0.2, 0.4, 0.6, 0.8, 1.0];
const BELT_SPEED = 3; // metres per second
const BELT_FRAMES = 180; // long enough for the mu 0.2 box to reach belt speed
const SPEED_LIMIT = 0.01; // fraction a carried box may differ from belt speed
const AMPLITUDE = 0.03; // metres
const FREQUENCY = 4; // hertz, the scene's setting
const THROW = (25 * Math.PI) / 180; // stroke angle above the direction of travel
const PAN_LEAD_IN = 60; // frames for the stroke to grow and the boxes to settle into it
const PAN_FRAMES = 360;
const STROKE_LIMIT = 0.02; // fraction the stroke may differ from 2 * amplitude
const TRAVEL_FLOOR = 0.05; // metres of travel error always allowed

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

// A block on a plate that moves as recorded. Each step the plate carries the
// block's height with it, the contact impulse is whatever that takes, and
// friction pulls the block toward the plate's speed by at most mu times that
// impulse. Returns the block's travel along x.
function coulombTravel(pan, mu, startVelocity) {
  let velocity = startVelocity; // over the first recorded step
  let rise = (pan[1][2] - pan[0][2]) / DT; // the block's vertical speed
  let gap = 0; // height above the plate while thrown clear
  let travel = velocity * DT;
  for (let k = 1; k + 1 < pan.length; k++) {
    const plateX = (pan[k + 1][0] - pan[k][0]) / DT;
    const plateZ = (pan[k + 1][2] - pan[k][2]) / DT;
    const free = rise - G * DT;
    const landed = gap + (free - plateZ) * DT <= 0;
    if (landed) {
      const normal = Math.max(plateZ - rise + G * DT, 0);
      const pull = Math.min(Math.max(plateX - velocity, -mu * normal), mu * normal);
      velocity += pull;
      rise = plateZ;
      gap = 0;
    } else {
      rise = free;
      gap += (free - plateZ) * DT;
    }
    travel += velocity * DT;
  }
  return travel;
}

const serverArgs = ["--port", String(port), "--scene", "Moving Surface Check", "--paused"];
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
    const snapshot = await pending;
    return new Map(snapshot.bodies.map((body) => [body.id, body.position]));
  };

  // The belt is at y < 0 and the pan at y > 0; boxes are ordered by y, which
  // is the order of MU.
  const first = await nextSnapshot();
  const boxes = first.bodies.filter((body) => body.shape === "box");
  const pan = boxes.find((body) => !body.dynamic && body.size[0] === 24);
  const idsBy = (onSide) =>
    boxes
      .filter((body) => body.dynamic && onSide(body.position[1]))
      .sort((a, b) => a.position[1] - b.position[1])
      .map((body) => body.id);
  const beltIds = idsBy((y) => y < 0);
  const panIds = idsBy((y) => y > 0);
  if (!pan || beltIds.length !== MU.length || panIds.length !== MU.length) {
    throw new Error(`expected a pan and ${MU.length} boxes on each surface`);
  }
  for (let i = 0; i < 30; i++) {
    await step();
  }

  const rows = [];

  // ---- Belt --------------------------------------------------------------
  send("beltSpeed", BELT_SPEED);
  const beltFrames = [await step()];
  for (let i = 0; i < BELT_FRAMES; i++) {
    beltFrames.push(await step());
  }
  beltIds.forEach((id, k) => {
    const mu = MU[k];
    const x = beltFrames.map((frame) => frame.get(id)[0]);
    // Speed part-way through the pick-up, over the steps it took to get
    // there: x[n] is the position after n + 1 steps of belt motion.
    const pickupFrames = Math.floor((0.7 * BELT_SPEED) / (mu * G * DT));
    const accel = (x[pickupFrames + 1] - x[pickupFrames]) / DT / ((pickupFrames + 2) * DT);
    const accelExpected = mu * G;
    const speed = (x[BELT_FRAMES] - x[BELT_FRAMES - 20]) / (20 * DT);
    const ok =
      Math.abs(accel - accelExpected) / accelExpected <= tolerance &&
      Math.abs(speed - BELT_SPEED) / BELT_SPEED <= SPEED_LIMIT;
    failed = failed || !ok;
    rows.push({
      surface: "belt",
      mu,
      accel: Number(accel.toFixed(3)),
      accelExpected: Number(accelExpected.toFixed(3)),
      speed: Number(speed.toFixed(4)),
      speedExpected: BELT_SPEED,
      ok,
    });
  });
  send("beltSpeed", 0);

  // ---- Pan ---------------------------------------------------------------
  send("vibrationAmplitude", AMPLITUDE);
  for (let i = 0; i < PAN_LEAD_IN; i++) {
    await step();
  }
  const panFrames = [await step()];
  for (let i = 0; i < PAN_FRAMES; i++) {
    panFrames.push(await step());
  }
  const panPath = panFrames.map((frame) => frame.get(pan.id));
  const stroke = panPath.map(
    (p) => (p[0] - pan.position[0]) * Math.cos(THROW) + (p[2] - pan.position[2]) * Math.sin(THROW),
  );
  const strokeSize = Math.max(...stroke) - Math.min(...stroke);
  let cycles = 0;
  for (let i = 1; i < stroke.length; i++) {
    if (stroke[i - 1] < 0 && stroke[i] >= 0) {
      cycles++;
    }
  }
  const frequency = cycles / (PAN_FRAMES * DT);
  const panOk =
    Math.abs(strokeSize - 2 * AMPLITUDE) / (2 * AMPLITUDE) <= STROKE_LIMIT && Math.abs(frequency - FREQUENCY) <= 0.2;
  failed = failed || !panOk;
  rows.push({
    surface: "pan",
    stroke: Number(strokeSize.toFixed(4)),
    strokeExpected: 2 * AMPLITUDE,
    frequency: Number(frequency.toFixed(2)),
    frequencyExpected: FREQUENCY,
    ok: panOk,
  });

  let moved = 0;
  panIds.forEach((id, k) => {
    const mu = MU[k];
    const x = panFrames.map((frame) => frame.get(id)[0]);
    const travel = x[PAN_FRAMES] - x[0];
    const travelExpected = coulombTravel(panPath, mu, (x[1] - x[0]) / DT);
    const ok = Math.abs(travel - travelExpected) <= Math.max(tolerance * Math.abs(travelExpected), TRAVEL_FLOOR);
    failed = failed || !ok;
    if (Math.abs(travelExpected) > 4 * TRAVEL_FLOOR) {
      moved++;
    }
    rows.push({
      surface: "pan",
      mu,
      travel: Number(travel.toFixed(3)),
      travelExpected: Number(travelExpected.toFixed(3)),
      ok,
    });
  });
  if (moved < 3) {
    console.error(`moving-surface-check: only ${moved} boxes were expected to travel on the pan`);
    failed = true;
  }

  socket.close();
  console.log(JSON.stringify({ backend, tolerance, rows }, null, 2));
} catch (error) {
  console.error(`moving-surface-check FAILED: ${error.message}`);
  failed = true;
} finally {
  server.kill();
}
if (failed) {
  console.error("moving-surface-check FAILED");
  process.exit(1);
}
console.log("moving-surface-check ok");
