// A dropped pile must come to rest.
//
// Runs "Pile Settle Check": a mixed pile of boxes, cylinders and spheres
// dropped into a bin, and beside it a row of cylinders placed in resting
// poses (standing, lying, stacked, carrying a sphere or a box on a flat end,
// standing or lying on a box).
//
// Pile: after the settling time, all but a few bodies must have stopped.
// Each body's path over the measuring window is the sum of its per-step
// moves, so a body that shakes in place counts as much as one that drifts.
// A deep pile keeps a few slow leaners for a long time, so a handful of
// bodies may still be moving; a pile whose contacts feed it energy has dozens.
//
// Fixtures: each must still be where it was placed, at the height its shape
// gives it, to within the solver's resting penetration.
//
// Usage:
//   node scripts/pile-settle-check.mjs --exe <server exe> [--backend webgpu-avbd|cpu] [--port 18873]

import { spawn } from "node:child_process";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const exe = args.get("exe");
const backend = args.get("backend") ?? "webgpu-avbd";
const port = Number(args.get("port") ?? 18873);
if (!exe) {
  console.error("pile-settle-check: --exe is required");
  process.exit(2);
}

const SETTLE_FRAMES = Number(args.get("settle") ?? 2400); // 40 s for the pile to land and stop
const WINDOW_FRAMES = 240; // 4 s measured
const PATH_LIMIT = Number(args.get("path") ?? 0.05); // metres in the window that counts a pile body as moving
const MOVING_LIMIT = Number(args.get("moving") ?? 12); // pile bodies, of 196, that may still be moving
const MEDIAN_LIMIT = 0.005; // metres: the typical body is still
const FIXTURE_PATH = 0.01; // metres a fixture may travel in the window
const FIXTURE_X = 9; // fixtures stand at x >= this, the bin is around the origin
const FIXTURE_DRIFT = 0.03; // metres a fixture may end from where it was placed
const FIXTURE_SINK = 0.045; // metres a fixture may sit below its placed height: 10 mm of resting overlap per layer, four layers
const FIXTURE_TURN = 0.05; // radians a fixture may have turned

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

// Angle between two orientations given as quaternions [x, y, z, w].
function turnBetween(a, b) {
  const d = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * Math.acos(Math.min(1, d));
}

const serverArgs = ["--port", String(port), "--scene", "Pile Settle Check", "--paused"];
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
  const step = async () => {
    const pending = nextSnapshot();
    socket.send(JSON.stringify({ type: "command", command: "step" }));
    return (await pending).bodies.filter((body) => body.dynamic);
  };

  const first = (await nextSnapshot()).bodies.filter((body) => body.dynamic);
  const placed = new Map(first.map((body) => [body.id, body]));
  const isFixture = (id) => placed.get(id).position[0] >= FIXTURE_X;

  let bodies = first;
  for (let frame = 0; frame < SETTLE_FRAMES; frame++) {
    bodies = await step();
  }

  const path = new Map(bodies.map((body) => [body.id, 0]));
  let previous = new Map(bodies.map((body) => [body.id, body.position]));
  for (let frame = 0; frame < WINDOW_FRAMES; frame++) {
    bodies = await step();
    for (const body of bodies) {
      const before = previous.get(body.id);
      path.set(body.id, path.get(body.id) + Math.hypot(...body.position.map((v, i) => v - before[i])));
      previous.set(body.id, body.position);
    }
  }

  if (bodies.some((body) => !body.position.every(Number.isFinite))) {
    console.error("FAIL a body has a non-finite position");
    failed = true;
  }

  // Pile
  const pile = bodies.filter((body) => !isFixture(body.id));
  const seconds = (WINDOW_FRAMES / 60).toFixed(0);
  let movingTotal = 0;
  for (const shape of ["box", "cylinder", "sphere"]) {
    const group = pile.filter((body) => body.shape === shape);
    const paths = group.map((body) => path.get(body.id)).sort((a, b) => b - a);
    const moving = paths.filter((p) => p > PATH_LIMIT).length;
    const median = paths[paths.length >> 1] ?? 0;
    const ok = median <= MEDIAN_LIMIT;
    failed ||= !ok;
    movingTotal += moving;
    console.log(
      `${ok ? "ok  " : "FAIL"} pile ${shape.padEnd(8)} ${String(group.length).padStart(3)} bodies, ` +
        `longest path in ${seconds} s ${(paths[0] * 1000).toFixed(1)} mm, median ${(median * 1000).toFixed(2)} mm, ` +
        `${moving} over ${(PATH_LIMIT * 1000).toFixed(0)} mm`,
    );
  }
  const movingOk = movingTotal <= MOVING_LIMIT;
  failed ||= !movingOk;
  console.log(
    `${movingOk ? "ok  " : "FAIL"} pile: ${movingTotal} of ${pile.length} bodies still moving, at most ${MOVING_LIMIT} allowed`,
  );
  const escaped = pile.filter((body) => Math.abs(body.position[0]) > 3.3 || Math.abs(body.position[1]) > 3.3).length;
  if (escaped > 0) {
    console.error(`FAIL ${escaped} pile bodies left the bin`);
    failed = true;
  }

  // Fixtures, in the order the scene creates them.
  const names = [
    "cylinder standing",
    "cylinder lying",
    "stack bottom",
    "stack middle",
    "stack top",
    "wide cylinder under sphere",
    "sphere on flat end",
    "wide cylinder under box",
    "box on flat end",
    "box under cylinder",
    "cylinder standing on box",
    "box under lying cylinder",
    "cylinder lying on box",
    "offset stack 1",
    "offset stack 2",
    "offset stack 3",
    "offset stack 4",
  ];
  const fixtures = bodies.filter((body) => isFixture(body.id)).sort((a, b) => a.id - b.id);
  if (fixtures.length !== names.length) {
    console.error(`FAIL expected ${names.length} fixtures, found ${fixtures.length}`);
    failed = true;
  }
  fixtures.forEach((body, index) => {
    const start = placed.get(body.id);
    const drift = Math.hypot(body.position[0] - start.position[0], body.position[1] - start.position[1]);
    const sink = start.position[2] - body.position[2];
    const turn = turnBetween(body.rotation, start.rotation);
    const moved = path.get(body.id);
    // A sphere may turn freely about its own centre without it showing.
    const turnOk = body.shape === "sphere" || turn <= FIXTURE_TURN;
    const ok = drift <= FIXTURE_DRIFT && sink <= FIXTURE_SINK && sink >= -0.005 && turnOk && moved <= FIXTURE_PATH;
    failed ||= !ok;
    console.log(
      `${ok ? "ok  " : "FAIL"} ${(names[index] ?? "fixture").padEnd(27)} drift ${(drift * 1000).toFixed(1)} mm, ` +
        `sink ${(sink * 1000).toFixed(1)} mm, turn ${turn.toFixed(3)} rad, path ${(moved * 1000).toFixed(1)} mm`,
    );
  });

  socket.close();
} catch (error) {
  console.error(`pile-settle-check: ${error.message}`);
  failed = true;
} finally {
  server.kill();
}

console.log(failed ? `pile-settle-check FAILED (${backend})` : `pile-settle-check ok (${backend})`);
process.exit(failed ? 1 : 0);
