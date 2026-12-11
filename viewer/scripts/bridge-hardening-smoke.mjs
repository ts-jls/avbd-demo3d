// Bridge hardening regression.
//
// 1. Origin check: a browser page from another site must be refused, a page
//    served from this machine and a client with no Origin must be accepted.
// 2. Paused streaming: once paused, snapshots stop (the world is unchanged);
//    a single step produces exactly one more; a client that connects while
//    paused still gets its keyframe.
// 3. setDt rejects values that would poison the solver.
//
// Leaves the simulation running. Usage:
//   node scripts/bridge-hardening-smoke.mjs --url ws://127.0.0.1:8765

import crypto from "node:crypto";
import net from "node:net";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const url = new URL(args.get("url") ?? "ws://127.0.0.1:8765");
const port = Number(url.port || 8765);

function fail(message) {
  console.error(`bridge-hardening-smoke FAILED: ${message}`);
  process.exit(1);
}

function assert(condition, message) {
  if (!condition) {
    fail(message);
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Raw handshake so the Origin header can be set; resolves with the status line.
function handshakeStatus(origin) {
  return new Promise((resolve) => {
    const socket = net.connect(port, url.hostname);
    let response = "";
    const finish = (value) => {
      socket.destroy();
      resolve(value);
    };
    socket.setTimeout(4000, () => finish("timeout"));
    socket.on("error", () => finish("error"));
    socket.on("close", () => finish(response.split("\r\n")[0] || "closed"));
    socket.on("connect", () => {
      const lines = [
        "GET / HTTP/1.1",
        `Host: ${url.host}`,
        "Upgrade: websocket",
        "Connection: Upgrade",
        `Sec-WebSocket-Key: ${crypto.randomBytes(16).toString("base64")}`,
        "Sec-WebSocket-Version: 13",
      ];
      if (origin) {
        lines.push(`Origin: ${origin}`);
      }
      socket.write(`${lines.join("\r\n")}\r\n\r\n`);
    });
    socket.on("data", (chunk) => {
      response += chunk.toString("latin1");
      if (response.includes("\r\n\r\n")) {
        finish(response.split("\r\n")[0]);
      }
    });
  });
}

function openClient() {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";
    const client = { socket, keyframes: 0, poses: 0, lastFrame: -1 };
    socket.addEventListener("open", () => {
      socket.send(JSON.stringify({ type: "command", command: "snapshotMode", value: "binary" }));
      resolve(client);
    });
    socket.addEventListener("error", () => reject(new Error("websocket error")));
    socket.addEventListener("message", (event) => {
      if (typeof event.data === "string") {
        return;
      }
      const view = new DataView(event.data);
      if (view.getUint32(8, true) === 0) {
        client.keyframes += 1;
      } else {
        client.poses += 1;
      }
    });
  });
}

const send = (client, command, extra = {}) =>
  client.socket.send(JSON.stringify({ type: "command", command, ...extra }));

// ---- 1. Origin ------------------------------------------------------------
const foreign = await handshakeStatus("https://example.invalid");
assert(foreign.includes("403"), `foreign origin was not refused (${foreign})`);
const local = await handshakeStatus("http://localhost:5173");
assert(local.includes("101"), `localhost origin was refused (${local})`);
const loopback = await handshakeStatus("http://127.0.0.1:5173");
assert(loopback.includes("101"), `127.0.0.1 origin was refused (${loopback})`);
const lookalike = await handshakeStatus("http://localhost.example.invalid");
assert(lookalike.includes("403"), `look-alike origin was not refused (${lookalike})`);
const none = await handshakeStatus(null);
assert(none.includes("101"), `client without Origin was refused (${none})`);

// ---- 2. Paused streaming --------------------------------------------------
const a = await openClient();
send(a, "play");
await sleep(1000);
assert(a.keyframes >= 1, "no keyframe while running");
const runningPoses = a.poses;
assert(runningPoses > 10, `too few pose frames while running (${runningPoses})`);

send(a, "pause");
await sleep(500); // let in-flight frames drain
const pausedBase = a.poses + a.keyframes;
await sleep(1500);
const pausedFrames = a.poses + a.keyframes - pausedBase;
assert(pausedFrames === 0, `${pausedFrames} snapshots arrived while paused`);

send(a, "step");
await sleep(500);
const afterStep = a.poses + a.keyframes - pausedBase;
assert(afterStep === 1, `one step while paused produced ${afterStep} snapshots, expected 1`);

const b = await openClient();
await sleep(700);
assert(b.keyframes === 1, `client joining while paused got ${b.keyframes} keyframes, expected 1`);
assert(b.poses === 0, `client joining while paused got ${b.poses} pose frames, expected 0`);
const joinedWhilePaused = { keyframes: b.keyframes, poses: b.poses };

// ---- 3. setDt validation --------------------------------------------------
for (const value of [0, -1, 5, 1e-9]) {
  send(a, "setDt", { value });
}
send(a, "play");
await sleep(300);
const resumeBase = a.poses;
await sleep(1200);
const resumed = a.poses - resumeBase;
assert(resumed > 10, `stream did not resume after pause (${resumed} poses)`);

// A bad dt would have produced NaN/garbage poses; read one frame back.
const check = await new Promise((resolve) => {
  a.socket.addEventListener(
    "message",
    function handler(event) {
      if (typeof event.data === "string" || new DataView(event.data).getUint32(8, true) !== 1) {
        return;
      }
      a.socket.removeEventListener("message", handler);
      const count = new DataView(event.data).getUint32(24, true);
      resolve(new Float32Array(event.data, 32, count * 7));
    },
  );
});
for (let i = 0; i < check.length; i += 1) {
  assert(Number.isFinite(check[i]) && Math.abs(check[i]) < 1e5, "pose became invalid after rejected setDt values");
}

a.socket.close();
b.socket.close();
console.log(
  JSON.stringify({
    ok: true,
    origin: { foreign, local, loopback, lookalike, none },
    runningPoses,
    pausedFrames,
    afterStep,
    joinedWhilePaused,
    resumedPoses: resumed,
  }),
);
process.exit(0);
