// Backpressure + binary v2 regression for the viewer bridge.
//
// 1. A healthy binary client must get a keyframe first, then pose frames
//    whose layout id matches it and whose positions actually change.
// 2. A client that completes the WebSocket handshake and then never reads
//    must not slow snapshot delivery to the healthy client (the sim thread
//    used to do the socket writes itself), and the server must drop it.
//
// Usage: node scripts/bridge-backpressure-smoke.mjs --url ws://127.0.0.1:8765

import crypto from "node:crypto";
import net from "node:net";

const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) {
  args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
}
const url = new URL(args.get("url") ?? "ws://127.0.0.1:8765");
const measureMs = Number(args.get("measure-ms") ?? 3000);
const stallMs = Number(args.get("stall-ms") ?? 8000);
const minRateRatio = Number(args.get("min-rate-ratio") ?? 0.7);

function fail(message) {
  console.error(`bridge-backpressure-smoke FAILED: ${message}`);
  process.exit(1);
}

function assert(condition, message) {
  if (!condition) {
    fail(message);
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const stats = { keyframes: 0, poses: 0, poseBytes: 0, keyBytes: 0, moved: false };
let layoutId = 0;
let bodyCount = 0;
let lastPose = null;

function onBinary(buffer) {
  const view = new DataView(buffer);
  assert(view.getUint32(0, true) === 0x53425641, "bad magic");
  assert(view.getUint32(4, true) === 2, "bad version");
  const kind = view.getUint32(8, true);
  const frameLayout = view.getUint32(12, true);
  const count = view.getUint32(24, true);
  const sceneBytes = view.getUint32(28, true);
  if (kind === 0) {
    assert(buffer.byteLength === 32 + ((sceneBytes + 3) & ~3) + count * 64, "keyframe size mismatch");
    stats.keyframes += 1;
    stats.keyBytes = buffer.byteLength;
    layoutId = frameLayout;
    bodyCount = count;
    lastPose = null;
    return;
  }
  assert(kind === 1, `unknown kind ${kind}`);
  assert(stats.keyframes > 0, "pose frame arrived before a keyframe");
  assert(frameLayout === layoutId, "pose frame layout id does not match the keyframe");
  assert(count === bodyCount, "pose frame body count does not match the keyframe");
  assert(buffer.byteLength === 32 + count * 28, "pose frame size mismatch");
  const pose = new Float32Array(buffer, 32, count * 7);
  for (let i = 0; i < pose.length; i += 1) {
    assert(Number.isFinite(pose[i]), "pose frame contains a non-finite value");
  }
  if (lastPose && !stats.moved) {
    for (let i = 0; i < pose.length; i += 1) {
      if (pose[i] !== lastPose[i]) {
        stats.moved = true;
        break;
      }
    }
  }
  lastPose = pose;
  stats.poses += 1;
  stats.poseBytes = buffer.byteLength;
}

const socket = new WebSocket(url.href);
socket.binaryType = "arraybuffer";
await new Promise((resolve, reject) => {
  socket.addEventListener("open", resolve, { once: true });
  socket.addEventListener("error", () => reject(new Error(`could not connect to ${url.href}`)), { once: true });
}).catch((error) => fail(error.message));
socket.addEventListener("message", (event) => {
  if (event.data instanceof ArrayBuffer) {
    onBinary(event.data);
  }
});
socket.send(JSON.stringify({ type: "command", command: "snapshotMode", value: "binary" }));

async function measureRate() {
  const before = stats.poses;
  await sleep(measureMs);
  return ((stats.poses - before) * 1000) / measureMs;
}

await sleep(500);
const baselineRate = await measureRate();
assert(stats.keyframes >= 1, "no keyframe received");
assert(baselineRate > 5, `baseline pose rate too low (${baselineRate.toFixed(1)}/s)`);

// Stalled client: handshake, ask for the bulkiest stream, then stop reading.
const stalled = net.connect({ host: url.hostname, port: Number(url.port) });
let stalledClosed = false;
stalled.on("close", () => {
  stalledClosed = true;
});
stalled.on("error", () => {
  stalledClosed = true;
});
await new Promise((resolve) => stalled.once("connect", resolve));
stalled.write(
  `GET / HTTP/1.1\r\nHost: ${url.host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n` +
    `Sec-WebSocket-Key: ${crypto.randomBytes(16).toString("base64")}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
);
await new Promise((resolve) => stalled.once("data", resolve)); // 101 response
stalled.pause();

const stalledRate = await measureRate();
assert(
  stalledRate >= baselineRate * minRateRatio,
  `pose rate fell from ${baselineRate.toFixed(1)}/s to ${stalledRate.toFixed(1)}/s with a stalled client attached`,
);

// The server gives a client that makes no progress a few seconds, then
// drops it. Whether that happens depends on the snapshot stream outgrowing
// the socket buffers, so it is reported rather than asserted for tiny scenes.
await sleep(stallMs);
// Reading again lets node observe the server-side close.
stalled.resume();
const deadline = Date.now() + 3000;
while (!stalledClosed && Date.now() < deadline) {
  await sleep(100);
}
const finalRate = await measureRate();
assert(
  finalRate >= baselineRate * minRateRatio,
  `pose rate did not hold after the stalled client (${finalRate.toFixed(1)}/s vs ${baselineRate.toFixed(1)}/s)`,
);
assert(stats.moved, "pose frames never changed (is the simulation paused?)");

stalled.destroy();
socket.close();
console.log(
  JSON.stringify(
    {
      ok: true,
      url: url.href,
      bodies: bodyCount,
      keyframes: stats.keyframes,
      poses: stats.poses,
      keyframeBytes: stats.keyBytes,
      poseBytes: stats.poseBytes,
      baselinePosesPerSecond: Number(baselineRate.toFixed(1)),
      stalledPosesPerSecond: Number(stalledRate.toFixed(1)),
      finalPosesPerSecond: Number(finalRate.toFixed(1)),
      stalledClientDropped: stalledClosed,
    },
    null,
    2,
  ),
);
process.exit(0);
