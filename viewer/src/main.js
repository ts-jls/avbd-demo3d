import "./styles.css";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { makeSampleSnapshot, SHAPES } from "./samples.js";

const canvas = document.getElementById("renderer-canvas");
const sampleSelect = document.getElementById("sample-scene");
const nativeSceneSelect = document.getElementById("native-scene");
const nativeBackendSelect = document.getElementById("native-backend");
const nativeLoadButton = document.getElementById("native-load");
const nativePauseButton = document.getElementById("native-pause");
const nativeStepButton = document.getElementById("native-step");
const nativeResetButton = document.getElementById("native-reset");
const sceneControls = document.getElementById("scene-controls");
const debugToggleButton = document.getElementById("debug-toggle");
const debugPanel = document.getElementById("debug-panel");
const debugMetrics = document.getElementById("debug-metrics");
const copyMetricsButton = document.getElementById("copy-metrics");
const hud = {
  mode: document.getElementById("viewer-mode"),
  status: document.getElementById("connection-status"),
  scene: document.getElementById("scene-name"),
  frame: document.getElementById("frame-number"),
  bodies: document.getElementById("body-count"),
  batches: document.getElementById("batch-count"),
  shapes: document.getElementById("shape-counts"),
  fps: document.getElementById("render-fps"),
  dropped: document.getElementById("dropped-frames"),
  snapshotSize: document.getElementById("snapshot-size"),
  parseMs: document.getElementById("parse-ms"),
  applyMs: document.getElementById("apply-ms"),
  renderMs: document.getElementById("render-ms"),
  wsKbps: document.getElementById("ws-kbps"),
  interaction: document.getElementById("interaction-status"),
  bridgeUrl: document.getElementById("bridge-url"),
};

// Sliders that belong to one scene. Each sends a bridge command as it moves
// and goes back to the scene's starting value when the scene is loaded or
// reset. `scale` converts the slider's unit to the command's.
const frictionControl = {
  id: "surface-friction",
  label: "Friction",
  command: "surfaceFriction",
  min: 0,
  max: 1.5,
  step: 0.05,
  value: 0.6,
  text: (mu) => `\u03bc ${mu.toFixed(2)}`,
};
const beltControl = (value) => ({
  id: "belt-speed",
  label: "Belt",
  command: "beltSpeed",
  min: -4,
  max: 4,
  step: 0.1,
  value,
  text: (speed) => `${speed.toFixed(1)} m/s`,
});
const panControls = (frequency, millimetres) => [
  {
    id: "pan-frequency",
    label: "Shake",
    command: "vibrationFrequency",
    min: 0,
    max: 8,
    step: 0.1,
    value: frequency,
    text: (hertz) => `${hertz.toFixed(1)} Hz`,
  },
  {
    id: "pan-amplitude",
    label: "Stroke",
    command: "vibrationAmplitude",
    min: 0,
    max: 50,
    step: 1,
    value: millimetres,
    scale: 0.001,
    text: (mm) => `\u00b1${mm.toFixed(0)} mm`,
  },
];
const SCENE_CONTROLS = {
  "Friction Tilt Ramp": [
    {
      id: "ramp-angle",
      label: "Ramp",
      command: "rampAngle",
      min: 0,
      max: 60,
      step: 0.5,
      value: 0,
      // tan(angle) is the friction coefficient below which a box must slide.
      text: (degrees) =>
        `${degrees.toFixed(1)}\u00b0  slides if \u03bc < ${Math.tan((degrees * Math.PI) / 180).toFixed(2)}`,
    },
  ],
  "Conveyor Belt": [beltControl(1.5), frictionControl],
  "Vibratory Pan": [...panControls(5, 20), frictionControl],
  "Moving Surface Check": [beltControl(0), ...panControls(4, 0)],
};
let controlsScene = null;
let activeControls = [];

function resetSceneControls() {
  for (const { control, input, readout } of activeControls) {
    input.value = String(control.value);
    readout.textContent = control.text(control.value);
  }
}

function syncSceneControls(sceneName) {
  if (sceneName === controlsScene) {
    return;
  }
  controlsScene = sceneName;
  const controls = SCENE_CONTROLS[sceneName] ?? [];
  sceneControls.replaceChildren();
  activeControls = controls.map((control) => {
    const label = document.createElement("label");
    label.htmlFor = control.id;
    label.textContent = control.label;
    const input = document.createElement("input");
    input.type = "range";
    input.id = control.id;
    input.dataset.testid = control.id;
    input.min = String(control.min);
    input.max = String(control.max);
    input.step = String(control.step);
    const readout = document.createElement("strong");
    readout.id = `${control.id}-readout`;
    readout.dataset.testid = readout.id;
    input.addEventListener("input", () => {
      const value = Number(input.value);
      readout.textContent = control.text(value);
      sendCommand(control.command, value * (control.scale ?? 1));
    });
    const group = document.createElement("span");
    group.className = "scene-control";
    group.append(label, input, readout);
    sceneControls.append(group);
    return { control, input, readout };
  });
  sceneControls.hidden = controls.length === 0;
  resetSceneControls();
}

const pageUrl = new URL(window.location.href);
const bridgeUrl = pageUrl.searchParams.get("ws") ?? "ws://127.0.0.1:8765";
const initialSample = pageUrl.searchParams.get("sample");
const snapshotMode = pageUrl.searchParams.get("snapshot") ?? "binary";
const bridgeTextDecoder = new TextDecoder();

const renderer = new THREE.WebGLRenderer({ antialias: true, canvas });
renderer.domElement.tabIndex = 0;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
// Shadow casters only move when a snapshot is applied, so the shadow pass is
// requested there instead of running on every display frame.
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.needsUpdate = true;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x17202c);
scene.fog = new THREE.Fog(0x17202c, 28, 90);

// An environment map is what makes smooth PBR materials (the marbles'
// clearcoat especially) actually look glassy — bare analytic lights give
// them nothing to reflect. RoomEnvironment is procedural, no asset needed.
{
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.5;
  pmrem.dispose();
}

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 300);
camera.up.set(0, 0, 1);
camera.position.set(9, -14, 8);
camera.lookAt(0, 0, 2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 2);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

const ambient = new THREE.HemisphereLight(0xcbd8ff, 0x3b2f28, 1.6);
scene.add(ambient);

const sun = new THREE.DirectionalLight(0xffffff, 2.8);
sun.position.set(9, -8, 16);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -26;
sun.shadow.camera.right = 26;
sun.shadow.camera.top = 26;
sun.shadow.camera.bottom = -26;
sun.shadow.camera.near = 1;
sun.shadow.camera.far = 60;
scene.add(sun);
scene.add(sun.target);

// The shadow frustum follows the dynamic bodies: a fixed box wastes most of
// the map on small scenes and clips large ones. Refit only when the bodies
// leave the current box or it has become far too large, since every refit
// shifts the shadow texels.
const sunDirection = new THREE.Vector3(9, -8, 16).normalize();
const shadowFit = { center: new THREE.Vector3(0, 0, 2), radius: 26, valid: false };
let shadowFitCountdown = 0;

function fitShadowFrustum(bodies, force) {
  let minX = Infinity, minY = Infinity, minZ = 0;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let any = false;
  for (let i = 0; i < bodies.length; i += 1) {
    const body = bodies[i];
    if (!body.position) {
      continue;
    }
    // Static props count too so they keep their shadows; ground slabs and
    // walls are skipped or they would stretch the box over the whole floor.
    if (!body.dynamic) {
      const size = body.size;
      if (!size || size[0] > 20 || size[1] > 20 || size[2] > 20) {
        continue;
      }
    }
    const p = body.position;
    if (!(Math.abs(p[0]) < 1e4 && Math.abs(p[1]) < 1e4 && Math.abs(p[2]) < 1e4)) {
      continue; // ignore bodies that fell out of the world
    }
    any = true;
    // Pad by the body's own bounding radius so large bodies are not clipped.
    const s = body.size;
    const r = s ? Math.sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) * 0.5 : 0.5;
    if (p[0] - r < minX) minX = p[0] - r;
    if (p[0] + r > maxX) maxX = p[0] + r;
    if (p[1] - r < minY) minY = p[1] - r;
    if (p[1] + r > maxY) maxY = p[1] + r;
    if (p[2] - r < minZ) minZ = p[2] - r;
    if (p[2] + r > maxZ) maxZ = p[2] + r;
  }
  if (!any) {
    return;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
  const needed = Math.max(6, Math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5 + 2);
  if (!force && shadowFit.valid) {
    const ox = cx - shadowFit.center.x, oy = cy - shadowFit.center.y, oz = cz - shadowFit.center.z;
    const offset = Math.sqrt(ox * ox + oy * oy + oz * oz);
    const fits = offset + needed <= shadowFit.radius;
    const oversized = needed * 3 < shadowFit.radius;
    if (fits && !oversized) {
      return;
    }
  }
  const radius = needed * 1.35; // slack so slow spreading does not refit every time
  shadowFit.center.set(cx, cy, cz);
  shadowFit.radius = radius;
  shadowFit.valid = true;
  const distance = radius * 2 + 10;
  sun.target.position.copy(shadowFit.center);
  sun.position.copy(shadowFit.center).addScaledVector(sunDirection, distance);
  sun.target.updateMatrixWorld();
  const shadowCamera = sun.shadow.camera;
  shadowCamera.left = -radius;
  shadowCamera.right = radius;
  shadowCamera.top = radius;
  shadowCamera.bottom = -radius;
  shadowCamera.near = 1;
  shadowCamera.far = distance + radius * 2;
  shadowCamera.updateProjectionMatrix();
  renderer.shadowMap.needsUpdate = true;
}

const grid = new THREE.GridHelper(48, 48, 0x6d7780, 0x3c4650);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.002;
scene.add(grid);

const materials = [
  new THREE.MeshStandardMaterial({ color: 0x9ba3a7, roughness: 0.72, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0x7d94b6, roughness: 0.62, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0x8d928f, roughness: 0.75, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0xb35b57, roughness: 0.58, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0x72a06e, roughness: 0.6, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0xc0a45d, roughness: 0.6, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0x6baeb0, roughness: 0.55, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0x9f77b8, roughness: 0.58, metalness: 0.0 }),
  new THREE.MeshStandardMaterial({ color: 0xb07f58, roughness: 0.62, metalness: 0.0 }),
];

const geometries = {
  [SHAPES.BOX]: new THREE.BoxGeometry(1, 1, 1),
  [SHAPES.SPHERE]: new THREE.SphereGeometry(0.5, 32, 16),
  [SHAPES.CYLINDER]: new THREE.CylinderGeometry(0.5, 0.5, 1, 32),
  [SHAPES.CAPSULE]: new THREE.CapsuleGeometry(0.5, 1, 10, 24),
};
geometries[SHAPES.CYLINDER].rotateX(Math.PI / 2);
geometries[SHAPES.CAPSULE].rotateX(Math.PI / 2);

// Sphere tessellation by batch size. A big pour is thousands of spheres a few
// pixels across, drawn twice (colour and shadow); 960 triangles each is what
// makes the viewer, not the solver, the frame-rate limit.
const sphereLods = [
  { maxCount: 600, geometry: geometries[SHAPES.SPHERE] },
  { maxCount: 4000, geometry: new THREE.SphereGeometry(0.5, 20, 12) },
  { maxCount: 12000, geometry: new THREE.SphereGeometry(0.5, 14, 8) },
  { maxCount: Infinity, geometry: new THREE.SphereGeometry(0.5, 10, 6) },
];

function sphereGeometryFor(count) {
  for (const lod of sphereLods) {
    if (count <= lod.maxCount) {
      return lod.geometry;
    }
  }
  return geometries[SHAPES.SPHERE];
}

// ---- Marble shading for dynamic spheres ----------------------------------
// Each instance carries a seed derived from its body id; the fragment shader
// swirls a domain-warped fbm in object space and picks a palette from the
// seed, so every sphere is a stable, unique glassy marble at zero CPU cost.

const marbleToggle = document.getElementById("marble-toggle");

function marbleEnabled() {
  return marbleToggle ? marbleToggle.checked : true;
}

function makeMarbleMaterial() {
  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.1,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.07,
    envMapIntensity: 1.6,
  });
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
attribute float marbleSeed;
varying float vMarbleSeed;
varying vec3 vMarblePos;`,
      )
      .replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
vMarbleSeed = marbleSeed;
vMarblePos = position;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
varying float vMarbleSeed;
varying vec3 vMarblePos;

float marbleHash(vec3 p) {
  return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123);
}

float marbleNoise(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = marbleHash(i);
  float n100 = marbleHash(i + vec3(1.0, 0.0, 0.0));
  float n010 = marbleHash(i + vec3(0.0, 1.0, 0.0));
  float n110 = marbleHash(i + vec3(1.0, 1.0, 0.0));
  float n001 = marbleHash(i + vec3(0.0, 0.0, 1.0));
  float n101 = marbleHash(i + vec3(1.0, 0.0, 1.0));
  float n011 = marbleHash(i + vec3(0.0, 1.0, 1.0));
  float n111 = marbleHash(i + vec3(1.0, 1.0, 1.0));
  return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
             mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}

float marbleFbm(vec3 p) {
  float value = 0.0;
  float amplitude = 0.55;
  for (int i = 0; i < 4; i++) {
    value += amplitude * marbleNoise(p);
    p = p * 2.07 + vec3(11.31);
    amplitude *= 0.5;
  }
  return value;
}

vec3 marbleHsl(float h, float s, float l) {
  vec3 rgb = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
  return l + s * (rgb - 0.5) * (1.0 - abs(2.0 * l - 1.0));
}

float marbleClearMask = 0.0;`,
      )
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
{
  vec3 mp = vMarblePos * 7.0 + vec3(vMarbleSeed * 191.7, vMarbleSeed * 67.3, vMarbleSeed * 23.9);
  float warp = marbleFbm(mp * 0.85);
  float veins = marbleFbm(mp + vec3(warp * 3.4, warp * 2.6, warp * 3.0));
  float hueA = fract(vMarbleSeed * 7.13);
  float hueB = fract(hueA + 0.32 + 0.25 * fract(vMarbleSeed * 3.71));
  // Lightness sits low because the scene lights + ACES push diffuse hard
  // toward white — these land saturated AFTER tonemapping.
  vec3 colA = marbleHsl(hueA, 0.95, 0.3);
  vec3 colB = marbleHsl(hueB, 0.9, 0.4);
  vec3 marble = mix(colA, colB, smoothstep(0.28, 0.72, veins));
  marble = mix(marble, vec3(0.85), smoothstep(0.82, 0.96, veins) * 0.7);
  // Clear-glass windows: dark hue-tinted, mirror-smooth patches that catch
  // the environment reflection instead of scattering it.
  marbleClearMask = smoothstep(0.42, 0.6, marbleFbm(mp * 0.55 + vec3(37.7, 11.3, 53.1)));
  vec3 glassTint = marbleHsl(hueA, 0.95, 0.06);
  diffuseColor.rgb = mix(marble, glassTint, marbleClearMask * 0.97);
}`,
      )
      .replace(
        "#include <roughnessmap_fragment>",
        `#include <roughnessmap_fragment>
roughnessFactor = mix(roughnessFactor, 0.02, marbleClearMask);`,
      );
  };
  return material;
}

const marbleMaterial = makeMarbleMaterial();

function marbleSeedForBody(bodyId) {
  return ((Math.imul(bodyId | 0, 2654435761) >>> 0) % 100000) / 100000;
}

const batches = new Map();
const ZERO_POSITION = [0, 0, 0];
const IDENTITY_ROTATION = [0, 0, 0, 1];
const UNIT_SIZE = [1, 1, 1];
const tempColor = new THREE.Color();
const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
const dragPlane = new THREE.Plane();
const dragPlaneNormal = new THREE.Vector3();
const dragPoint = new THREE.Vector3();
const dragLocalPoint = new THREE.Vector3();
const dragBodyPosition = new THREE.Vector3();
const dragBodyQuaternion = new THREE.Quaternion();
const worldUp = new THREE.Vector3(0, 0, 1);
const flyForward = new THREE.Vector3();
const flyRight = new THREE.Vector3();
const flyMove = new THREE.Vector3();
const flyLookTarget = new THREE.Vector3();
let currentSnapshot = makeSampleSnapshot("pyramid");
let frameCounter = 0;
let droppedFrames = 0;
let lastSnapshotBytes = 0;
let lastFpsTime = performance.now();
let framesThisSecond = 0;
let latestNativeSnapshot = null;
// A binary keyframe is never dropped in favour of a later pose frame: pose
// frames only make sense against the keyframe that defines their layout.
let latestNativeKeyframe = null;
// Last decoded binary keyframe; pose frames update its bodies in place.
let binaryLayout = null;
let socket = null;
let reconnectTimer = 0;
let reconnectAttempts = 0;
let nativeConnected = false;
let nativePaused = false;
let lastError = "";
let renderFps = 0;
let renderMs = 0;
let parseMs = 0;
let applyMs = 0;
let wsKbps = 0;
let websocketBytesThisSecond = 0;
let websocketMessageCount = 0;
let lastShapeCounts = {};
let lastFramedSignature = "";
let shadowFitScene = null;
let bodyById = new Map();
// Grouping of bodies into instanced batches, reused while the body list
// (same array, updated in place by pose frames) and render options hold.
let groupCache = null;
let skinEpoch = 0;
let latestNativeMetricsText = "";
let latestSnapshotMode = "json";
let activeDrag = null;
let pendingDragTarget = null;
let dragCommandQueued = false;
let flyNavigationActive = false;
let flyPointerId = null;
let flyYaw = 0;
let flyPitch = 0;
let flyTargetYaw = 0;
let flyTargetPitch = 0;
let previousAnimationTime = performance.now();

const flyKeys = new Set();
const flyLookSensitivity = 0.0025;
const flyLookDamping = 28.0;
let flyMoveSpeed = 8.0;
const flyMinMoveSpeed = 0.5;
const flyMaxMoveSpeed = 120.0;
const flyFastMultiplier = 4.0;

const reconnectDelayMs = 1500;

function materialFor(body) {
  if (!body.dynamic) {
    return 0;
  }
  return Math.abs(body.material ?? 1) % materials.length;
}

function batchKey(shape, materialIndex) {
  return `${shape}:${materialIndex}`;
}

function disposeBatch(mesh) {
  scene.remove(mesh);
  if (mesh.userData.marbleSeeds) {
    mesh.geometry.dispose(); // per-batch clone carrying the seed attribute
  }
  mesh.dispose();
}

function clearBatches() {
  for (const mesh of batches.values()) {
    disposeBatch(mesh);
  }
  batches.clear();
  renderer.shadowMap.needsUpdate = true;
  removeClothOverlay();
  for (const name of [...meshSkins.keys()]) {
    removeMeshSkin(name);
  }
}

// Scenes whose sphere particles form a cloth grid, keyed by scene name. The
// particles are skinned as a deforming sheet instead of rendered as spheres;
// ids ascend in creation order, which the scene builds x-major.
const clothGrids = {
  Cloth: { width: 30, depth: 30, maxParticleDiameter: 0.3 },
};
let clothOverlay = null;

// Smooth vertex normals plus bounding sphere for a deforming indexed mesh.
// BufferGeometry.computeVertexNormals builds Vector3s per triangle; this is
// the same area-weighted result over the raw arrays, and it runs for every
// skin on every snapshot.
function refreshDeformedGeometry(geometry) {
  const positions = geometry.attributes.position.array;
  const index = geometry.index.array;
  let normalAttribute = geometry.attributes.normal;
  if (!normalAttribute || normalAttribute.array.length !== positions.length) {
    normalAttribute = new THREE.BufferAttribute(new Float32Array(positions.length), 3).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("normal", normalAttribute);
  }
  const normals = normalAttribute.array;
  normals.fill(0);
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t] * 3, b = index[t + 1] * 3, c = index[t + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const e1x = positions[b] - ax, e1y = positions[b + 1] - ay, e1z = positions[b + 2] - az;
    const e2x = positions[c] - ax, e2y = positions[c + 1] - ay, e2z = positions[c + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < normals.length; i += 3) {
    const nx = normals[i], ny = normals[i + 1], nz = normals[i + 2];
    const length = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (length > 0) {
      const inv = 1 / length;
      normals[i] = nx * inv; normals[i + 1] = ny * inv; normals[i + 2] = nz * inv;
    }
    const px = positions[i], py = positions[i + 1], pz = positions[i + 2];
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
    if (pz < minZ) minZ = pz;
    if (pz > maxZ) maxZ = pz;
  }
  normalAttribute.needsUpdate = true;
  // three.js caches the bounding sphere at first raycast; a moving mesh must
  // refresh it or picking misses once it drifts from its spawn pose. The box
  // diagonal is a conservative radius.
  if (!geometry.boundingSphere) {
    geometry.boundingSphere = new THREE.Sphere();
  }
  if (positions.length === 0) {
    geometry.boundingSphere.center.set(0, 0, 0);
    geometry.boundingSphere.radius = 0;
    return;
  }
  geometry.boundingSphere.center.set((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5);
  const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
  geometry.boundingSphere.radius = Math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5;
}

function removeClothOverlay() {
  if (clothOverlay) {
    scene.remove(clothOverlay.mesh);
    clothOverlay.geometry.dispose();
    clothOverlay.mesh.material.dispose();
    clothOverlay = null;
  }
}

// Returns the set of body ids consumed by the cloth sheet (so the caller can
// skip instancing them), or null when the snapshot has no cloth.
function updateClothOverlay(snapshot, bodies) {
  const grid = clothGrids[snapshot?.scene];
  if (!grid) {
    removeClothOverlay();
    return null;
  }
  // Pose frames update the same body array in place, so the filtered and
  // sorted particle list stays valid until the array itself is replaced.
  const reuse = clothOverlay && clothOverlay.sourceBodies === bodies;
  const particles = reuse
    ? clothOverlay.particles
    : bodies.filter(
        (body) => body.dynamic && body.shape === SHAPES.SPHERE && (body.size?.[0] ?? 1) < grid.maxParticleDiameter,
      );
  if (particles.length !== grid.width * grid.depth) {
    removeClothOverlay();
    return null;
  }
  if (!reuse) {
    particles.sort((a, b) => a.id - b.id);
  }

  if (!clothOverlay || clothOverlay.count !== particles.length) {
    removeClothOverlay();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(particles.length * 3), 3).setUsage(THREE.DynamicDrawUsage),
    );
    const indices = [];
    for (let x = 0; x < grid.width - 1; x += 1) {
      for (let y = 0; y < grid.depth - 1; y += 1) {
        const a = x * grid.depth + y;
        const b = (x + 1) * grid.depth + y;
        const c = (x + 1) * grid.depth + y + 1;
        const d = x * grid.depth + y + 1;
        indices.push(a, b, c, a, c, d);
      }
    }
    geometry.setIndex(indices);
    const material = new THREE.MeshStandardMaterial({
      color: 0xe8e2d2,
      roughness: 0.9,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    scene.add(mesh);
    clothOverlay = { mesh, geometry, count: particles.length };
  }

  const positions = clothOverlay.geometry.attributes.position;
  for (let i = 0; i < particles.length; i += 1) {
    const p = particles[i].position ?? [0, 0, 0];
    positions.setXYZ(i, p[0], p[1], p[2]);
  }
  positions.needsUpdate = true;
  refreshDeformedGeometry(clothOverlay.geometry);
  if (!reuse) {
    clothOverlay.sourceBodies = bodies;
    clothOverlay.particles = particles;
    clothOverlay.bodyIds = particles.map((body) => body.id);
    clothOverlay.bodyIdSet = new Set(clothOverlay.bodyIds);
  }
  return clothOverlay.bodyIdSet;
}

// ---- Imported mesh skins -------------------------------------------------
// An imported mesh becomes a particle lattice in the solver (built server
// side); the original triangle mesh renders as a skin whose vertices follow
// their bound particles: v = sum_k w_k * (p_k + rotate(q_k, offset_k)).

const meshFileInput = document.getElementById("mesh-file");
const meshModeSelect = document.getElementById("mesh-mode");
const meshSizeInput = document.getElementById("mesh-size");
const meshImportButton = document.getElementById("mesh-import");

const meshSkins = new Map(); // reply name -> skin record
const pendingMeshImports = new Map(); // reply name -> { indices, vertexCount }
let meshImportCounter = 0;

function parseObj(text) {
  const positions = [];
  const indices = [];
  for (const rawLine of text.split("\n")) {
    const line = rawLine.trim();
    if (line.startsWith("v ")) {
      const parts = line.split(/\s+/);
      positions.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
    } else if (line.startsWith("f ")) {
      const refs = line
        .split(/\s+/)
        .slice(1)
        .map((token) => {
          const idx = parseInt(token.split("/")[0], 10);
          return idx < 0 ? positions.length / 3 + idx : idx - 1;
        })
        .filter((idx) => Number.isInteger(idx) && idx >= 0);
      for (let k = 2; k < refs.length; k += 1) {
        indices.push(refs[0], refs[k - 1], refs[k]);
      }
    }
  }
  return { positions, indices };
}

async function importMeshFile() {
  const file = meshFileInput.files?.[0];
  if (!file) {
    hud.status.textContent = "Pick an .obj file first";
    return;
  }
  if (!nativeConnected || !socket || socket.readyState !== WebSocket.OPEN) {
    hud.status.textContent = "Bridge not connected";
    return;
  }
  const parsed = parseObj(await file.text());
  const vertexCount = parsed.positions.length / 3;
  if (vertexCount < 3 || parsed.indices.length < 3) {
    hud.status.textContent = "OBJ parse failed (no v/f data)";
    return;
  }
  if (vertexCount > 50000) {
    hud.status.textContent = `OBJ too dense (${vertexCount} verts, max 50k)`;
    return;
  }

  // OBJ files are y-up; the sim is z-up: (x, y, z) -> (x, -z, y). Then center
  // on the origin and scale the largest dimension to the requested size.
  const mn = [Infinity, Infinity, Infinity];
  const mx = [-Infinity, -Infinity, -Infinity];
  const verts = new Float32Array(parsed.positions.length);
  for (let i = 0; i < vertexCount; i += 1) {
    const x = parsed.positions[i * 3];
    const y = -parsed.positions[i * 3 + 2];
    const z = parsed.positions[i * 3 + 1];
    verts[i * 3] = x;
    verts[i * 3 + 1] = y;
    verts[i * 3 + 2] = z;
    mn[0] = Math.min(mn[0], x); mn[1] = Math.min(mn[1], y); mn[2] = Math.min(mn[2], z);
    mx[0] = Math.max(mx[0], x); mx[1] = Math.max(mx[1], y); mx[2] = Math.max(mx[2], z);
  }
  const targetSize = Math.max(0.2, parseFloat(meshSizeInput.value) || 2);
  const maxDim = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 1e-6);
  const scale = targetSize / maxDim;
  const center = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
  for (let i = 0; i < vertexCount; i += 1) {
    verts[i * 3] = (verts[i * 3] - center[0]) * scale;
    verts[i * 3 + 1] = (verts[i * 3 + 1] - center[1]) * scale;
    verts[i * 3 + 2] = (verts[i * 3 + 2] - center[2]) * scale;
  }

  meshImportCounter += 1;
  const name = `import${meshImportCounter}`;
  const dropX = ((meshImportCounter - 1) % 5 - 2) * 0.9;
  pendingMeshImports.set(name, {
    indices: parsed.indices,
    vertexCount,
    mode: meshModeSelect.value,
  });
  socket.send(
    JSON.stringify({
      type: "command",
      command: "importMesh",
      name,
      mode: meshModeSelect.value,
      spacing: targetSize / 7,
      scale: 1,
      position: [dropX, 0, targetSize * 0.5 + 2.5],
      vertices: Array.from(verts),
      triangles: parsed.indices,
    }),
  );
  hud.status.textContent = `Importing ${file.name} (${vertexCount} verts)...`;
}

function removeMeshSkin(name) {
  const skin = meshSkins.get(name);
  if (!skin) {
    return;
  }
  scene.remove(skin.mesh);
  skin.geometry.dispose();
  skin.mesh.material.dispose();
  meshSkins.delete(name);
  skinEpoch += 1;
}

function handleMeshImportReply(message) {
  const pending = pendingMeshImports.get(message.name);
  pendingMeshImports.delete(message.name);
  if (!message.ok || !pending) {
    hud.status.textContent = `Mesh import failed: ${message.error ?? "no pending import"}`;
    return;
  }

  const vertexCount = pending.vertexCount;
  const bindIdx = new Int32Array(vertexCount * 4).fill(-1);
  const bindData = new Float32Array(vertexCount * 16); // w, ox, oy, oz per slot
  message.bindings.forEach((list, v) => {
    list.slice(0, 4).forEach((b, k) => {
      bindIdx[v * 4 + k] = b[0];
      const o = (v * 4 + k) * 4;
      bindData[o] = b[1];
      bindData[o + 1] = b[2];
      bindData[o + 2] = b[3];
      bindData[o + 3] = b[4];
    });
  });

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.BufferAttribute(new Float32Array(vertexCount * 3), 3).setUsage(THREE.DynamicDrawUsage),
  );
  geometry.setIndex(pending.indices);
  const material = new THREE.MeshStandardMaterial({
    color: pending.mode === "rigid" ? 0x9fb6cd : 0xd9a066,
    roughness: 0.75,
    metalness: 0.05,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.userData.meshSkinName = message.name;
  scene.add(mesh);

  skinEpoch += 1;
  meshSkins.set(message.name, {
    mesh,
    geometry,
    vertexCount,
    particleIds: message.particleIds,
    bodyIdSet: new Set(message.particleIds),
    bindIdx,
    bindData,
    particleScratch: new Float32Array(message.particleIds.length * 7),
    // The reply travels on the reliable queue and can arrive before the
    // snapshot that first contains the new particles.
    seen: false,
    unseenSnapshots: 0,
  });
  hud.status.textContent = `Imported ${message.name}: ${message.particleIds.length} particles`;
}

// Called after bodyById is rebuilt each snapshot: deform every skin from its
// particles, and drop skins whose particles left the scene (scene reload).
function updateMeshSkins() {
  for (const [name, skin] of [...meshSkins]) {
    const pp = skin.particleScratch;
    let missing = false;
    for (let i = 0; i < skin.particleIds.length; i += 1) {
      const body = bodyById.get(skin.particleIds[i]);
      if (!body) {
        missing = true;
        break;
      }
      const o = i * 7;
      pp[o] = body.position[0];
      pp[o + 1] = body.position[1];
      pp[o + 2] = body.position[2];
      pp[o + 3] = body.rotation[0];
      pp[o + 4] = body.rotation[1];
      pp[o + 5] = body.rotation[2];
      pp[o + 6] = body.rotation[3];
    }
    if (missing) {
      // Not in a snapshot yet: wait for it rather than deleting a skin that
      // was only just created. Give up if the particles never show up.
      if (!skin.seen && (skin.unseenSnapshots += 1) < 240) {
        continue;
      }
      removeMeshSkin(name);
      continue;
    }
    skin.seen = true;

    const positions = skin.geometry.attributes.position;
    const skinPositions = positions.array;
    for (let v = 0; v < skin.vertexCount; v += 1) {
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < 4; k += 1) {
        const pi = skin.bindIdx[v * 4 + k];
        if (pi < 0) {
          break;
        }
        const d = (v * 4 + k) * 4;
        const w = skin.bindData[d];
        const ox = skin.bindData[d + 1];
        const oy = skin.bindData[d + 2];
        const oz = skin.bindData[d + 3];
        const o = pi * 7;
        const qx = pp[o + 3], qy = pp[o + 4], qz = pp[o + 5], qw = pp[o + 6];
        const tx = 2 * (qy * oz - qz * oy);
        const ty = 2 * (qz * ox - qx * oz);
        const tz = 2 * (qx * oy - qy * ox);
        x += w * (pp[o] + ox + qw * tx + (qy * tz - qz * ty));
        y += w * (pp[o + 1] + oy + qw * ty + (qz * tx - qx * tz));
        z += w * (pp[o + 2] + oz + qw * tz + (qx * ty - qy * tx));
      }
      skinPositions[v * 3] = x;
      skinPositions[v * 3 + 1] = y;
      skinPositions[v * 3 + 2] = z;
    }
    positions.needsUpdate = true;
    refreshDeformedGeometry(skin.geometry);
  }
}

function meshSkinBodyIdAt(skin, hit) {
  if (!hit.face) {
    return undefined;
  }
  const pi = skin.bindIdx[hit.face.a * 4];
  return pi >= 0 ? skin.particleIds[pi] : undefined;
}

function isMeshSkinParticle(bodyId) {
  for (const skin of meshSkins.values()) {
    if (skin.bodyIdSet.has(bodyId)) {
      return true;
    }
  }
  return false;
}

meshImportButton?.addEventListener("click", () => {
  importMeshFile().catch((error) => {
    hud.status.textContent = `Mesh import error: ${error.message}`;
  });
});

marbleToggle?.addEventListener("change", () => {
  clearBatches();
  if (currentSnapshot) {
    applySnapshot(currentSnapshot, lastSnapshotBytes);
  }
});

function buildBatch(shape, materialIndex, count) {
  // Dynamic spheres render as procedural marbles: their own geometry clone
  // carries a per-instance seed attribute the shader patterns from.
  if (shape === SHAPES.SPHERE && materialIndex !== 0 && marbleEnabled()) {
    const geometry = sphereGeometryFor(count).clone();
    const seeds = new THREE.InstancedBufferAttribute(new Float32Array(count), 1);
    seeds.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("marbleSeed", seeds);
    const mesh = new THREE.InstancedMesh(geometry, marbleMaterial, count);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.userData.marbleSeeds = seeds;
    scene.add(mesh);
    return mesh;
  }
  const geometry = shape === SHAPES.SPHERE ? sphereGeometryFor(count) : (geometries[shape] ?? geometries[SHAPES.BOX]);
  const material = materials[materialIndex] ?? materials[1];
  const mesh = new THREE.InstancedMesh(geometry, material, count);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  scene.add(mesh);
  return mesh;
}

function shapeScale(body) {
  const size = body.size ?? [1, 1, 1];
  if (body.shape === SHAPES.CAPSULE) {
    return [body.radius * 2, body.radius * 2, Math.max(0.001, size[2] * 0.5)];
  }
  return size;
}

function boundsForBodies(bodies) {
  const dynamicBodies = bodies.filter((body) => body.dynamic);
  const frameBodies = dynamicBodies.length > 0 ? dynamicBodies : bodies;
  if (frameBodies.length === 0) {
    return null;
  }

  const min = new THREE.Vector3(Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY);
  const max = new THREE.Vector3(Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY);
  for (const body of frameBodies) {
    const position = body.position ?? [0, 0, 0];
    const scale = shapeScale(body);
    const half = new THREE.Vector3(
      Math.max(0.05, scale[0] * 0.5),
      Math.max(0.05, scale[1] * 0.5),
      Math.max(0.05, scale[2] * 0.5),
    );
    const center = new THREE.Vector3(position[0], position[1], position[2]);
    min.min(center.clone().sub(half));
    max.max(center.clone().add(half));
  }
  return { min, max };
}

function frameSnapshot(snapshot, bodies) {
  // Re-frame only when the scene changes; body-count changes (mesh imports,
  // spawned bodies) must not yank the camera away from the user.
  const signature = snapshot?.scene ?? "";
  if (signature === lastFramedSignature) {
    return;
  }
  const bounds = boundsForBodies(bodies);
  if (!bounds) {
    return;
  }

  const center = bounds.min.clone().add(bounds.max).multiplyScalar(0.5);
  const size = bounds.max.clone().sub(bounds.min);
  const radius = Math.max(2.0, size.length() * 0.5);
  const fovRadians = THREE.MathUtils.degToRad(camera.fov);
  const distance = Math.max(6.0, (radius / Math.tan(fovRadians * 0.5)) * 1.35);
  const viewDirection = new THREE.Vector3(0.75, -1.0, 0.55).normalize();

  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(viewDirection, distance);
  camera.near = Math.max(0.02, distance / 500);
  camera.far = Math.max(300, distance * 8);
  camera.updateProjectionMatrix();
  controls.update();
  // Fog tuned for small scenes swallows big ones whole when the framing
  // distance exceeds its range; keep it proportional to the view distance.
  if (scene.fog) {
    scene.fog.near = Math.max(28, distance * 1.5);
    scene.fog.far = Math.max(90, distance * 5.0);
  }
  lastFramedSignature = signature;
}

function summarizeShapes(bodies) {
  const counts = {};
  for (const body of bodies) {
    if (geometries[body.shape]) {
      counts[body.shape] = (counts[body.shape] ?? 0) + 1;
    }
  }
  return counts;
}

function formatShapeCounts(counts) {
  const entries = Object.entries(counts);
  if (entries.length === 0) {
    return "none";
  }
  return entries.map(([shape, count]) => `${shape}:${count}`).join(" ");
}

function applySnapshot(snapshot, snapshotBytes = 0) {
  const applyBegin = performance.now();
  const bodies = Array.isArray(snapshot?.bodies) ? snapshot.bodies : [];
  const clothIds = updateClothOverlay(snapshot, bodies);
  const marbles = marbleEnabled();
  const cacheHit = groupCache
    && groupCache.bodies === bodies
    && groupCache.skinEpoch === skinEpoch
    && groupCache.marbles === marbles
    && groupCache.cloth === Boolean(clothIds);
  if (!cacheHit) {
    const nextBodyById = new Map();
    const groups = new Map();
    for (const body of bodies) {
      if (!geometries[body.shape]) {
        continue;
      }
      nextBodyById.set(body.id, body);
      if (clothIds?.has(body.id)) {
        continue;
      }
      if (meshSkins.size > 0 && isMeshSkinParticle(body.id)) {
        continue;
      }
      // Marbles ignore the body material: one batch, per-instance seeds.
      const materialIndex = marbles && body.shape === SHAPES.SPHERE && body.dynamic ? 1 : materialFor(body);
      const key = batchKey(body.shape, materialIndex);
      let group = groups.get(key);
      if (!group) {
        group = { shape: body.shape, materialIndex, bodies: [], bodyIds: [] };
        groups.set(key, group);
      }
      group.bodies.push(body);
      group.bodyIds.push(body.id);
    }
    groupCache = {
      bodies,
      skinEpoch,
      marbles,
      cloth: Boolean(clothIds),
      groups,
      bodyById: nextBodyById,
      shapeCounts: summarizeShapes(bodies),
    };
  }
  const groups = groupCache.groups;
  bodyById = groupCache.bodyById;

  for (const [key, mesh] of batches.entries()) {
    const group = groups.get(key);
    // instanceMatrix.count is the allocated capacity; mesh.count is only how
    // many instances the last frame drew.
    if (!group || mesh.instanceMatrix.count < group.bodies.length) {
      disposeBatch(mesh);
      batches.delete(key);
    }
  }

  for (const [key, group] of groups.entries()) {
    let mesh = batches.get(key);
    if (!mesh) {
      // Headroom so a growing scene (pours, imports) does not rebuild the
      // batch every time a body is added.
      mesh = buildBatch(group.shape, group.materialIndex, Math.max(16, Math.ceil(group.bodies.length * 1.25)));
      batches.set(key, mesh);
    }

    // Static per-instance data only needs writing when the batch or its
    // membership changed.
    const membershipChanged = mesh.userData.group !== group;
    mesh.userData.group = group;
    mesh.count = group.bodies.length;
    mesh.userData.bodyIds = group.bodyIds;
    // Compose position/rotation/scale straight into the instance buffer;
    // going through Object3D costs several allocations and copies per body.
    const te = mesh.instanceMatrix.array;
    const capsule = group.shape === SHAPES.CAPSULE;
    for (let i = 0; i < group.bodies.length; i += 1) {
      const body = group.bodies[i];
      const p = body.position ?? ZERO_POSITION;
      const q = body.rotation ?? IDENTITY_ROTATION;
      const size = body.size ?? UNIT_SIZE;
      let sx = size[0], sy = size[1], sz = size[2];
      if (capsule) {
        sx = body.radius * 2;
        sy = sx;
        sz = Math.max(0.001, size[2] * 0.5);
      }
      const x = q[0], y = q[1], z = q[2], w = q[3];
      const x2 = x + x, y2 = y + y, z2 = z + z;
      const xx = x * x2, xy = x * y2, xz = x * z2;
      const yy = y * y2, yz = y * z2, zz = z * z2;
      const wx = w * x2, wy = w * y2, wz = w * z2;
      const o = i * 16;
      te[o] = (1 - (yy + zz)) * sx;
      te[o + 1] = (xy + wz) * sx;
      te[o + 2] = (xz - wy) * sx;
      te[o + 3] = 0;
      te[o + 4] = (xy - wz) * sy;
      te[o + 5] = (1 - (xx + zz)) * sy;
      te[o + 6] = (yz + wx) * sy;
      te[o + 7] = 0;
      te[o + 8] = (xz + wy) * sz;
      te[o + 9] = (yz - wx) * sz;
      te[o + 10] = (1 - (xx + yy)) * sz;
      te[o + 11] = 0;
      te[o + 12] = p[0];
      te[o + 13] = p[1];
      te[o + 14] = p[2];
      te[o + 15] = 1;
      if (!membershipChanged) {
        continue;
      }
      if (mesh.userData.marbleSeeds) {
        mesh.userData.marbleSeeds.setX(i, marbleSeedForBody(body.id));
      } else if (mesh.instanceColor) {
        tempColor.copy(materials[group.materialIndex].color);
        mesh.setColorAt(i, tempColor);
      }
    }
    if (membershipChanged && mesh.userData.marbleSeeds) {
      mesh.userData.marbleSeeds.needsUpdate = true;
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.boundingSphere = null;
    mesh.boundingBox = null;
    if (membershipChanged && mesh.instanceColor) {
      mesh.instanceColor.needsUpdate = true;
    }
  }

  updateMeshSkins();

  if (snapshot?.scene !== shadowFitScene) {
    shadowFitScene = snapshot?.scene;
    shadowFitCountdown = 0;
    fitShadowFrustum(bodies, true);
  } else if ((shadowFitCountdown -= 1) <= 0) {
    shadowFitCountdown = 6;
    fitShadowFrustum(bodies, false);
  }
  renderer.shadowMap.needsUpdate = true;

  currentSnapshot = snapshot;
  lastSnapshotBytes = snapshotBytes;
  lastShapeCounts = groupCache.shapeCounts;
  frameSnapshot(snapshot, bodies);
  hud.scene.textContent = snapshot.scene ?? "Unknown";
  syncSceneControls(snapshot.scene ?? null);
  hud.frame.textContent = String(snapshot.frame ?? 0);
  hud.bodies.textContent = String(bodies.length);
  hud.batches.textContent = String(batches.size);
  hud.shapes.textContent = formatShapeCounts(lastShapeCounts);
  hud.snapshotSize.textContent = `${(lastSnapshotBytes / 1024).toFixed(1)} KB`;
  applyMs = performance.now() - applyBegin;
  hud.applyMs.textContent = `${applyMs.toFixed(2)} ms`;
}

function updateSampleScene() {
  clearBatches();
  currentSnapshot = makeSampleSnapshot(sampleSelect.value, frameCounter);
  applySnapshot(currentSnapshot, JSON.stringify(currentSnapshot).length);
}

sampleSelect.addEventListener("change", updateSampleScene);
if (initialSample && sampleSelect.querySelector(`option[value="${CSS.escape(initialSample)}"]`)) {
  sampleSelect.value = initialSample;
}
hud.bridgeUrl.textContent = bridgeUrl.replace("ws://", "");
updateSampleScene();

function updateNativeControls() {
  nativeSceneSelect.disabled = !nativeConnected;
  nativeBackendSelect.disabled = !nativeConnected;
  nativeLoadButton.disabled = !nativeConnected;
  nativePauseButton.disabled = !nativeConnected;
  nativeStepButton.disabled = !nativeConnected;
  nativeResetButton.disabled = !nativeConnected;
  nativePauseButton.textContent = nativePaused ? "Play" : "Pause";
}

function buildMetricsReport() {
  const state = viewerState();
  const lines = [
    `Viewer mode: ${state.mode}`,
    `Viewer status: ${state.status}`,
    `Scene: ${state.scene}`,
    `Frame: ${state.frame}`,
    `Bodies: ${state.bodyCount}`,
    `Batches: ${state.batchCount}`,
    `Shapes: ${formatShapeCounts(state.shapeCounts)}`,
    `Render FPS: ${state.renderFps.toFixed(1)}`,
    `Dropped snapshots: ${state.droppedFrames}`,
    `Snapshot mode: ${state.snapshotMode}`,
    `Snapshot KB: ${(state.snapshotBytes / 1024).toFixed(1)}`,
    `WebSocket KB/s: ${state.webSocketKbps.toFixed(1)}`,
    `WebSocket messages: ${state.webSocketMessageCount}`,
    `JSON parse: ${state.parseMs.toFixed(2)} ms`,
    `Apply snapshot: ${state.applyMs.toFixed(2)} ms`,
    `Render: ${state.renderMs.toFixed(2)} ms`,
    `Native connected: ${state.nativeConnected ? "On" : "Off"}`,
    `Native paused: ${state.nativePaused ? "On" : "Off"}`,
    `Native backend selection: ${nativeBackendSelect.selectedOptions[0]?.textContent ?? "Server Default"}`,
    `Interaction: ${hud.interaction.textContent}`,
    `Bridge URL: ${state.bridgeUrl}`,
  ];
  if (latestNativeMetricsText) {
    lines.push("", "Native Metrics", latestNativeMetricsText.trim());
  }
  return `${lines.join("\n")}\n`;
}

function updateDebugMetrics() {
  debugMetrics.textContent = buildMetricsReport();
}

async function copyMetrics() {
  const text = buildMetricsReport();
  try {
    await navigator.clipboard.writeText(text);
    copyMetricsButton.textContent = "Copied";
    window.setTimeout(() => {
      copyMetricsButton.textContent = "Copy Metrics";
    }, 1200);
  } catch (error) {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.left = "-1000px";
    document.body.appendChild(textarea);
    textarea.focus();
    textarea.select();
    document.execCommand("copy");
    document.body.removeChild(textarea);
  }
}

function setSampleMode(statusText = "Sample scene") {
  endBrowserDrag(false);
  nativeConnected = false;
  nativePaused = false;
  latestNativeSnapshot = null;
  // The server sends a keyframe only to a new connection or on a layout
  // change, so the layout must survive while the socket stays open (the
  // test API can switch to a sample scene without disconnecting).
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    latestNativeKeyframe = null;
    binaryLayout = null;
  }
  hud.mode.textContent = "Sample";
  hud.status.textContent = statusText;
  updateNativeControls();
  updateSampleScene();
}

// Loading notice. The server accepts a connection before its GPU pipelines
// are built and sends nothing until they are, which takes several seconds on
// a first start; a scene change is quick but not instant on a large scene.
// The notice goes up when a wait begins and comes down with the first
// snapshot that ends it. `scene` names the scene being waited for, or is null
// when any snapshot will do.
const loadingOverlay = document.getElementById("loading-overlay");
const loadingTitle = document.getElementById("loading-title");
const loadingDetail = document.getElementById("loading-detail");
const LOADING_SHOW_DELAY_MS = 300; // a wait shorter than this shows nothing
let loadingWait = null;

function beginLoading(title, hint, scene = null) {
  endLoading();
  loadingWait = { title, hint, scene, began: performance.now(), showTimer: 0, tickTimer: 0 };
  const wait = loadingWait;
  wait.showTimer = setTimeout(() => {
    const tick = () => {
      const seconds = Math.floor((performance.now() - wait.began) / 1000);
      loadingDetail.textContent = seconds >= 2 ? `${wait.hint} ${seconds} s so far.` : wait.hint;
    };
    loadingTitle.textContent = wait.title;
    tick();
    loadingOverlay.hidden = false;
    wait.tickTimer = setInterval(tick, 1000);
  }, LOADING_SHOW_DELAY_MS);
}

function endLoading() {
  if (!loadingWait) {
    return;
  }
  clearTimeout(loadingWait.showTimer);
  clearInterval(loadingWait.tickTimer);
  loadingWait = null;
  loadingOverlay.hidden = true;
}

function loadingSnapshotArrived(snapshot) {
  if (loadingWait && (!loadingWait.scene || snapshot.scene === loadingWait.scene)) {
    endLoading();
  }
}

function sendCommand(command, value) {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return false;
  }
  socket.send(JSON.stringify({ type: "command", command, value }));
  return true;
}

function applyNativeBackendSelection() {
  const backend = nativeBackendSelect.value;
  if (!backend) {
    return true;
  }
  return sendCommand("physicsBackend", backend);
}

function shapeNameFromId(shapeId) {
  switch (shapeId) {
    case 0:
      return "box";
    case 1:
      return "sphere";
    case 2:
      return "capsule";
    case 3:
      return "cylinder";
    default:
      return "box";
  }
}

// Binary snapshot protocol v2 (see viewer_bridge.cpp). 32-byte header:
//   u32 magic, u32 version, u32 kind, u32 layoutId, u64 frame,
//   u32 bodyCount, u32 sceneBytes
// kind 0 = keyframe (scene name padded to 4 bytes, then 64 bytes per body),
// kind 1 = pose (28 bytes per body: position xyz + rotation xyzw, in the body
// order of the keyframe with the same layoutId).
const BINARY_SNAPSHOT_MAGIC = 0x53425641;
const BINARY_SNAPSHOT_HEADER_BYTES = 32;
const BINARY_KIND_KEYFRAME = 0;
const BINARY_KIND_POSE = 1;

function isBinarySnapshot(payload) {
  if (!(payload instanceof ArrayBuffer) || payload.byteLength < BINARY_SNAPSHOT_HEADER_BYTES) {
    return false;
  }
  return new DataView(payload).getUint32(0, true) === BINARY_SNAPSHOT_MAGIC;
}

function binarySnapshotKind(payload) {
  return new DataView(payload).getUint32(8, true);
}

// Returns the decoded snapshot, or null for a pose frame whose keyframe this
// viewer does not hold (the server follows up with a keyframe).
function decodeBinarySnapshot(payload) {
  const view = new DataView(payload);
  if (view.getUint32(0, true) !== BINARY_SNAPSHOT_MAGIC) {
    throw new Error("Invalid AVBD binary snapshot magic");
  }
  const version = view.getUint32(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported AVBD binary snapshot version ${version}`);
  }
  const kind = view.getUint32(8, true);
  const layoutId = view.getUint32(12, true);
  const frame = Number(view.getBigUint64(16, true));
  const bodyCount = view.getUint32(24, true);
  const sceneBytes = view.getUint32(28, true);
  let offset = BINARY_SNAPSHOT_HEADER_BYTES;

  if (kind === BINARY_KIND_POSE) {
    if (!binaryLayout || binaryLayout.layoutId !== layoutId || binaryLayout.bodies.length !== bodyCount) {
      return null;
    }
    if (payload.byteLength < offset + bodyCount * 28) {
      throw new Error("Truncated AVBD binary pose frame");
    }
    // Update the keyframe's bodies in place: no per-frame allocation, and
    // the unchanged array identity lets applySnapshot reuse its grouping.
    const poses = new Float32Array(payload, offset, bodyCount * 7);
    const bodies = binaryLayout.bodies;
    for (let i = 0, o = 0; i < bodyCount; i += 1, o += 7) {
      const body = bodies[i];
      const position = body.position;
      const rotation = body.rotation;
      position[0] = poses[o];
      position[1] = poses[o + 1];
      position[2] = poses[o + 2];
      rotation[0] = poses[o + 3];
      rotation[1] = poses[o + 4];
      rotation[2] = poses[o + 5];
      rotation[3] = poses[o + 6];
    }
    binaryLayout.frame = frame;
    return binaryLayout;
  }
  if (kind !== BINARY_KIND_KEYFRAME) {
    throw new Error(`Unknown AVBD binary snapshot kind ${kind}`);
  }

  const sceneName = bridgeTextDecoder.decode(new Uint8Array(payload, offset, sceneBytes));
  offset += (sceneBytes + 3) & ~3;
  if (payload.byteLength < offset + bodyCount * 64) {
    throw new Error("Truncated AVBD binary keyframe");
  }

  const bodies = [];
  for (let i = 0; i < bodyCount; i += 1) {
    const id = view.getUint32(offset, true);
    offset += 4;
    const shapeId = view.getUint32(offset, true);
    offset += 4;
    const material = view.getUint32(offset, true);
    offset += 4;
    const dynamic = view.getUint32(offset, true) !== 0;
    offset += 4;
    const position = [
      view.getFloat32(offset, true),
      view.getFloat32(offset + 4, true),
      view.getFloat32(offset + 8, true),
    ];
    offset += 12;
    const rotation = [
      view.getFloat32(offset, true),
      view.getFloat32(offset + 4, true),
      view.getFloat32(offset + 8, true),
      view.getFloat32(offset + 12, true),
    ];
    offset += 16;
    const size = [
      view.getFloat32(offset, true),
      view.getFloat32(offset + 4, true),
      view.getFloat32(offset + 8, true),
    ];
    offset += 12;
    const radius = view.getFloat32(offset, true);
    offset += 4;
    const halfLength = view.getFloat32(offset, true);
    offset += 4;

    bodies.push({
      id,
      shape: shapeNameFromId(shapeId),
      position,
      rotation,
      size,
      radius,
      halfLength,
      dynamic,
      material,
    });
  }

  binaryLayout = { type: "snapshot", version: 1, frame, scene: sceneName, bodies, layoutId };
  return binaryLayout;
}

function setPointerFromEvent(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
  raycaster.setFromCamera(pointerNdc, camera);
}

function arrayFromVector(vector) {
  return [vector.x, vector.y, vector.z];
}

// A hit on the cloth sheet grabs the particle behind the nearest vertex of
// the hit triangle.
function clothBodyIdAt(hit) {
  if (!hit.face || !clothOverlay?.bodyIds) {
    return undefined;
  }
  const positions = clothOverlay.geometry.attributes.position;
  let bestVertex = hit.face.a;
  let bestDistSq = Infinity;
  for (const vi of [hit.face.a, hit.face.b, hit.face.c]) {
    const dx = positions.getX(vi) - hit.point.x;
    const dy = positions.getY(vi) - hit.point.y;
    const dz = positions.getZ(vi) - hit.point.z;
    const distSq = dx * dx + dy * dy + dz * dz;
    if (distSq < bestDistSq) {
      bestDistSq = distSq;
      bestVertex = vi;
    }
  }
  return clothOverlay.bodyIds[bestVertex];
}

function pickBody(event) {
  if (!nativeConnected) {
    return null;
  }

  setPointerFromEvent(event);
  const targets = [...batches.values()];
  if (clothOverlay) {
    targets.push(clothOverlay.mesh);
  }
  for (const skin of meshSkins.values()) {
    targets.push(skin.mesh);
  }
  const hits = raycaster.intersectObjects(targets, false);
  for (const hit of hits) {
    let bodyId;
    if (clothOverlay && hit.object === clothOverlay.mesh) {
      bodyId = clothBodyIdAt(hit);
    } else if (hit.object.userData.meshSkinName) {
      const skin = meshSkins.get(hit.object.userData.meshSkinName);
      bodyId = skin ? meshSkinBodyIdAt(skin, hit) : undefined;
    } else {
      bodyId = hit.object.userData.bodyIds?.[hit.instanceId];
    }
    const body = bodyById.get(bodyId);
    if (!body?.dynamic) {
      continue;
    }
    return { hit, body };
  }
  return null;
}

function bodyLocalPoint(body, worldPoint) {
  dragBodyPosition.fromArray(body.position ?? [0, 0, 0]);
  dragBodyQuaternion.fromArray(body.rotation ?? [0, 0, 0, 1]);
  return dragLocalPoint.copy(worldPoint).sub(dragBodyPosition).applyQuaternion(dragBodyQuaternion.invert());
}

function updateDragPlane(hitPoint) {
  camera.getWorldDirection(dragPlaneNormal);
  dragPlane.setFromNormalAndCoplanarPoint(dragPlaneNormal, hitPoint);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function setFlyAnglesFromCamera() {
  camera.getWorldDirection(flyForward);
  flyYaw = Math.atan2(flyForward.y, flyForward.x);
  flyPitch = Math.asin(clamp(flyForward.z, -0.98, 0.98));
  flyTargetYaw = flyYaw;
  flyTargetPitch = flyPitch;
}

function applyFlyLook() {
  const cp = Math.cos(flyPitch);
  flyForward.set(cp * Math.cos(flyYaw), cp * Math.sin(flyYaw), Math.sin(flyPitch)).normalize();
  flyLookTarget.copy(camera.position).add(flyForward);
  camera.lookAt(flyLookTarget);
  controls.target.copy(flyLookTarget);
}

function updateFlyLook(deltaSeconds) {
  if (!flyNavigationActive) {
    return;
  }

  const t = 1.0 - Math.exp(-flyLookDamping * deltaSeconds);
  flyYaw += (flyTargetYaw - flyYaw) * t;
  flyPitch += (flyTargetPitch - flyPitch) * t;
  applyFlyLook();
}

function endFlyNavigation() {
  if (!flyNavigationActive) {
    return;
  }
  flyNavigationActive = false;
  flyPointerId = null;
  flyKeys.clear();
  controls.enabled = true;
  renderer.domElement.style.cursor = activeDrag ? "grabbing" : "";
  hud.interaction.textContent = activeDrag ? `Dragging #${activeDrag.bodyId}` : "Orbit";
}

function updateFlyHud() {
  hud.interaction.textContent = `Fly ${flyMoveSpeed.toFixed(1)} u/s`;
}

function beginFlyNavigation(event) {
  if (event.button !== 2 || activeDrag) {
    return;
  }

  setFlyAnglesFromCamera();
  flyNavigationActive = true;
  flyPointerId = event.pointerId;
  controls.enabled = false;
  renderer.domElement.focus();
  renderer.domElement.setPointerCapture?.(event.pointerId);
  renderer.domElement.style.cursor = "crosshair";
  updateFlyHud();
  event.preventDefault();
  event.stopImmediatePropagation();
}

function updateFlyNavigation(event) {
  if (!flyNavigationActive || event.pointerId !== flyPointerId) {
    return;
  }

  flyTargetYaw -= event.movementX * flyLookSensitivity;
  flyTargetPitch = clamp(flyTargetPitch - event.movementY * flyLookSensitivity, -1.45, 1.45);
  event.preventDefault();
}

function updateFlyMovement(deltaSeconds) {
  if (!flyNavigationActive) {
    return;
  }

  flyMove.set(0, 0, 0);
  camera.getWorldDirection(flyForward).normalize();
  flyRight.crossVectors(flyForward, worldUp);
  if (flyRight.lengthSq() < 0.0001) {
    flyRight.set(1, 0, 0);
  } else {
    flyRight.normalize();
  }

  if (flyKeys.has("w")) flyMove.add(flyForward);
  if (flyKeys.has("s")) flyMove.sub(flyForward);
  if (flyKeys.has("d")) flyMove.add(flyRight);
  if (flyKeys.has("a")) flyMove.sub(flyRight);
  if (flyKeys.has("e")) flyMove.add(worldUp);
  if (flyKeys.has("q")) flyMove.sub(worldUp);

  if (flyMove.lengthSq() === 0) {
    return;
  }

  const multiplier = flyKeys.has("shift") ? flyFastMultiplier : 1.0;
  flyMove.normalize().multiplyScalar(flyMoveSpeed * multiplier * deltaSeconds);
  camera.position.add(flyMove);
  controls.target.add(flyMove);
}

function endBrowserDrag(sendNative = true) {
  if (!activeDrag) {
    return;
  }
  if (sendNative) {
    sendCommand("endDrag", true);
  }
  activeDrag = null;
  pendingDragTarget = null;
  dragCommandQueued = false;
  controls.enabled = true;
  renderer.domElement.style.cursor = "";
  hud.interaction.textContent = "Orbit";
}

function queueDragUpdate(worldTarget) {
  pendingDragTarget = arrayFromVector(worldTarget);
  dragCommandQueued = true;
}

function flushDragUpdate() {
  if (!activeDrag || !dragCommandQueued || !pendingDragTarget) {
    return;
  }
  sendCommand("updateDrag", { worldTarget: pendingDragTarget });
  dragCommandQueued = false;
}

function updateBrowserDrag(event) {
  if (!activeDrag) {
    return;
  }
  setPointerFromEvent(event);
  if (raycaster.ray.intersectPlane(dragPlane, dragPoint)) {
    queueDragUpdate(dragPoint);
  }
  event.preventDefault();
}

function beginBrowserDrag(event) {
  if (event.button !== 0) {
    return;
  }

  const pick = pickBody(event);
  if (!pick) {
    return;
  }

  const worldHit = pick.hit.point.clone();
  const localHit = bodyLocalPoint(pick.body, worldHit).clone();
  updateDragPlane(worldHit);

  const started = sendCommand("beginDrag", {
    bodyId: pick.body.id,
    localHit: arrayFromVector(localHit),
    worldHit: arrayFromVector(worldHit),
  });
  if (!started) {
    return;
  }

  activeDrag = {
    pointerId: event.pointerId,
    bodyId: pick.body.id,
  };
  controls.enabled = false;
  renderer.domElement.setPointerCapture?.(event.pointerId);
  renderer.domElement.style.cursor = "grabbing";
  hud.interaction.textContent = `Dragging #${pick.body.id}`;
  queueDragUpdate(worldHit);
  event.preventDefault();
  event.stopImmediatePropagation();
}

nativeLoadButton.addEventListener("click", () => {
  endBrowserDrag();
  resetSceneControls();
  if (sendCommand("scene", nativeSceneSelect.value)) {
    beginLoading(`Loading ${nativeSceneSelect.value}`, "Building the scene.", nativeSceneSelect.value);
  }
  applyNativeBackendSelection();
});

nativeBackendSelect.addEventListener("change", () => {
  applyNativeBackendSelection();
});

nativePauseButton.addEventListener("click", () => {
  nativePaused = !nativePaused;
  updateNativeControls();
  sendCommand("pause", nativePaused);
});

nativeStepButton.addEventListener("click", () => {
  sendCommand("step", true);
});

nativeResetButton.addEventListener("click", () => {
  endBrowserDrag();
  resetSceneControls();
  sendCommand("reset", true);
});
debugToggleButton.addEventListener("click", () => {
  debugPanel.hidden = !debugPanel.hidden;
  if (!debugPanel.hidden) {
    updateDebugMetrics();
  }
});
copyMetricsButton.addEventListener("click", copyMetrics);
updateNativeControls();

renderer.domElement.addEventListener("pointerdown", beginBrowserDrag, { capture: true });
renderer.domElement.addEventListener("pointerdown", beginFlyNavigation, { capture: true });
renderer.domElement.addEventListener("pointermove", updateBrowserDrag);
renderer.domElement.addEventListener("pointermove", updateFlyNavigation);
renderer.domElement.addEventListener("pointerup", (event) => {
  if (activeDrag?.pointerId === event.pointerId) {
    renderer.domElement.releasePointerCapture?.(event.pointerId);
    endBrowserDrag();
  }
  if (flyNavigationActive && flyPointerId === event.pointerId) {
    renderer.domElement.releasePointerCapture?.(event.pointerId);
    endFlyNavigation();
  }
});
renderer.domElement.addEventListener("pointercancel", () => {
  endBrowserDrag();
  endFlyNavigation();
});
renderer.domElement.addEventListener("contextmenu", (event) => event.preventDefault());
renderer.domElement.addEventListener("wheel", (event) => {
  if (!flyNavigationActive) {
    return;
  }
  const factor = Math.exp(-event.deltaY * 0.0015);
  flyMoveSpeed = clamp(flyMoveSpeed * factor, flyMinMoveSpeed, flyMaxMoveSpeed);
  updateFlyHud();
  event.preventDefault();
}, { passive: false });
window.addEventListener("blur", () => {
  endBrowserDrag();
  endFlyNavigation();
});
window.addEventListener("keydown", (event) => {
  if (!flyNavigationActive) {
    return;
  }
  const key = event.key.toLowerCase();
  if (["w", "a", "s", "d", "q", "e"].includes(key)) {
    flyKeys.add(key);
    event.preventDefault();
  } else if (event.key === "Shift") {
    flyKeys.add("shift");
    event.preventDefault();
  }
});
window.addEventListener("keyup", (event) => {
  const key = event.key.toLowerCase();
  if (["w", "a", "s", "d", "q", "e"].includes(key)) {
    flyKeys.delete(key);
  } else if (event.key === "Shift") {
    flyKeys.delete("shift");
  }
});

function scheduleReconnect() {
  if (reconnectTimer) {
    return;
  }

  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = 0;
    connectWebSocket();
  }, reconnectDelayMs);
}

function connectWebSocket() {
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
    return;
  }

  const url = new URL(window.location.href);
  const wsUrl = url.searchParams.get("ws") ?? "ws://127.0.0.1:8765";
  reconnectAttempts += 1;
  hud.status.textContent = reconnectAttempts === 1 ? "Connecting..." : `Retrying bridge (${reconnectAttempts})`;

  try {
    socket = new WebSocket(wsUrl);
  } catch (error) {
    console.warn("WebSocket creation failed", error);
    lastError = error.message;
    setSampleMode("Bridge unavailable");
    scheduleReconnect();
    return;
  }

  socket.binaryType = "arraybuffer";
  socket.addEventListener("open", () => {
    latestNativeSnapshot = null;
    latestNativeKeyframe = null;
    binaryLayout = null;
    reconnectAttempts = 0;
    nativeConnected = true;
    hud.mode.textContent = "Native";
    hud.status.textContent = "Connected";
    beginLoading("Starting GPU physics", "Compiling shaders. A first start takes about 15 seconds.");
    if (snapshotMode === "binary") {
      sendCommand("snapshotMode", "binary");
      latestSnapshotMode = "binary";
    } else {
      sendCommand("snapshotMode", "json");
      latestSnapshotMode = "json";
    }
    updateNativeControls();
  });
  socket.addEventListener("close", () => {
    socket = null;
    endLoading();
    setSampleMode(nativeConnected ? "Bridge disconnected" : "Bridge unavailable");
    scheduleReconnect();
  });
  socket.addEventListener("error", () => {
    lastError = "WebSocket error";
    hud.status.textContent = "Bridge error";
  });
  socket.addEventListener("message", (event) => {
    try {
      if (event.data instanceof ArrayBuffer && isBinarySnapshot(event.data)) {
        websocketBytesThisSecond += event.data.byteLength;
        websocketMessageCount += 1;
        if (binarySnapshotKind(event.data) === BINARY_KIND_KEYFRAME) {
          // A pending pose frame predates this keyframe; it is superseded.
          if (latestNativeSnapshot || latestNativeKeyframe) {
            droppedFrames += 1;
          }
          latestNativeKeyframe = event.data;
          latestNativeSnapshot = null;
        } else {
          if (latestNativeSnapshot) {
            droppedFrames += 1;
          }
          latestNativeSnapshot = event.data;
        }
        latestSnapshotMode = "binary";
        return;
      }

      const text = event.data instanceof ArrayBuffer ? bridgeTextDecoder.decode(event.data) : String(event.data);
      websocketBytesThisSecond += event.data instanceof ArrayBuffer ? event.data.byteLength : text.length;
      websocketMessageCount += 1;
      if (text.includes("\"type\":\"snapshot\"")) {
        if (latestNativeSnapshot) {
          droppedFrames += 1;
        }
        latestNativeSnapshot = text;
      } else {
        const message = JSON.parse(text);
        if (message?.type === "meshImport") {
          handleMeshImportReply(message);
          return;
        }
        if (message?.type !== "status") {
          return;
        }
        latestNativeMetricsText = String(message.metrics ?? "");
        hud.status.textContent = nativeConnected ? "Connected" : "Status received";
      }
    } catch (error) {
      console.warn("Bridge message decode failed", error);
      lastError = error.message;
    }
  });
}

connectWebSocket();

function consumeNativeSnapshot() {
  if (!latestNativeSnapshot && !latestNativeKeyframe) {
    return;
  }

  const keyframe = latestNativeKeyframe;
  const payload = latestNativeSnapshot;
  latestNativeKeyframe = null;
  latestNativeSnapshot = null;
  try {
    const parseBegin = performance.now();
    let snapshot = null;
    let snapshotBytes = 0;
    if (keyframe) {
      snapshot = decodeBinarySnapshot(keyframe);
      snapshotBytes = keyframe.byteLength;
    }
    if (payload instanceof ArrayBuffer && isBinarySnapshot(payload)) {
      const posed = decodeBinarySnapshot(payload);
      if (posed) {
        snapshot = posed;
        snapshotBytes = payload.byteLength;
      }
    } else if (payload) {
      snapshot = JSON.parse(String(payload));
      snapshotBytes = String(payload).length;
    }
    parseMs = performance.now() - parseBegin;
    hud.parseMs.textContent = `${parseMs.toFixed(2)} ms`;
    if (snapshot?.type === "snapshot") {
      loadingSnapshotArrived(snapshot);
      applySnapshot(snapshot, snapshotBytes);
    }
  } catch (error) {
    console.warn("Snapshot decode failed", error);
    lastError = error.message;
    hud.status.textContent = "Decode error";
  }
}

// Health summary of an imported-mesh skin for automated checks: a skin whose
// vertices or normals went non-finite (or all-zero) renders as nothing or as
// a black blob, which a screenshot brightness test does not reliably catch.
function summarizeMeshSkin(name, skin) {
  const positions = skin.geometry.attributes.position.array;
  const normals = skin.geometry.attributes.normal?.array;
  let finite = true;
  for (let i = 0; i < positions.length && finite; i += 1) {
    finite = Number.isFinite(positions[i]);
  }
  let unitNormals = 0;
  if (normals) {
    for (let i = 0; i < normals.length; i += 3) {
      const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
      if (Math.abs(length - 1) < 1e-3) {
        unitNormals += 1;
      }
    }
  }
  return {
    name,
    vertexCount: skin.vertexCount,
    particleCount: skin.particleIds.length,
    finite,
    unitNormalRatio: skin.vertexCount > 0 ? unitNormals / skin.vertexCount : 0,
    center: skin.geometry.boundingSphere?.center.toArray() ?? null,
    radius: skin.geometry.boundingSphere?.radius ?? 0,
  };
}

function viewerState() {
  return {
    mode: hud.mode.textContent,
    status: hud.status.textContent,
    scene: currentSnapshot?.scene ?? "Unknown",
    frame: currentSnapshot?.frame ?? 0,
    bodyCount: Array.isArray(currentSnapshot?.bodies) ? currentSnapshot.bodies.length : 0,
    batchCount: batches.size,
    shapeCounts: { ...lastShapeCounts },
    renderFps,
    renderMs,
    parseMs,
    applyMs,
    webSocketKbps: wsKbps,
    webSocketMessageCount: websocketMessageCount,
    droppedFrames,
    snapshotBytes: lastSnapshotBytes,
    snapshotMode: latestSnapshotMode,
    bridgeUrl,
    nativeConnected,
    nativePaused,
    draggingBodyId: activeDrag?.bodyId ?? null,
    reconnectAttempts,
    pendingNativeSnapshot: Boolean(latestNativeSnapshot || latestNativeKeyframe),
    lastError,
    meshSkins: [...meshSkins].map(([name, skin]) => summarizeMeshSkin(name, skin)),
    camera: {
      position: camera.position.toArray(),
      target: controls.target.toArray(),
    },
  };
}

window.__avbdViewer = {
  getState: viewerState,
  applySnapshot(snapshot) {
    applySnapshot(snapshot, JSON.stringify(snapshot).length);
    hud.mode.textContent = "Test";
    hud.status.textContent = "Injected snapshot";
  },
  setSampleScene(name) {
    if (!sampleSelect.querySelector(`option[value="${CSS.escape(name)}"]`)) {
      throw new Error(`Unknown sample scene: ${name}`);
    }
    sampleSelect.value = name;
    setSampleMode("Sample scene");
  },
  reconnect: connectWebSocket,
  disconnect() {
    if (socket) {
      socket.close();
    }
  },
  sendCommand,
};

window.dispatchEvent(new CustomEvent("avbd-viewer-ready", { detail: viewerState() }));

function animate(now) {
  requestAnimationFrame(animate);
  const deltaSeconds = Math.min(0.05, Math.max(0.0, (now - previousAnimationTime) / 1000));
  previousAnimationTime = now;
  consumeNativeSnapshot();
  flushDragUpdate();
  updateFlyLook(deltaSeconds);
  updateFlyMovement(deltaSeconds);
  if (!flyNavigationActive) {
    controls.update();
  }
  const renderBegin = performance.now();
  renderer.render(scene, camera);
  renderMs = performance.now() - renderBegin;
  hud.renderMs.textContent = `${renderMs.toFixed(2)} ms`;

  framesThisSecond += 1;
  if (now - lastFpsTime >= 500) {
    renderFps = (framesThisSecond * 1000) / (now - lastFpsTime);
    wsKbps = (websocketBytesThisSecond / 1024) * (1000 / (now - lastFpsTime));
    hud.fps.textContent = renderFps.toFixed(1);
    hud.dropped.textContent = String(droppedFrames);
    hud.wsKbps.textContent = `${wsKbps.toFixed(1)} KB/s`;
    if (!debugPanel.hidden) {
      updateDebugMetrics();
    }
    framesThisSecond = 0;
    websocketBytesThisSecond = 0;
    lastFpsTime = now;
  }

  if (hud.mode.textContent === "Sample") {
    frameCounter += 1;
    hud.frame.textContent = String(frameCounter);
  }
}

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

requestAnimationFrame(animate);
