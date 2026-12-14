/*
 * WebGPU AVBD backend.
 *
 * This backend keeps broadphase/narrowphase/warmstarting on the CPU
 * (Solver::prepareStep) and runs the AVBD iteration loop on the GPU:
 *
 *   iterations x ( per-color primal body solve  +  contact dual  +  joint dual )
 *
 * The primal kernel is a direct port of the CPU reference: it stamps every
 * attached force's Hessian blocks into a 6x6 system and solves it with LDL^T.
 * Bodies are greedily graph-colored so no two bodies sharing a constraint
 * solve concurrently (Gauss-Seidel across colors, Jacobi within a color).
 * Dual kernels update lambda/penalty per constraint, exactly as the CPU
 * Manifold::updateDual / Joint::updateDual do.
 *
 * One upload at the start of the step, one readback at the end (positions
 * plus dual state so next frame's CPU warmstart matches the reference).
 */

#include "avbd_gpu_solver.h"

#include "avbd_gpu_pair_wgsl.h"

#include "parallel_for.h"
#include "webgpu_device.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <vector>

namespace
{

struct CpuFallbackAvbdBackend : PhysicsBackend
{
    const char *name() const override { return "WebGPU AVBD (CPU fallback)"; }
    void step(Solver &solver) override { solver.stepCpuReference(); }
};

AvbdGpuSolverStats g_avbdGpuStats = {};

} // namespace

const AvbdGpuSolverStats &avbdGpuSolverStats()
{
    return g_avbdGpuStats;
}

#if AVBD_ENABLE_WEBGPU && AVBD_HAS_DAWN

namespace
{

using Clock = std::chrono::high_resolution_clock;

inline float elapsedMsAvbd(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<float, std::milli>(end - begin).count();
}

// Mirrors manifold.cpp's file-local cylinderRollingContact.
inline bool isCylinderRollingContact(const Rigid *bodyA, const Rigid *bodyB, int featureKey)
{
    return (featureKey & MANIFOLD_FEATURE_ROLLING) != 0
        && (bodyA->shape.type == RIGID_SHAPE_CYLINDER || bodyB->shape.type == RIGID_SHAPE_CYLINDER);
}

// Sentinel encoding for "infinite" stiffness/fracture in f32 GPU buffers.
// PENALTY_MAX is 1e10, so min(x, 1e30) behaves exactly like min(x, INFINITY).
const float GPU_INF_SENTINEL = 1.0e30f;

const uint32_t ADJ_KIND_CONTACT = 0u;
const uint32_t ADJ_KIND_JOINT = 1u;
const uint32_t ADJ_KIND_SPRING = 2u;
const uint32_t ADJ_KIND_PAIR = 3u; // a GPU manifold pair: index is the first of its contact slots

// Contact slots a GPU manifold pair owns (MAX_PAIR_CONTACTS in the shader).
const uint32_t PAIR_CONTACT_SLOTS = 8u;
// vec4<u32> entries of pair state per pair: four per contact slot.
const uint32_t PAIR_STATE_STRIDE = 32u;

inline uint32_t adjEntryEncode(uint32_t kind, bool isBodyA, uint32_t index)
{
    return (kind << 30) | ((isBodyA ? 1u : 0u) << 29) | (index & 0x1FFFFFFFu);
}

// GPU-side structs. All members are vec4-sized so the C++ and WGSL layouts
// match without padding surprises.
struct GpuAvbdBody
{
    float posLin[4];     // xyz position, w mass
    float posAng[4];     // quat xyzw
    float initialLin[4]; // xyz, w friction (the body's own, whatever the sphere friction switch says)
    float initialAng[4];
    float inertialLin[4];
    float inertialAng[4];
    float moment[4];   // xyz inertia diagonal, w shape type
    float shape[4];    // x radius, y halfLength, z friction (0 when sphere friction is off), w surface velocity x
    float velocity[4]; // xyz linear velocity at q- (for the swept-sphere test), w surface velocity y
    float halfSize[4]; // xyz box half extents, w surface velocity z (world; see Rigid::surfaceVelocity)
};

struct GpuAvbdContact
{
    uint32_t header[4]; // bodyA, bodyB, flags (bit0 cylinder rolling contact), pad
    float n[4];         // basis row 0, w = friction
    float t1[4];        // basis row 1, w = surface shift along it (see Manifold::surfaceShift)
    float t2[4];        // basis row 2, w = surface shift along it
    float rA[4];
    float rB[4];
    float c0[4];
    float lambda[4]; // w = stick flag
    float penalty[4];
};

struct GpuAvbdJoint
{
    uint32_t header[4]; // bodyA, bodyB, flags (bit0 infLin, bit1 infAng, bit2 broken), pad
    float rA[4];        // w = stiffnessLin
    float rB[4];        // w = stiffnessAng
    float c0Lin[4];     // w = torqueArm
    float c0Ang[4];     // w = fracture
    float lambdaLin[4];
    float lambdaAng[4];
    float penaltyLin[4];
    float penaltyAng[4];
};

struct GpuAvbdSpring
{
    uint32_t header[4]; // bodyA, bodyB, pad, pad
    float rA[4];        // w = rest length
    float rB[4];        // w = stiffness
};

struct GpuAvbdParams
{
    float dt;
    float alpha;
    float betaLin;
    float betaAng;
    uint32_t bodyCount;
    uint32_t contactCount; // CPU manifold contacts + GPU sphere-pair contacts + GPU manifold pair slots
    uint32_t jointCount;
    uint32_t springCount;
    float gamma;
    float collisionMargin;
    float padF0;
    float padF1;
    uint32_t spherePairCount;
    uint32_t spherePairBase; // u32 offset of pair records inside adjEntries
    uint32_t cpuContactBase; // first contact slot owned by the GPU narrowphase
    uint32_t padU0;
    uint32_t manifoldPairCount;
    uint32_t manifoldPairBase;    // u32 offset of manifold pair records inside adjEntries
    uint32_t manifoldContactBase; // first contact slot owned by manifold pairs
    uint32_t padU1;
};

const uint32_t COLOR_SLOT_STRIDE = 256; // dynamic uniform offset alignment

const char *AVBD_SOLVER_WGSL = R"(
struct Body {
    posLin : vec4<f32>,
    posAng : vec4<f32>,
    initialLin : vec4<f32>,
    initialAng : vec4<f32>,
    inertialLin : vec4<f32>,
    inertialAng : vec4<f32>,
    moment : vec4<f32>,
    shape : vec4<f32>,
    velocity : vec4<f32>,
    halfSize : vec4<f32>,
};

struct ContactC {
    header : vec4<u32>,
    n : vec4<f32>,
    t1 : vec4<f32>,
    t2 : vec4<f32>,
    rA : vec4<f32>,
    rB : vec4<f32>,
    c0 : vec4<f32>,
    lambda : vec4<f32>,
    penalty : vec4<f32>,
};

struct JointC {
    header : vec4<u32>,
    rA : vec4<f32>,
    rB : vec4<f32>,
    c0Lin : vec4<f32>,
    c0Ang : vec4<f32>,
    lambdaLin : vec4<f32>,
    lambdaAng : vec4<f32>,
    penaltyLin : vec4<f32>,
    penaltyAng : vec4<f32>,
};

struct SpringC {
    header : vec4<u32>,
    rA : vec4<f32>,
    rB : vec4<f32>,
};

struct Params {
    dtAlphaBeta : vec4<f32>, // dt, alpha, betaLin, betaAng
    counts : vec4<u32>,      // bodyCount, contactCount, jointCount, springCount
    misc : vec4<f32>,        // gamma, collisionMargin, unused, unused
    sphere : vec4<u32>,      // spherePairCount, spherePairBase, cpuContactBase, unused
    pairs : vec4<u32>,       // manifold pairs: count, record offset, first contact slot, unused
};

struct ColorParams {
    offsetCount : vec4<u32>, // x offset into solvedBodies, y count
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read_write> bodies : array<Body>;
@group(0) @binding(2) var<storage, read_write> contacts : array<ContactC>;
@group(0) @binding(3) var<storage, read_write> joints : array<JointC>;
@group(0) @binding(4) var<storage, read> springs : array<SpringC>;
@group(0) @binding(5) var<storage, read> adjOffsets : array<u32>;
@group(0) @binding(6) var<storage, read> adjEntries : array<u32>;
@group(0) @binding(7) var<storage, read> solvedBodies : array<u32>;
@group(0) @binding(8) var<storage, read_write> sphereState : array<vec4<f32>>;
@group(1) @binding(0) var<uniform> colorParams : ColorParams;

const PENALTY_MIN : f32 = 1.0;
const PENALTY_MAX : f32 = 10000000000.0;
const STICK_THRESH : f32 = 0.00001;

// ---- 3x3 matrices stored as rows, matching maths.h conventions ----

struct M3 {
    r0 : vec3<f32>,
    r1 : vec3<f32>,
    r2 : vec3<f32>,
};

fn m3zero() -> M3 {
    return M3(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
}

fn m3diag(d : vec3<f32>) -> M3 {
    return M3(vec3<f32>(d.x, 0.0, 0.0), vec3<f32>(0.0, d.y, 0.0), vec3<f32>(0.0, 0.0, d.z));
}

fn m3v(m : M3, v : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(m.r0, v), dot(m.r1, v), dot(m.r2, v));
}

fn m3t(m : M3) -> M3 {
    return M3(
        vec3<f32>(m.r0.x, m.r1.x, m.r2.x),
        vec3<f32>(m.r0.y, m.r1.y, m.r2.y),
        vec3<f32>(m.r0.z, m.r1.z, m.r2.z));
}

fn m3m(a : M3, b : M3) -> M3 {
    let bt = m3t(b);
    return M3(
        vec3<f32>(dot(a.r0, bt.r0), dot(a.r0, bt.r1), dot(a.r0, bt.r2)),
        vec3<f32>(dot(a.r1, bt.r0), dot(a.r1, bt.r1), dot(a.r1, bt.r2)),
        vec3<f32>(dot(a.r2, bt.r0), dot(a.r2, bt.r1), dot(a.r2, bt.r2)));
}

fn m3add(a : M3, b : M3) -> M3 {
    return M3(a.r0 + b.r0, a.r1 + b.r1, a.r2 + b.r2);
}

fn m3scale(m : M3, s : f32) -> M3 {
    return M3(m.r0 * s, m.r1 * s, m.r2 * s);
}

fn m3skew(r : vec3<f32>) -> M3 {
    return M3(
        vec3<f32>(0.0, -r.z, r.y),
        vec3<f32>(r.z, 0.0, -r.x),
        vec3<f32>(-r.y, r.x, 0.0));
}

fn m3outer(a : vec3<f32>, b : vec3<f32>) -> M3 {
    return M3(b * a.x, b * a.y, b * a.z);
}

fn m3col(m : M3, i : i32) -> vec3<f32> {
    if (i == 0) { return vec3<f32>(m.r0.x, m.r1.x, m.r2.x); }
    if (i == 1) { return vec3<f32>(m.r0.y, m.r1.y, m.r2.y); }
    return vec3<f32>(m.r0.z, m.r1.z, m.r2.z);
}

fn m3diagonalize(m : M3) -> M3 {
    return m3diag(vec3<f32>(length(m3col(m, 0)), length(m3col(m, 1)), length(m3col(m, 2))));
}

// ---- quaternion helpers matching maths.h ----

fn qmul(a : vec4<f32>, b : vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

fn qconj(q : vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

fn qrot(q : vec4<f32>, v : vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let t = cross(u, v) * 2.0;
    return v + t * q.w + cross(u, t);
}

// maths.h operator-(quat, quat): rotation vector taking b to a (exact log
// map, shortest arc); quats stay unit.
fn qsub(a : vec4<f32>, b : vec4<f32>) -> vec3<f32> {
    let q = qmul(a, qconj(b));
    let s = length(q.xyz);
    let sgn = select(1.0, -1.0, q.w < 0.0);
    if (s < 1.0e-6) {
        return q.xyz * (2.0 * sgn);
    }
    return q.xyz * (2.0 * atan2(s, q.w * sgn) * sgn / s);
}

// maths.h operator+(quat, float3): rotate q by the rotation vector w (exact
// exponential map, the inverse of qsub).
fn qaddv(q : vec4<f32>, w : vec3<f32>) -> vec4<f32> {
    let angle = length(w);
    if (angle < 1.0e-6) {
        return normalize(q + qmul(vec4<f32>(w, 0.0), q) * 0.5);
    }
    return normalize(qmul(vec4<f32>(w * (sin(angle * 0.5) / angle), cos(angle * 0.5)), q));
}

// maths.h addRotationBounded: apply the update w to q, keeping the total
// rotation away from `start` (orientation at the start of the step) bounded,
// so no rotation difference ever wraps past pi and flips sign.
const MAX_STEP_ROTATION : f32 = 1.5;

fn qaddBounded(q : vec4<f32>, w : vec3<f32>, start : vec4<f32>) -> vec4<f32> {
    var step = w;
    let w2 = dot(w, w);
    if (w2 > MAX_STEP_ROTATION * MAX_STEP_ROTATION) {
        step = w * (MAX_STEP_ROTATION / sqrt(w2));
    }
    var r = qaddv(q, step);
    let d = qmul(r, qconj(start));
    if (abs(d.w) < 0.7316889) {
        let total = qsub(r, start);
        r = qaddv(start, total * (MAX_STEP_ROTATION / length(total)));
    }
    return r;
}

// ---- contact offset (port of manifold.cpp contactOffsetWorld) ----
// shape type: 0 box, 1 sphere, 2 capsule, 3 cylinder

fn contactOffsetWorld(b : Body, localOffset : vec3<f32>, n : vec3<f32>, isA : bool, stepStart : bool) -> vec3<f32> {
    let st = b.moment.w;
    let radius = b.shape.x;
    let halfLen = b.shape.y;
    if (st == 1.0) {
        return n * select(radius, -radius, isA);
    }
    if (st == 2.0) {
        let axis = qrot(b.posAng, vec3<f32>(0.0, 0.0, 1.0));
        let nLocal = qrot(qconj(b.posAng), n);
        var centerZ = select(localOffset.z - nLocal.z * radius, localOffset.z + nLocal.z * radius, isA);
        centerZ = clamp(centerZ, -halfLen, halfLen);
        return axis * centerZ + n * select(radius, -radius, isA);
    }
    // A cylinder's rolling contact (side or rim) keeps the offset it had when
    // the step began; see manifold.cpp contactOffsetWorld.
    if (st == 3.0 && stepStart) {
        return qrot(b.initialAng, localOffset);
    }
    return qrot(b.posAng, localOffset);
}

// ---- shared contact evaluation (port of Manifold::updatePrimal/updateDual) ----

struct ContactEval {
    C : vec3<f32>,
    F : vec3<f32>,
    rAW : vec3<f32>,
    rBW : vec3<f32>,
    preFs : f32,   // friction magnitude before cone clamp
    bounds : f32,  // friction cone bound
};

fn evalContact(c : ContactC, alpha : f32) -> ContactEval {
    let bA = bodies[c.header.x];
    let bB = bodies[c.header.y];
    let stepStart = (c.header.z & 1u) != 0u;
    let rAW = contactOffsetWorld(bA, c.rA.xyz, c.n.xyz, true, stepStart);
    let rBW = contactOffsetWorld(bB, c.rB.xyz, c.n.xyz, false, stepStart);

    let dqALin = bA.posLin.xyz - bA.initialLin.xyz;
    let dqAAng = qsub(bA.posAng, bA.initialAng);
    let dqBLin = bB.posLin.xyz - bB.initialLin.xyz;
    let dqBAng = qsub(bB.posAng, bB.initialAng);

    let jALin = M3(c.n.xyz, c.t1.xyz, c.t2.xyz);
    let jBLin = m3scale(jALin, -1.0);
    let jAAng = M3(cross(rAW, jALin.r0), cross(rAW, jALin.r1), cross(rAW, jALin.r2));
    let jBAng = M3(cross(rBW, jBLin.r0), cross(rBW, jBLin.r1), cross(rBW, jBLin.r2));

    let C = c.c0.xyz * (1.0 - alpha) + m3v(jALin, dqALin) + m3v(jBLin, dqBLin) + m3v(jAAng, dqAAng) + m3v(jBAng, dqBAng)
        + vec3<f32>(0.0, c.t1.w, c.t2.w);

    var F = c.penalty.xyz * C + c.lambda.xyz;
    F.x = min(F.x, 0.0);
    let bounds = abs(F.x) * c.n.w;
    let preFs = length(F.yz);
    if (preFs > bounds && preFs > 0.0) {
        F = vec3<f32>(F.x, F.yz * (bounds / preFs));
    }
    return ContactEval(C, F, rAW, rBW, preFs, bounds);
}

)" R"(
// ---- 6x6 LDL^T solve (port of maths.h solve) ----

struct SolveResult {
    lin : vec3<f32>,
    ang : vec3<f32>,
};

fn ldlSolve(aLin : M3, aAng : M3, aCross : M3, bLin : vec3<f32>, bAng : vec3<f32>) -> SolveResult {
    let A11 = aLin.r0.x;
    let A21 = aLin.r1.x;  let A22 = aLin.r1.y;
    let A31 = aLin.r2.x;  let A32 = aLin.r2.y;  let A33 = aLin.r2.z;
    let A41 = aCross.r0.x; let A42 = aCross.r0.y; let A43 = aCross.r0.z; let A44 = aAng.r0.x;
    let A51 = aCross.r1.x; let A52 = aCross.r1.y; let A53 = aCross.r1.z; let A54 = aAng.r1.x; let A55 = aAng.r1.y;
    let A61 = aCross.r2.x; let A62 = aCross.r2.y; let A63 = aCross.r2.z; let A64 = aAng.r2.x; let A65 = aAng.r2.y; let A66 = aAng.r2.z;

    let L21 = A21 / A11;
    let L31 = A31 / A11;
    let L41 = A41 / A11;
    let L51 = A51 / A11;
    let L61 = A61 / A11;

    let D1 = A11;
    let D2 = A22 - L21 * L21 * D1;

    let L32 = (A32 - L21 * L31 * D1) / D2;
    let L42 = (A42 - L21 * L41 * D1) / D2;
    let L52 = (A52 - L21 * L51 * D1) / D2;
    let L62 = (A62 - L21 * L61 * D1) / D2;

    let D3 = A33 - (L31 * L31 * D1 + L32 * L32 * D2);

    let L43 = (A43 - L31 * L41 * D1 - L32 * L42 * D2) / D3;
    let L53 = (A53 - L31 * L51 * D1 - L32 * L52 * D2) / D3;
    let L63 = (A63 - L31 * L61 * D1 - L32 * L62 * D2) / D3;

    let D4 = A44 - (L41 * L41 * D1 + L42 * L42 * D2 + L43 * L43 * D3);

    let L54 = (A54 - L41 * L51 * D1 - L42 * L52 * D2 - L43 * L53 * D3) / D4;
    let L64 = (A64 - L41 * L61 * D1 - L42 * L62 * D2 - L43 * L63 * D3) / D4;

    let D5 = A55 - (L51 * L51 * D1 + L52 * L52 * D2 + L53 * L53 * D3 + L54 * L54 * D4);

    let L65 = (A65 - L51 * L61 * D1 - L52 * L62 * D2 - L53 * L63 * D3 - L54 * L64 * D4) / D5;

    let D6 = A66 - (L61 * L61 * D1 + L62 * L62 * D2 + L63 * L63 * D3 + L64 * L64 * D4 + L65 * L65 * D5);

    let y1 = bLin.x;
    let y2 = bLin.y - L21 * y1;
    let y3 = bLin.z - L31 * y1 - L32 * y2;
    let y4 = bAng.x - L41 * y1 - L42 * y2 - L43 * y3;
    let y5 = bAng.y - L51 * y1 - L52 * y2 - L53 * y3 - L54 * y4;
    let y6 = bAng.z - L61 * y1 - L62 * y2 - L63 * y3 - L64 * y4 - L65 * y5;

    let z1 = y1 / D1;
    let z2 = y2 / D2;
    let z3 = y3 / D3;
    let z4 = y4 / D4;
    let z5 = y5 / D5;
    let z6 = y6 / D6;

    var ang : vec3<f32>;
    var lin : vec3<f32>;
    ang.z = z6;
    ang.y = z5 - L65 * ang.z;
    ang.x = z4 - L54 * ang.y - L64 * ang.z;
    lin.z = z3 - L43 * ang.x - L53 * ang.y - L63 * ang.z;
    lin.y = z2 - L32 * lin.z - L42 * ang.x - L52 * ang.y - L62 * ang.z;
    lin.x = z1 - L21 * lin.y - L31 * lin.z - L41 * ang.x - L51 * ang.y - L61 * ang.z;
    return SolveResult(lin, ang);
}

// geometricStiffnessBallSocket from joint.cpp: diag(-v[k]) with column k += v
fn gsBallSocket(k : i32, v : vec3<f32>) -> M3 {
    var m = m3diag(vec3<f32>(-v[k]));
    if (k == 0) {
        m.r0.x += v.x; m.r1.x += v.y; m.r2.x += v.z;
    } else if (k == 1) {
        m.r0.y += v.x; m.r1.y += v.y; m.r2.y += v.z;
    } else {
        m.r0.z += v.x; m.r1.z += v.y; m.r2.z += v.z;
    }
    return m;
}

// ---- primal kernel: one solved body per invocation ----

@compute @workgroup_size(64)
fn primal(@builtin(global_invocation_id) gid : vec3<u32>) {
    let slot = gid.x;
    if (slot >= colorParams.offsetCount.y) {
        return;
    }
    let bi = solvedBodies[colorParams.offsetCount.x + slot];
    let body = bodies[bi];
    let mass = body.posLin.w;
    let dt = params.dtAlphaBeta.x;
    let alpha = params.dtAlphaBeta.y;
    let invDt2 = 1.0 / (dt * dt);

    var lhsLin = m3diag(vec3<f32>(mass * invDt2));
    var lhsAng = m3diag(body.moment.xyz * invDt2);
    var lhsCross = m3zero();
    var rhsLin = (body.posLin.xyz - body.inertialLin.xyz) * (mass * invDt2);
    var rhsAng = qsub(body.posAng, body.inertialAng) * (body.moment.xyz * invDt2);

    let aStart = adjOffsets[bi];
    let aEnd = adjOffsets[bi + 1u];
    for (var k = aStart; k < aEnd; k = k + 1u) {
        let e = adjEntries[k];
        let kind = e >> 30u;
        let isA = ((e >> 29u) & 1u) == 1u;
        let idx = e & 0x1FFFFFFFu;

        if (kind == 0u || kind == 3u) {
            // Contact (Manifold::updatePrimal for a single contact point).
            // Kind 3 is a GPU manifold pair: a block of slots filled from
            // the front. An empty slot has no penalty and adds nothing.
            let slots = select(1u, 8u, kind == 3u);
            for (var q = 0u; q < slots; q = q + 1u) {
                let c = contacts[idx + q];
                if (c.penalty.x <= 0.0) {
                    break;
                }
                let ev = evalContact(c, alpha);
                let sgn = select(-1.0, 1.0, isA);
                let jLin = M3(c.n.xyz * sgn, c.t1.xyz * sgn, c.t2.xyz * sgn);
                let rW = select(ev.rBW, ev.rAW, isA);
                let jAng = M3(cross(rW, jLin.r0), cross(rW, jLin.r1), cross(rW, jLin.r2));

                // Sliding contact: stiffness of the capped friction force, with
                // PENALTY_MIN as the floor (see Manifold::updatePrimal).
                var kT = c.penalty.yz;
                if (ev.preFs > ev.bounds && ev.preFs > 0.0) {
                    kT = max(kT * (ev.bounds / ev.preFs), min(kT, vec2<f32>(PENALTY_MIN)));
                }
                let Kd = m3diag(vec3<f32>(c.penalty.x, kT));
                let jLinT = m3t(jLin);
                let jAngT = m3t(jAng);
                let jAngTk = m3m(jAngT, Kd);

                lhsLin = m3add(lhsLin, m3m(m3m(jLinT, Kd), jLin));
                lhsAng = m3add(lhsAng, m3m(jAngTk, jAng));
                lhsCross = m3add(lhsCross, m3m(jAngTk, jLin));
                rhsLin = rhsLin + m3v(jLinT, ev.F);
                rhsAng = rhsAng + m3v(jAngT, ev.F);
            }
        } else if (kind == 1u) {
            // Joint (Joint::updatePrimal)
            let j = joints[idx];
            let bA = bodies[j.header.x];
            let bB = bodies[j.header.y];
            let infLin = (j.header.z & 1u) != 0u;
            let infAng = (j.header.z & 2u) != 0u;
            let sgn = select(-1.0, 1.0, isA);

            if (dot(j.penaltyLin.xyz, j.penaltyLin.xyz) > 0.0) {
                let rAW = qrot(bA.posAng, j.rA.xyz);
                let rBW = qrot(bB.posAng, j.rB.xyz);
                let Kp = j.penaltyLin.xyz;
                var C = (bA.posLin.xyz + rAW) - (bB.posLin.xyz + rBW);
                if (infLin) {
                    C = C - j.c0Lin.xyz * alpha;
                }
                let F = Kp * C + j.lambdaLin.xyz;

                let jAng = m3skew(select(rBW, -rAW, isA));
                let jAngT = m3t(jAng);
                let jAngTk = m3m(jAngT, m3diag(Kp));

                lhsLin = m3add(lhsLin, m3diag(Kp));
                lhsAng = m3add(lhsAng, m3m(jAngTk, jAng));
                lhsCross = m3add(lhsCross, m3scale(jAngTk, sgn));

                let rG = select(-rBW, rAW, isA);
                let H = m3add(m3add(m3scale(gsBallSocket(0, rG), F.x), m3scale(gsBallSocket(1, rG), F.y)), m3scale(gsBallSocket(2, rG), F.z));
                lhsAng = m3add(lhsAng, m3diagonalize(H));

                rhsLin = rhsLin + F * sgn;
                rhsAng = rhsAng + m3v(jAngT, F);
            }

            if (dot(j.penaltyAng.xyz, j.penaltyAng.xyz) > 0.0) {
                let Ka = j.penaltyAng.xyz;
                let ta = j.c0Lin.w;
                var C = qsub(bA.posAng, bB.posAng) * ta;
                if (infAng) {
                    C = C - j.c0Ang.xyz * alpha;
                }
                let F = Ka * C + j.lambdaAng.xyz;
                lhsAng = m3add(lhsAng, m3diag(Ka * (ta * ta)));
                rhsAng = rhsAng + F * (sgn * ta);
            }
        } else if (kind == 2u) {
            // Spring (Spring::updatePrimal)
            let sp = springs[idx];
            let bA = bodies[sp.header.x];
            let bB = bodies[sp.header.y];
            let pA = bA.posLin.xyz + qrot(bA.posAng, sp.rA.xyz);
            let pB = bB.posLin.xyz + qrot(bB.posAng, sp.rB.xyz);
            let d = pA - pB;
            let dLen = length(d);
            if (dLen > 1.0e-6) {
                let n = d / dLen;
                let stiffness = sp.rB.w;
                let f = stiffness * (dLen - sp.rA.w);
                var jLin : vec3<f32>;
                var jAng : vec3<f32>;
                if (isA) {
                    let rWorld = qrot(bA.posAng, sp.rA.xyz);
                    jLin = n;
                    jAng = cross(rWorld, n);
                } else {
                    let rWorld = qrot(bB.posAng, sp.rB.xyz);
                    jLin = -n;
                    jAng = -cross(rWorld, n);
                }
                lhsLin = m3add(lhsLin, m3scale(m3outer(jLin, jLin), stiffness));
                lhsAng = m3add(lhsAng, m3scale(m3outer(jAng, jAng), stiffness));
                lhsCross = m3add(lhsCross, m3scale(m3outer(jAng, jLin), stiffness));
                rhsLin = rhsLin + jLin * f;
                rhsAng = rhsAng + jAng * f;
            }
        }
    }

    let dx = ldlSolve(lhsLin, lhsAng, lhsCross, -rhsLin, -rhsAng);
    bodies[bi].posLin = vec4<f32>(body.posLin.xyz + dx.lin, mass);
    bodies[bi].posAng = qaddBounded(body.posAng, dx.ang, body.initialAng);
}

)" R"(
// ---- constraint dual kernel: contacts and joints fused into one dispatch
// over the combined index range (Manifold::updateDual / Joint::updateDual).
// The two halves touch disjoint state (contacts[] vs joints[]), so fusing
// them is order-equivalent to the old back-to-back dispatches. ----

fn contactDualOne(i : u32) {
    let alpha = params.dtAlphaBeta.y;
    let betaLin = params.dtAlphaBeta.z;
    let c = contacts[i];
    if (c.penalty.x <= 0.0) {
        return; // empty slot of a GPU pair
    }
    let ev = evalContact(c, alpha);

    var pen = c.penalty.xyz;
    var stick = c.lambda.w;
    if (ev.F.x < 0.0) {
        pen.x = min(pen.x + betaLin * abs(ev.C.x), PENALTY_MAX);
    }
    if (ev.preFs <= ev.bounds) {
        pen.y = min(pen.y + betaLin * abs(ev.C.y), PENALTY_MAX);
        pen.z = min(pen.z + betaLin * abs(ev.C.z), PENALTY_MAX);
        stick = select(0.0, 1.0, length(ev.C.yz) < STICK_THRESH);
    } else {
        stick = 0.0; // sliding lets go of the stuck location (Manifold::updateDual)
    }
    contacts[i].lambda = vec4<f32>(ev.F, stick);
    contacts[i].penalty = vec4<f32>(pen, c.penalty.w);
}

fn jointDualOne(i : u32) {
    let alpha = params.dtAlphaBeta.y;
    let betaLin = params.dtAlphaBeta.z;
    let betaAng = params.dtAlphaBeta.w;
    var j = joints[i];
    let bA = bodies[j.header.x];
    let bB = bodies[j.header.y];
    let infLin = (j.header.z & 1u) != 0u;
    let infAng = (j.header.z & 2u) != 0u;

    if (dot(j.penaltyLin.xyz, j.penaltyLin.xyz) > 0.0) {
        var C = (bA.posLin.xyz + qrot(bA.posAng, j.rA.xyz)) - (bB.posLin.xyz + qrot(bB.posAng, j.rB.xyz));
        if (infLin) {
            C = C - j.c0Lin.xyz * alpha;
            j.lambdaLin = vec4<f32>(j.penaltyLin.xyz * C + j.lambdaLin.xyz, j.lambdaLin.w);
        }
        let cap = min(j.rA.w, PENALTY_MAX);
        j.penaltyLin = vec4<f32>(min(j.penaltyLin.xyz + abs(C) * betaLin, vec3<f32>(cap)), j.penaltyLin.w);
    }

    if (dot(j.penaltyAng.xyz, j.penaltyAng.xyz) > 0.0) {
        let ta = j.c0Lin.w;
        var C = qsub(bA.posAng, bB.posAng) * ta;
        if (infAng) {
            C = C - j.c0Ang.xyz * alpha;
            j.lambdaAng = vec4<f32>(j.penaltyAng.xyz * C + j.lambdaAng.xyz, j.lambdaAng.w);
        }
        let cap = min(j.rB.w, PENALTY_MAX);
        j.penaltyAng = vec4<f32>(min(j.penaltyAng.xyz + abs(C) * betaAng, vec3<f32>(cap)), j.penaltyAng.w);
    }

    // Fracture test
    let fracture = j.c0Ang.w;
    if (dot(j.lambdaAng.xyz, j.lambdaAng.xyz) > fracture * fracture) {
        j.penaltyLin = vec4<f32>(0.0);
        j.penaltyAng = vec4<f32>(0.0);
        j.lambdaLin = vec4<f32>(0.0);
        j.lambdaAng = vec4<f32>(0.0);
        j.header.z = j.header.z | 4u;
    }

    joints[i] = j;
}

@compute @workgroup_size(64)
fn constraintDual(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;
    let contactCount = params.counts.y;
    if (i < contactCount) {
        contactDualOne(i);
        return;
    }
    let ji = i - contactCount;
    if (ji < params.counts.z) {
        jointDualOne(ji);
    }
}

)" R"(
// ---- GPU sphere narrowphase: sphere-sphere, dynamic sphere vs box, dynamic
// sphere vs cylinder (the box or cylinder static or moving). Exact ports of
// addRoundContact / collideRoundBox (sphere path) / collideCylinderRound at
// q- positions, plus
// Manifold::initialize's warmstart for sphere contacts. Each pair keeps
// (lambdaN, penaltyN, penaltyT1, penaltyT2): tangential stiffness carries
// over, the friction force does not (see Manifold::initialize). ----

struct NarrowphaseHit {
    hit : bool,
    nAB : vec3<f32>,  // normal from A to B (basis row 0 = -nAB)
    xA : vec3<f32>,
    xB : vec3<f32>,
};

fn closestPointOnSegmentW(a : vec3<f32>, b : vec3<f32>, p : vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let denom = dot(ab, ab);
    if (denom < 1.0e-6) {
        return a;
    }
    let t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
    return a + ab * t;
}

// Port of thinStaticBoxSide: a flat box answers with its top, a wall with the
// face on the side the sphere was on a step ago.
fn thinStaticBoxSide(axisDir : vec3<f32>, sphere : Body, box : Body, dt : f32) -> f32 {
    if (abs(axisDir.z) >= 0.5) {
        return select(-1.0, 1.0, axisDir.z >= 0.0);
    }
    let before = sphere.initialLin.xyz - (sphere.velocity.xyz - box.velocity.xyz) * dt - box.initialLin.xyz;
    return select(-1.0, 1.0, dot(before, axisDir) >= 0.0);
}

// Port of collideRoundBox for a sphere vs a box at q-. Returns the
// box->sphere normal, the surface point on the box, and whether contact
// exists. Branch order matches the CPU exactly: thin-static-top (static box
// only), inside-box (swept, else the exit face: a static box's thinnest
// axis, a moving box's face against the relative motion or its nearest
// face), separated (swept or none).
fn sphereBoxContact(sphere : Body, box : Body, dt : f32,
                          normalOut : ptr<function, vec3<f32>>,
                          xBoxOut : ptr<function, vec3<f32>>) -> bool {
    let center = sphere.initialLin.xyz;
    let radius = sphere.shape.x;
    let boxCenter = box.initialLin.xyz;
    let half = box.halfSize.xyz;
    let ax0 = qrot(box.initialAng, vec3<f32>(1.0, 0.0, 0.0));
    let ax1 = qrot(box.initialAng, vec3<f32>(0.0, 1.0, 0.0));
    let ax2 = qrot(box.initialAng, vec3<f32>(0.0, 0.0, 1.0));
    var axes = array<vec3<f32>, 3>(ax0, ax1, ax2);
    var halfArr = array<f32, 3>(half.x, half.y, half.z);

    // Thin static box top (collideThinStaticBoxTopRound, sphere case). A
    // moving box has no top.
    let boxStatic = box.posLin.w <= 0.0;
    var thinAxis = 0;
    if (halfArr[1] < halfArr[thinAxis]) { thinAxis = 1; }
    if (halfArr[2] < halfArr[thinAxis]) { thinAxis = 2; }
    let axisA = (thinAxis + 1) % 3;
    let axisB = (thinAxis + 2) % 3;
    if (boxStatic && halfArr[thinAxis] * 4.0 <= min(halfArr[axisA], halfArr[axisB])) {
        let sign = thinStaticBoxSide(axes[thinAxis], sphere, box, dt);
        let normal = axes[thinAxis] * sign;
        let d = center - boxCenter;
        var local = vec3<f32>(dot(d, ax0), dot(d, ax1), dot(d, ax2));
        var localArr = array<f32, 3>(local.x, local.y, local.z);
        let signedDistance = localArr[thinAxis] * sign - halfArr[thinAxis];
        var inRange = signedDistance <= radius;
        for (var axis = 0; axis < 3; axis++) {
            if (axis == thinAxis) { continue; }
            // Only while the centre is over the plate (see thinStaticBoxTopContact).
            if (localArr[axis] < -halfArr[axis] || localArr[axis] > halfArr[axis]) {
                inRange = false;
            }
        }
        if (inRange) {
            localArr[thinAxis] = halfArr[thinAxis] * sign;
            for (var axis = 0; axis < 3; axis++) {
                if (axis != thinAxis) {
                    localArr[axis] = clamp(localArr[axis], -halfArr[axis], halfArr[axis]);
                }
            }
            *normalOut = normal;
            *xBoxOut = boxCenter + ax0 * localArr[0] + ax1 * localArr[1] + ax2 * localArr[2];
            return true;
        }
        // Thin static box, sphere out of range: the CPU falls through to the
        // general path below.
    }

    let d = center - boxCenter;
    let local = vec3<f32>(dot(d, ax0), dot(d, ax1), dot(d, ax2));
    let closest = boxCenter
        + ax0 * clamp(local.x, -half.x, half.x)
        + ax1 * clamp(local.y, -half.y, half.y)
        + ax2 * clamp(local.z, -half.z, half.z);
    var boxToRound = center - closest;
    var distSq = dot(boxToRound, boxToRound);
    var surface = closest;

    let inside = abs(local.x) <= half.x && abs(local.y) <= half.y && abs(local.z) <= half.z;

    // Swept sphere vs expanded box (sweptSphereBoxContact), along the
    // sphere's velocity relative to the box.
    var sweptHit = false;
    var sweptNormal = vec3<f32>(0.0);
    var sweptPoint = vec3<f32>(0.0);
    let vel = sphere.velocity.xyz - box.velocity.xyz;
    if (dt > 0.0 && dot(vel, vel) >= 1.0e-6) {
        let p1 = center - boxCenter;
        let p0 = p1 - vel * dt;
        let l0 = vec3<f32>(dot(p0, ax0), dot(p0, ax1), dot(p0, ax2));
        let l1 = vec3<f32>(dot(p1, ax0), dot(p1, ax1), dot(p1, ax2));
        let deltaL = l1 - l0;
        let expanded = half + vec3<f32>(radius);
        var l0Arr = array<f32, 3>(l0.x, l0.y, l0.z);
        var dArr = array<f32, 3>(deltaL.x, deltaL.y, deltaL.z);
        var expArr = array<f32, 3>(expanded.x, expanded.y, expanded.z);
        var tEnter = 0.0;
        var tExit = 1.0;
        var hitAxis = -1;
        var hitSign = 1.0;
        var rejected = false;
        for (var axis = 0; axis < 3; axis++) {
            if (abs(dArr[axis]) < 1.0e-6) {
                if (l0Arr[axis] < -expArr[axis] || l0Arr[axis] > expArr[axis]) {
                    rejected = true;
                }
                continue;
            }
            let invD = 1.0 / dArr[axis];
            var t0 = (-expArr[axis] - l0Arr[axis]) * invD;
            var t1v = (expArr[axis] - l0Arr[axis]) * invD;
            var sgn = -1.0;
            if (t0 > t1v) {
                let tmp = t0;
                t0 = t1v;
                t1v = tmp;
                sgn = 1.0;
            }
            if (t0 > tEnter) {
                tEnter = t0;
                hitAxis = axis;
                hitSign = sgn;
            }
            tExit = min(tExit, t1v);
            if (tEnter > tExit) {
                rejected = true;
            }
        }
        if (!rejected && hitAxis >= 0 && tEnter >= 0.0 && tEnter <= 1.0) {
            let hitLocal = l0 + deltaL * tEnter;
            var surf = array<f32, 3>(hitLocal.x, hitLocal.y, hitLocal.z);
            surf[hitAxis] = halfArr[hitAxis] * hitSign;
            for (var axis = 0; axis < 3; axis++) {
                if (axis != hitAxis) {
                    surf[axis] = clamp(surf[axis], -halfArr[axis], halfArr[axis]);
                }
            }
            sweptNormal = axes[hitAxis] * hitSign;
            sweptPoint = boxCenter + ax0 * surf[0] + ax1 * surf[1] + ax2 * surf[2];
            sweptHit = true;
        }
    }

    if (inside) {
        if (sweptHit) {
            boxToRound = sweptNormal;
            surface = sweptPoint;
            distSq = 1.0;
        } else {
            var axis = 0;
            var sign = select(-1.0, 1.0, local.x >= 0.0);
            if (boxStatic) {
                // Static box: exit along the thinnest axis, by thinStaticBoxSide.
                if (halfArr[1] < halfArr[axis]) { axis = 1; }
                if (halfArr[2] < halfArr[axis]) { axis = 2; }
                sign = thinStaticBoxSide(axes[axis], sphere, box, dt);
            } else if (dot(vel, vel) > 1.0e-6) {
                // Moving box: the face that most opposes the relative motion.
                var bestDot = -3.0e38;
                for (var candidateAxis = 0; candidateAxis < 3; candidateAxis++) {
                    for (var candidateSide = 0; candidateSide < 2; candidateSide++) {
                        let candidateSign = select(1.0, -1.0, candidateSide == 0);
                        let against = dot(axes[candidateAxis] * candidateSign, -vel);
                        if (against > bestDot) {
                            bestDot = against;
                            axis = candidateAxis;
                            sign = candidateSign;
                        }
                    }
                }
            } else {
                // Moving box, no relative motion: the nearest face.
                var bestDistance = half.x - abs(local.x);
                let distanceY = half.y - abs(local.y);
                if (distanceY < bestDistance) {
                    axis = 1;
                    sign = select(-1.0, 1.0, local.y >= 0.0);
                    bestDistance = distanceY;
                }
                let distanceZ = half.z - abs(local.z);
                if (distanceZ < bestDistance) {
                    axis = 2;
                    sign = select(-1.0, 1.0, local.z >= 0.0);
                }
            }
            var surf = array<f32, 3>(local.x, local.y, local.z);
            surf[axis] = halfArr[axis] * sign;
            surface = boxCenter + ax0 * surf[0] + ax1 * surf[1] + ax2 * surf[2];
            boxToRound = axes[axis] * sign;
            distSq = 1.0;
        }
    } else if (distSq > radius * radius) {
        if (!sweptHit) {
            return false;
        }
        boxToRound = sweptNormal;
        surface = sweptPoint;
        distSq = 1.0;
    }

    var normal = vec3<f32>(0.0, 0.0, 1.0);
    if (distSq > 1.0e-6) {
        normal = boxToRound / sqrt(distSq);
    }
    *normalOut = normal;
    *xBoxOut = surface;
    return true;
}

)" R"(
@compute @workgroup_size(64)
fn sphereNarrowphase(@builtin(global_invocation_id) gid : vec3<u32>) {
    let p = gid.x;
    if (p >= params.sphere.x) {
        return;
    }
    let base = params.sphere.y + p * 4u;
    let ia = adjEntries[base];
    let ib = adjEntries[base + 1u];
    let stateSlot = adjEntries[base + 2u];
    let fresh = adjEntries[base + 3u];
    let slot = params.sphere.z + p;

    let bA = bodies[ia];
    let bB = bodies[ib];
    let stA = bA.moment.w;
    let stB = bB.moment.w;
    var rec : ContactC; // zero-initialized; a non-overlapping pair contributes nothing
    // Flag bit0: a cylinder's contact with a sphere is a rolling contact
    // (MANIFOLD_FEATURE_ROLLING), solved with the offset the cylinder had when
    // the step began. It only matters for a cylinder that turns.
    rec.header = vec4<u32>(ia, ib, select(0u, 1u, stA == 3.0 || stB == 3.0), 0u);

    // Contacts are generated at q- (pre-warmstart positions), like the CPU.
    var result : NarrowphaseHit;
    result.hit = false;

    if (stA == 1.0 && stB == 1.0) {
        // Sphere-sphere (addRoundContact).
        let delta = bB.initialLin.xyz - bA.initialLin.xyz;
        let radiusSum = bA.shape.x + bB.shape.x;
        let distSq = dot(delta, delta);
        if (distSq <= radiusSum * radiusSum) {
            var nAB = vec3<f32>(1.0, 0.0, 0.0);
            if (distSq > 1.0e-6) {
                nAB = delta / sqrt(distSq);
            }
            result.hit = true;
            result.nAB = nAB;
            result.xA = bA.initialLin.xyz + nAB * bA.shape.x;
            result.xB = bB.initialLin.xyz - nAB * bB.shape.x;
        }
    } else if ((stA == 1.0 && stB == 0.0) || (stA == 0.0 && stB == 1.0)) {
        // Dynamic sphere vs box (collideRoundBox, sphere path).
        let roundIsA = stA == 1.0;
        var sphere = bA;
        var box = bB;
        if (!roundIsA) {
            sphere = bB;
            box = bA;
        }
        var normalBoxToRound = vec3<f32>(0.0);
        var xBox = vec3<f32>(0.0);
        if (sphereBoxContact(sphere, box, params.dtAlphaBeta.x, &normalBoxToRound, &xBox)) {
            let xRound = sphere.initialLin.xyz - normalBoxToRound * sphere.shape.x;
            result.hit = true;
            if (roundIsA) {
                result.nAB = -normalBoxToRound;
                result.xA = xRound;
                result.xB = xBox;
            } else {
                result.nAB = normalBoxToRound;
                result.xA = xBox;
                result.xB = xRound;
            }
        }
    } else {
        // Dynamic sphere vs cylinder (collideCylinderRound).
        let cylinderIsA = stA == 3.0;
        var sphere = bB;
        var cyl = bA;
        if (!cylinderIsA) {
            sphere = bA;
            cyl = bB;
        }
        // The cylinder's real surface: flat caps, round side, rims.
        let axis = qrot(cyl.initialAng, vec3<f32>(0.0, 0.0, 1.0));
        let cylRadius = cyl.shape.x;
        let cylHalf = cyl.shape.y;
        let sphRadius = sphere.shape.x;
        let d = sphere.initialLin.xyz - cyl.initialLin.xyz;
        let t = dot(d, axis);
        let radial = d - axis * t;
        let radialLen = length(radial);
        var normal = vec3<f32>(0.0, 0.0, 1.0); // cylinder to sphere
        var xCyl = cyl.initialLin.xyz;
        var hit = false;
        if (radialLen <= cylRadius && abs(t) <= cylHalf) {
            var radialDir = vec3<f32>(0.0);
            if (radialLen > 1.0e-6) {
                radialDir = radial / radialLen;
            } else {
                let tangent = select(vec3<f32>(0.0, -axis.z, axis.y), vec3<f32>(-axis.y, axis.x, 0.0), abs(axis.x) > abs(axis.z));
                radialDir = normalize(tangent);
            }
            if (cylRadius - radialLen < cylHalf - abs(t)) {
                normal = radialDir;
                xCyl = cyl.initialLin.xyz + axis * t + radialDir * cylRadius;
            } else {
                normal = axis * select(-1.0, 1.0, t >= 0.0);
                xCyl = cyl.initialLin.xyz + radial + normal * cylHalf;
            }
            hit = true;
        } else {
            var scale = 1.0;
            if (radialLen > cylRadius) {
                scale = cylRadius / radialLen;
            }
            xCyl = cyl.initialLin.xyz + axis * clamp(t, -cylHalf, cylHalf) + radial * scale;
            let gap = sphere.initialLin.xyz - xCyl;
            let distSq = dot(gap, gap);
            if (distSq <= sphRadius * sphRadius && distSq > 1.0e-6) {
                normal = gap / sqrt(distSq);
                hit = true;
            }
        }
        if (hit) {
            let xSph = sphere.initialLin.xyz - normal * sphRadius;
            result.hit = true;
            if (cylinderIsA) {
                result.nAB = normal;
                result.xA = xCyl;
                result.xB = xSph;
            } else {
                result.nAB = -normal;
                result.xA = xSph;
                result.xB = xCyl;
            }
        }
    }

    if (result.hit) {
        let n = -result.nAB; // basis row 0 points from B to A
        var t1 = select(vec3<f32>(0.0, -n.z, n.y), vec3<f32>(-n.y, n.x, 0.0), abs(n.x) > abs(n.z));
        t1 = normalize(t1);
        let t2 = cross(n, t1);
        let diff = result.xA - result.xB;
        let c0 = vec3<f32>(dot(n, diff) + params.misc.y, dot(t1, diff), dot(t2, diff));

        let mu = sqrt(bA.shape.z * bB.shape.z);
        var lambda = vec3<f32>(0.0);
        var penalty = vec3<f32>(PENALTY_MIN);
        if (fresh == 0u) {
            let st = sphereState[stateSlot];
            lambda.x = st.x * params.dtAlphaBeta.y * params.misc.x;
            penalty.x = clamp(st.y * params.misc.x, PENALTY_MIN, PENALTY_MAX);
            if (mu > 0.0) {
                penalty.y = clamp(st.z * params.misc.x, PENALTY_MIN, PENALTY_MAX);
                penalty.z = clamp(st.w * params.misc.x, PENALTY_MIN, PENALTY_MAX);
            }
        }

        // Local offsets (addContact): needed by contactOffsetWorld for the
        // box/cylinder side; the sphere side ignores them.
        let rAL = qrot(qconj(bA.initialAng), result.xA - bA.initialLin.xyz);
        let rBL = qrot(qconj(bB.initialAng), result.xB - bB.initialLin.xyz);

        rec.n = vec4<f32>(n, mu);
        // Running surfaces (Manifold::surfaceShift): world surface velocity
        // rides in the spare w of shape, velocity and halfSize.
        let surface = vec3<f32>(bA.shape.w - bB.shape.w, bA.velocity.w - bB.velocity.w, bA.halfSize.w - bB.halfSize.w)
            * params.dtAlphaBeta.x;
        rec.t1 = vec4<f32>(t1, dot(t1, surface));
        rec.t2 = vec4<f32>(t2, dot(t2, surface));
        rec.rA = vec4<f32>(rAL, 0.0);
        rec.rB = vec4<f32>(rBL, 0.0);
        rec.c0 = vec4<f32>(c0, 0.0);
        rec.lambda = vec4<f32>(lambda, 0.0);
        rec.penalty = vec4<f32>(penalty, 0.0);
    }
    contacts[slot] = rec;
}

@compute @workgroup_size(64)
fn spherePersist(@builtin(global_invocation_id) gid : vec3<u32>) {
    let p = gid.x;
    if (p >= params.sphere.x) {
        return;
    }
    let base = params.sphere.y + p * 4u;
    let stateSlot = adjEntries[base + 2u];
    let slot = params.sphere.z + p;
    let c = contacts[slot];
    sphereState[stateSlot] = vec4<f32>(c.lambda.x, c.penalty.xyz);
}
)";

// Pair -> state slot map: a flat open-addressed table (key 0 = empty; a
// denseId pair key is always >= 1).
struct PairSlotTable
{
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals;
    size_t count = 0;
    std::vector<uint32_t> lastSeen;
    std::vector<uint32_t> freeList;

    static uint64_t pairKey(const Rigid *a, const Rigid *b)
    {
        uint32_t lo = a->denseId < b->denseId ? a->denseId : b->denseId;
        uint32_t hi = a->denseId < b->denseId ? b->denseId : a->denseId;
        return ((uint64_t)lo << 32) | hi;
    }

    static size_t hash(uint64_t key, size_t mask)
    {
        key *= 0x9E3779B97F4A7C15ull;
        key ^= key >> 32;
        return (size_t)key & mask;
    }

    void grow()
    {
        size_t newCap = keys.empty() ? 4096 : keys.size() * 2;
        std::vector<uint64_t> oldKeys;
        std::vector<uint32_t> oldVals;
        oldKeys.swap(keys);
        oldVals.swap(vals);
        keys.assign(newCap, 0);
        vals.assign(newCap, 0);
        size_t mask = newCap - 1;
        for (size_t i = 0; i < oldKeys.size(); ++i)
        {
            if (oldKeys[i] == 0)
                continue;
            size_t idx = hash(oldKeys[i], mask);
            while (keys[idx] != 0)
                idx = (idx + 1) & mask;
            keys[idx] = oldKeys[i];
            vals[idx] = oldVals[i];
        }
    }

    // Read-only probe. Distinct keys map to distinct slots, so the lastSeen
    // update is a disjoint per-slot write and this is safe to call from
    // parallel workers as long as nothing inserts concurrently.
    uint32_t probe(uint64_t key, bool &fresh, uint32_t frameIndex)
    {
        if (keys.empty())
            return UINT32_MAX;
        size_t mask = keys.size() - 1;
        size_t idx = hash(key, mask);
        while (keys[idx] != 0)
        {
            if (keys[idx] == key)
            {
                uint32_t slot = vals[idx];
                fresh = lastSeen[slot] + 1 != frameIndex;
                lastSeen[slot] = frameIndex;
                return slot;
            }
            idx = (idx + 1) & mask;
        }
        return UINT32_MAX;
    }

    uint32_t acquire(uint64_t key, bool &fresh, uint32_t frameIndex)
    {
        if (keys.empty() || count * 10 >= keys.size() * 7)
            grow();
        size_t mask = keys.size() - 1;
        size_t idx = hash(key, mask);
        while (keys[idx] != 0)
        {
            if (keys[idx] == key)
            {
                uint32_t slot = vals[idx];
                fresh = lastSeen[slot] + 1 != frameIndex;
                lastSeen[slot] = frameIndex;
                return slot;
            }
            idx = (idx + 1) & mask;
        }
        fresh = true;
        uint32_t slot;
        if (!freeList.empty())
        {
            slot = freeList.back();
            freeList.pop_back();
        }
        else
        {
            slot = (uint32_t)lastSeen.size();
            lastSeen.push_back(0);
        }
        lastSeen[slot] = frameIndex;
        keys[idx] = key;
        vals[idx] = slot;
        count++;
        return slot;
    }

    void retire(uint32_t frameIndex)
    {
        if ((frameIndex & 255u) != 0u || keys.empty())
            return;
        // Rebuild the table keeping only recently seen pairs (no tombstones).
        std::vector<uint64_t> oldKeys;
        std::vector<uint32_t> oldVals;
        oldKeys.swap(keys);
        oldVals.swap(vals);
        keys.assign(oldKeys.size(), 0);
        vals.assign(oldKeys.size(), 0);
        count = 0;
        size_t mask = keys.size() - 1;
        for (size_t i = 0; i < oldKeys.size(); ++i)
        {
            if (oldKeys[i] == 0)
                continue;
            uint32_t slot = oldVals[i];
            if (lastSeen[slot] + 64 < frameIndex)
            {
                freeList.push_back(slot);
                continue;
            }
            size_t idx = hash(oldKeys[i], mask);
            while (keys[idx] != 0)
                idx = (idx + 1) & mask;
            keys[idx] = oldKeys[i];
            vals[idx] = oldVals[i];
            count++;
        }
    }
};

struct WebGpuAvbdBackend : PhysicsBackend
{
    WebGpuDevice *ctx;

    wgpu::BindGroupLayout group0Layout;
    wgpu::BindGroupLayout group1Layout;
    wgpu::ComputePipeline primalPipeline;
    wgpu::ComputePipeline constraintDualPipeline;
    wgpu::ComputePipeline sphereNarrowphasePipeline;
    wgpu::ComputePipeline spherePersistPipeline;
    wgpu::BindGroupLayout pairLayout;
    wgpu::ComputePipeline pairNarrowphasePipeline;
    wgpu::ComputePipeline pairPersistPipeline;
    bool pipelinesFailed = false;

    wgpu::Buffer paramsBuffer;
    wgpu::Buffer colorParamsBuffer;
    wgpu::Buffer bodiesBuffer;
    wgpu::Buffer contactsBuffer;
    wgpu::Buffer jointsBuffer;
    wgpu::Buffer springsBuffer;
    wgpu::Buffer adjOffsetsBuffer;
    wgpu::Buffer adjEntriesBuffer;
    wgpu::Buffer solvedBodiesBuffer;
    wgpu::Buffer sphereStateBuffer;
    wgpu::Buffer pairStateBuffer;
    wgpu::Buffer pairFlagsBuffer;
    wgpu::Buffer combinedReadback; // bodies + cpu contacts + joints + pair flags, one map
    uint64_t readbackContactsOffset = 0;
    uint64_t readbackJointsOffset = 0;
    uint64_t readbackPairFlagsOffset = 0;
    uint64_t cpuContactsReadbackCapacity = 0;
    uint64_t readbackTotalBytes = 0;

    uint64_t bodiesCapacity = 0;
    uint64_t contactsCapacity = 0;
    uint64_t jointsCapacity = 0;
    uint64_t springsCapacity = 0;
    uint64_t adjOffsetsCapacity = 0;
    uint64_t adjEntriesCapacity = 0;
    uint64_t solvedBodiesCapacity = 0;
    uint64_t sphereStateCapacity = 0;
    uint64_t pairStateCapacity = 0;
    uint64_t pairFlagsCapacity = 0;
    uint32_t colorSlotsCapacity = 0;

    wgpu::BindGroup bindGroup0;
    wgpu::BindGroup bindGroup1;
    wgpu::BindGroup pairBindGroup;
    bool bindGroupsDirty = true;

    // Per-frame staging (reused to avoid realloc churn)
    std::vector<Rigid *> bodyPtrs;
    std::vector<uint32_t> bodyIndexByDenseId;
    std::vector<GpuAvbdBody> gpuBodies;
    std::vector<GpuAvbdContact> gpuContacts;
    std::vector<GpuAvbdJoint> gpuJoints;
    std::vector<GpuAvbdSpring> gpuSprings;
    std::vector<std::pair<Manifold *, int>> contactRefs;
    std::vector<Joint *> jointRefs;
    std::vector<uint32_t> adjCursor;
    std::vector<uint32_t> adjOffsetsFlat;
    std::vector<uint32_t> adjEntriesFlat;
    std::vector<uint32_t> adjPartnersFlat;                  // CPU-only: partner body per adjacency entry, for coloring
    std::vector<std::pair<uint32_t, uint32_t>> pairBodies;  // per sphere pair: (ia, ib) from the parallel probe pass
    std::vector<int> bodyColors;
    std::vector<uint32_t> solvedBodiesFlat;
    std::vector<std::pair<uint32_t, uint32_t>> colorRanges; // offset, count
    std::vector<uint8_t> colorSlotStaging;

    float frameWaitMs = 0.0f; // accumulated synchronous map-wait time this step
    bool warnedFallback = false;
    bool gpuBroken = false; // permanent CPU fallback after device errors
    unsigned int errorCountAtStepStart = 0;

    // GPU-resident contact state: the CPU assigns each persistent pair a
    // stable state slot (so the GPU never hashes), and the GPU narrowphase
    // warmstarts from it across frames.
    std::vector<std::pair<Rigid *, Rigid *>> spherePairScratch;
    PairSlotTable sphereSlots;
    std::vector<std::pair<Rigid *, Rigid *>> manifoldPairScratch;
    std::vector<std::pair<uint32_t, uint32_t>> manifoldPairBodies;
    PairSlotTable manifoldSlots;
    std::vector<uint32_t> manifoldPairFlags; // read back: bit0 touching, bit1 rolling, bit2/3 cylinder A/B on its side
    uint32_t frameIndex = 0;
    uint32_t spherePairBase = 0;
    uint32_t cpuContactBase = 0;
    uint32_t manifoldPairBase = 0;
    uint32_t manifoldContactBase = 0;

    explicit WebGpuAvbdBackend(WebGpuDevice *device) : ctx(device) {}

    const char *name() const override { return "WebGPU AVBD"; }

    void step(Solver &solver) override;

    bool ensurePipelines();
    bool ensureBuffers(uint64_t bodyCount, uint64_t contactCount, uint64_t jointCount,
                       uint64_t springCount, uint64_t adjOffsetCount, uint64_t adjEntryCount,
                       uint64_t solvedCount, uint32_t colorCount);
    void buildFrame(Solver &solver);
    bool runGpuIterations(Solver &solver);
    bool readbackAndApply(Solver &solver);
    void applyGpuPairRollingFriction(Solver &solver);
    void applyManifoldPairRollingResistance(Solver &solver);

    wgpu::Buffer makeBuffer(uint64_t bytes, wgpu::BufferUsage usage)
    {
        wgpu::BufferDescriptor desc = {};
        desc.size = bytes;
        desc.usage = usage;
        return ctx->device.CreateBuffer(&desc);
    }

    // preserve: carry the old contents into the grown buffer. Needed for
    // state that lives only on the GPU (sphere warmstart); buffers that are
    // fully re-uploaded every frame skip the copy.
    bool growStorage(wgpu::Buffer &buf, uint64_t &capacityBytes, uint64_t neededBytes, bool copySrc,
                     bool preserve = false)
    {
        if (buf != nullptr && capacityBytes >= neededBytes)
            return true;
        uint64_t newCap = capacityBytes > 0 ? capacityBytes : 4096;
        while (newCap < neededBytes)
            newCap *= 2;
        wgpu::BufferUsage usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        if (copySrc || preserve)
            usage = usage | wgpu::BufferUsage::CopySrc;
        wgpu::Buffer old = buf;
        uint64_t oldCap = capacityBytes;
        buf = makeBuffer(newCap, usage);
        if (preserve && old != nullptr && buf != nullptr && oldCap > 0)
        {
            wgpu::CommandEncoder encoder = ctx->device.CreateCommandEncoder();
            encoder.CopyBufferToBuffer(old, 0, buf, 0, oldCap);
            wgpu::CommandBuffer commands = encoder.Finish();
            ctx->queue.Submit(1, &commands);
        }
        capacityBytes = newCap;
        bindGroupsDirty = true;
        return buf != nullptr;
    }

    bool mapReadback(wgpu::Buffer &buf, uint64_t bytes, const void **outPtr)
    {
        Clock::time_point waitBegin = Clock::now();
        bool mapDone = false;
        wgpu::MapAsyncStatus mapStatus = wgpu::MapAsyncStatus::Error;
        wgpu::Future mapFuture = buf.MapAsync(
            wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::WaitAnyOnly,
            [&](wgpu::MapAsyncStatus status, wgpu::StringView)
            {
                mapDone = true;
                mapStatus = status;
            });
        if (ctx->instance.WaitAny(mapFuture, UINT64_MAX) != wgpu::WaitStatus::Success ||
            !mapDone || mapStatus != wgpu::MapAsyncStatus::Success)
        {
            frameWaitMs += elapsedMsAvbd(waitBegin, Clock::now());
            return false;
        }
        frameWaitMs += elapsedMsAvbd(waitBegin, Clock::now());
        *outPtr = buf.GetConstMappedRange(0, bytes);
        return *outPtr != nullptr;
    }
};

bool WebGpuAvbdBackend::ensurePipelines()
{
    if (pipelinesFailed)
        return false;
    if (primalPipeline != nullptr)
        return true;

    wgpu::ShaderSourceWGSL wgsl = {};
    wgsl.code = AVBD_SOLVER_WGSL;
    wgpu::ShaderModuleDescriptor shaderDesc = {};
    shaderDesc.nextInChain = &wgsl;
    wgpu::ShaderModule shader = ctx->device.CreateShaderModule(&shaderDesc);
    if (shader == nullptr)
    {
        pipelinesFailed = true;
        return false;
    }

    wgpu::BindGroupLayoutEntry g0[9] = {};
    g0[0].binding = 0;
    g0[0].visibility = wgpu::ShaderStage::Compute;
    g0[0].buffer.type = wgpu::BufferBindingType::Uniform;
    for (int i = 1; i <= 3; ++i)
    {
        g0[i].binding = (uint32_t)i;
        g0[i].visibility = wgpu::ShaderStage::Compute;
        g0[i].buffer.type = wgpu::BufferBindingType::Storage;
    }
    for (int i = 4; i <= 7; ++i)
    {
        g0[i].binding = (uint32_t)i;
        g0[i].visibility = wgpu::ShaderStage::Compute;
        g0[i].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
    }
    g0[8].binding = 8;
    g0[8].visibility = wgpu::ShaderStage::Compute;
    g0[8].buffer.type = wgpu::BufferBindingType::Storage;
    wgpu::BindGroupLayoutDescriptor g0Desc = {};
    g0Desc.entryCount = 9;
    g0Desc.entries = g0;
    group0Layout = ctx->device.CreateBindGroupLayout(&g0Desc);

    wgpu::BindGroupLayoutEntry g1[1] = {};
    g1[0].binding = 0;
    g1[0].visibility = wgpu::ShaderStage::Compute;
    g1[0].buffer.type = wgpu::BufferBindingType::Uniform;
    g1[0].buffer.hasDynamicOffset = true;
    wgpu::BindGroupLayoutDescriptor g1Desc = {};
    g1Desc.entryCount = 1;
    g1Desc.entries = g1;
    group1Layout = ctx->device.CreateBindGroupLayout(&g1Desc);

    if (group0Layout == nullptr || group1Layout == nullptr)
    {
        pipelinesFailed = true;
        return false;
    }

    wgpu::BindGroupLayout layouts[2] = {group0Layout, group1Layout};
    wgpu::PipelineLayoutDescriptor layoutDesc = {};
    layoutDesc.bindGroupLayoutCount = 2;
    layoutDesc.bindGroupLayouts = layouts;
    wgpu::PipelineLayout pipelineLayout = ctx->device.CreatePipelineLayout(&layoutDesc);
    if (pipelineLayout == nullptr)
    {
        pipelinesFailed = true;
        return false;
    }

    const char *entries[4] = {"primal", "constraintDual", "sphereNarrowphase", "spherePersist"};
    wgpu::ComputePipeline *pipelines[4] = {&primalPipeline, &constraintDualPipeline,
                                           &sphereNarrowphasePipeline, &spherePersistPipeline};
    for (int i = 0; i < 4; ++i)
    {
        wgpu::ComputePipelineDescriptor desc = {};
        desc.layout = pipelineLayout;
        desc.compute.module = shader;
        desc.compute.entryPoint = entries[i];
        *pipelines[i] = ctx->device.CreateComputePipeline(&desc);
        if (*pipelines[i] == nullptr)
        {
            pipelinesFailed = true;
            return false;
        }
    }

    // Box and cylinder pairs: their own module and layout, because the pair
    // state and flag buffers would take the solver layout past the eight
    // storage buffers a stage is guaranteed.
    wgpu::ShaderSourceWGSL pairWgsl = {};
    pairWgsl.code = AVBD_PAIR_WGSL;
    wgpu::ShaderModuleDescriptor pairShaderDesc = {};
    pairShaderDesc.nextInChain = &pairWgsl;
    wgpu::ShaderModule pairShader = ctx->device.CreateShaderModule(&pairShaderDesc);

    wgpu::BindGroupLayoutEntry pe[6] = {};
    for (int i = 0; i < 6; ++i)
    {
        pe[i].binding = (uint32_t)i;
        pe[i].visibility = wgpu::ShaderStage::Compute;
        pe[i].buffer.type = wgpu::BufferBindingType::Storage;
    }
    pe[0].buffer.type = wgpu::BufferBindingType::Uniform;
    pe[3].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
    wgpu::BindGroupLayoutDescriptor peDesc = {};
    peDesc.entryCount = 6;
    peDesc.entries = pe;
    pairLayout = ctx->device.CreateBindGroupLayout(&peDesc);
    if (pairShader == nullptr || pairLayout == nullptr)
    {
        pipelinesFailed = true;
        return false;
    }
    wgpu::PipelineLayoutDescriptor pairLayoutDesc = {};
    pairLayoutDesc.bindGroupLayoutCount = 1;
    pairLayoutDesc.bindGroupLayouts = &pairLayout;
    wgpu::PipelineLayout pairPipelineLayout = ctx->device.CreatePipelineLayout(&pairLayoutDesc);
    const char *pairEntries[2] = {"pairNarrowphase", "pairPersist"};
    wgpu::ComputePipeline *pairPipelines[2] = {&pairNarrowphasePipeline, &pairPersistPipeline};
    for (int i = 0; i < 2; ++i)
    {
        wgpu::ComputePipelineDescriptor desc = {};
        desc.layout = pairPipelineLayout;
        desc.compute.module = pairShader;
        desc.compute.entryPoint = pairEntries[i];
        *pairPipelines[i] = ctx->device.CreateComputePipeline(&desc);
        if (*pairPipelines[i] == nullptr)
        {
            pipelinesFailed = true;
            return false;
        }
    }
    return true;
}

bool WebGpuAvbdBackend::ensureBuffers(uint64_t bodyCount, uint64_t contactCount, uint64_t jointCount,
                                      uint64_t springCount, uint64_t adjOffsetCount, uint64_t adjEntryCount,
                                      uint64_t solvedCount, uint32_t colorCount)
{
    bool ok = true;
    if (paramsBuffer == nullptr)
    {
        paramsBuffer = makeBuffer(sizeof(GpuAvbdParams), wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
        bindGroupsDirty = true;
        ok = ok && paramsBuffer != nullptr;
    }
    if (colorSlotsCapacity < colorCount || colorParamsBuffer == nullptr)
    {
        uint32_t slots = colorSlotsCapacity > 0 ? colorSlotsCapacity : 32;
        while (slots < colorCount)
            slots *= 2;
        // No upper bound: a body with hundreds of dynamic neighbours needs
        // that many colors, and the CPU iterate fallback cannot stand in
        // because sphere-sphere pairs have no CPU manifolds on this path.
        colorParamsBuffer = makeBuffer((uint64_t)slots * COLOR_SLOT_STRIDE, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
        colorSlotsCapacity = slots;
        bindGroupsDirty = true;
        ok = ok && colorParamsBuffer != nullptr;
    }

    ok = ok && growStorage(bodiesBuffer, bodiesCapacity, bodyCount * sizeof(GpuAvbdBody), true);
    ok = ok && growStorage(contactsBuffer, contactsCapacity, (contactCount > 0 ? contactCount : 1) * sizeof(GpuAvbdContact), true);
    ok = ok && growStorage(jointsBuffer, jointsCapacity, (jointCount > 0 ? jointCount : 1) * sizeof(GpuAvbdJoint), true);
    ok = ok && growStorage(springsBuffer, springsCapacity, (springCount > 0 ? springCount : 1) * sizeof(GpuAvbdSpring), false);
    ok = ok && growStorage(adjOffsetsBuffer, adjOffsetsCapacity, adjOffsetCount * sizeof(uint32_t), false);
    ok = ok && growStorage(adjEntriesBuffer, adjEntriesCapacity, (adjEntryCount > 0 ? adjEntryCount : 1) * sizeof(uint32_t), false);
    ok = ok && growStorage(solvedBodiesBuffer, solvedBodiesCapacity, (solvedCount > 0 ? solvedCount : 1) * sizeof(uint32_t), false);
    uint64_t stateSlots = sphereSlots.lastSeen.size() > 0 ? sphereSlots.lastSeen.size() : 1;
    // Warmstart state for persistent sphere pairs exists only on the GPU, so
    // growth must keep it or every contact restarts at minimum penalty.
    ok = ok && growStorage(sphereStateBuffer, sphereStateCapacity, stateSlots * 4 * sizeof(float), false, true);
    // The same holds for box and cylinder pairs.
    uint64_t pairSlots = manifoldSlots.lastSeen.size() > 0 ? manifoldSlots.lastSeen.size() : 1;
    ok = ok && growStorage(pairStateBuffer, pairStateCapacity, pairSlots * PAIR_STATE_STRIDE * 4 * sizeof(uint32_t), false, true);
    uint64_t pairCount = manifoldPairScratch.size() > 0 ? manifoldPairScratch.size() : 1;
    ok = ok && growStorage(pairFlagsBuffer, pairFlagsCapacity, pairCount * sizeof(uint32_t), true);
    if (!ok)
        return false;

    // One readback buffer covers bodies + cpu contacts + joints + pair flags
    // so the step ends with a single MapAsync round-trip. Offsets are
    // 256-aligned. Only CPU-built contacts are read back, so their section
    // follows their count, not the whole contact buffer.
    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    uint64_t cpuContactBytes = (uint64_t)gpuContacts.size() * sizeof(GpuAvbdContact);
    if (cpuContactsReadbackCapacity < 4096)
        cpuContactsReadbackCapacity = 4096;
    while (cpuContactsReadbackCapacity < cpuContactBytes)
        cpuContactsReadbackCapacity *= 2;
    uint64_t bodiesSection = align256(bodiesCapacity);
    uint64_t contactsSection = align256(cpuContactsReadbackCapacity);
    uint64_t jointsSection = align256(jointsCapacity);
    uint64_t pairFlagsSection = align256(pairFlagsCapacity);
    uint64_t totalReadback = bodiesSection + contactsSection + jointsSection + pairFlagsSection;
    if (combinedReadback == nullptr || combinedReadback.GetSize() < totalReadback)
        combinedReadback = makeBuffer(totalReadback, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst);
    readbackContactsOffset = bodiesSection;
    readbackJointsOffset = bodiesSection + contactsSection;
    readbackPairFlagsOffset = bodiesSection + contactsSection + jointsSection;
    readbackTotalBytes = totalReadback;
    ok = ok && combinedReadback != nullptr;
    if (!ok)
        return false;

    if (bindGroupsDirty)
    {
        wgpu::BindGroupEntry e0[9] = {};
        e0[0].binding = 0;
        e0[0].buffer = paramsBuffer;
        e0[0].size = sizeof(GpuAvbdParams);
        e0[1].binding = 1;
        e0[1].buffer = bodiesBuffer;
        e0[1].size = bodiesCapacity;
        e0[2].binding = 2;
        e0[2].buffer = contactsBuffer;
        e0[2].size = contactsCapacity;
        e0[3].binding = 3;
        e0[3].buffer = jointsBuffer;
        e0[3].size = jointsCapacity;
        e0[4].binding = 4;
        e0[4].buffer = springsBuffer;
        e0[4].size = springsCapacity;
        e0[5].binding = 5;
        e0[5].buffer = adjOffsetsBuffer;
        e0[5].size = adjOffsetsCapacity;
        e0[6].binding = 6;
        e0[6].buffer = adjEntriesBuffer;
        e0[6].size = adjEntriesCapacity;
        e0[7].binding = 7;
        e0[7].buffer = solvedBodiesBuffer;
        e0[7].size = solvedBodiesCapacity;
        e0[8].binding = 8;
        e0[8].buffer = sphereStateBuffer;
        e0[8].size = sphereStateCapacity;
        wgpu::BindGroupDescriptor g0Desc = {};
        g0Desc.layout = group0Layout;
        g0Desc.entryCount = 9;
        g0Desc.entries = e0;
        bindGroup0 = ctx->device.CreateBindGroup(&g0Desc);

        wgpu::BindGroupEntry e1[1] = {};
        e1[0].binding = 0;
        e1[0].buffer = colorParamsBuffer;
        e1[0].offset = 0;
        e1[0].size = 16; // one ColorParams struct per dynamic-offset slot
        wgpu::BindGroupDescriptor g1Desc = {};
        g1Desc.layout = group1Layout;
        g1Desc.entryCount = 1;
        g1Desc.entries = e1;
        bindGroup1 = ctx->device.CreateBindGroup(&g1Desc);

        wgpu::BindGroupEntry pe[6] = {};
        pe[0].binding = 0;
        pe[0].buffer = paramsBuffer;
        pe[0].size = sizeof(GpuAvbdParams);
        pe[1].binding = 1;
        pe[1].buffer = bodiesBuffer;
        pe[1].size = bodiesCapacity;
        pe[2].binding = 2;
        pe[2].buffer = contactsBuffer;
        pe[2].size = contactsCapacity;
        pe[3].binding = 3;
        pe[3].buffer = adjEntriesBuffer;
        pe[3].size = adjEntriesCapacity;
        pe[4].binding = 4;
        pe[4].buffer = pairStateBuffer;
        pe[4].size = pairStateCapacity;
        pe[5].binding = 5;
        pe[5].buffer = pairFlagsBuffer;
        pe[5].size = pairFlagsCapacity;
        wgpu::BindGroupDescriptor peDesc = {};
        peDesc.layout = pairLayout;
        peDesc.entryCount = 6;
        peDesc.entries = pe;
        pairBindGroup = ctx->device.CreateBindGroup(&peDesc);

        if (bindGroup0 == nullptr || bindGroup1 == nullptr || pairBindGroup == nullptr)
            return false;
        bindGroupsDirty = false;
    }
    return true;
}

void WebGpuAvbdBackend::buildFrame(Solver &solver)
{
    Clock::time_point sectionBegin = Clock::now();
    bodyPtrs.clear();
    for (Rigid *b = solver.bodies; b != 0; b = b->next)
        bodyPtrs.push_back(b);
    uint32_t N = (uint32_t)bodyPtrs.size();

    bodyIndexByDenseId.assign(solver.world.bodies.size(), 0);
    for (uint32_t i = 0; i < N; ++i)
        bodyIndexByDenseId[bodyPtrs[i]->denseId] = i;

    gpuBodies.resize(N + 1);
    auto fillBody = [&](uint32_t i)
    {
        Rigid *b = bodyPtrs[i];
        GpuAvbdBody &g = gpuBodies[i];
        g.posLin[0] = b->positionLin.x;
        g.posLin[1] = b->positionLin.y;
        g.posLin[2] = b->positionLin.z;
        g.posLin[3] = b->mass;
        g.posAng[0] = b->positionAng.x;
        g.posAng[1] = b->positionAng.y;
        g.posAng[2] = b->positionAng.z;
        g.posAng[3] = b->positionAng.w;
        g.initialLin[0] = b->initialLin.x;
        g.initialLin[1] = b->initialLin.y;
        g.initialLin[2] = b->initialLin.z;
        g.initialLin[3] = b->friction;
        g.initialAng[0] = b->initialAng.x;
        g.initialAng[1] = b->initialAng.y;
        g.initialAng[2] = b->initialAng.z;
        g.initialAng[3] = b->initialAng.w;
        g.inertialLin[0] = b->inertialLin.x;
        g.inertialLin[1] = b->inertialLin.y;
        g.inertialLin[2] = b->inertialLin.z;
        g.inertialLin[3] = 0.0f;
        g.inertialAng[0] = b->inertialAng.x;
        g.inertialAng[1] = b->inertialAng.y;
        g.inertialAng[2] = b->inertialAng.z;
        g.inertialAng[3] = b->inertialAng.w;
        g.moment[0] = b->moment.x;
        g.moment[1] = b->moment.y;
        g.moment[2] = b->moment.z;
        g.moment[3] = (float)b->shape.type;
        g.shape[0] = b->shape.radius;
        g.shape[1] = b->shape.halfLength;
        g.shape[2] = solver.sphereContactFriction ? b->friction : 0.0f;
        float3 surface = rotate(b->initialAng, b->surfaceVelocity);
        g.shape[3] = surface.x;
        g.velocity[0] = b->velocityLin.x;
        g.velocity[1] = b->velocityLin.y;
        g.velocity[2] = b->velocityLin.z;
        g.velocity[3] = surface.y;
        g.halfSize[0] = b->size.x * 0.5f;
        g.halfSize[1] = b->size.y * 0.5f;
        g.halfSize[2] = b->size.z * 0.5f;
        g.halfSize[3] = surface.z;
    };
    WorkerPool::instance().parallelFor(N, 2048, [&](size_t begin, size_t end)
    {
        for (size_t i = begin; i < end; ++i)
            fillBody((uint32_t)i);
    });
    // Sentinel identity body for world-anchored joints (bodyA == null).
    GpuAvbdBody &world = gpuBodies[N];
    std::memset(&world, 0, sizeof(world));
    world.posAng[3] = 1.0f;
    world.initialAng[3] = 1.0f;
    world.inertialAng[3] = 1.0f;
    Clock::time_point recordsBegin = Clock::now();
    g_avbdGpuStats.buildBodiesMs = elapsedMsAvbd(sectionBegin, recordsBegin);

    gpuContacts.clear();
    gpuJoints.clear();
    gpuSprings.clear();
    contactRefs.clear();
    jointRefs.clear();

    // Record build pass (adjacency is assembled afterwards via CSR counting).
    for (Force *force = solver.forces; force != 0; force = force->next)
    {
        if (Manifold *m = force->type == SIM_CONSTRAINT_MANIFOLD ? (Manifold *)force : 0)
        {
            uint32_t ia = bodyIndexByDenseId[m->bodyA->denseId];
            uint32_t ib = bodyIndexByDenseId[m->bodyB->denseId];
            for (int i = 0; i < m->numContacts; ++i)
            {
                GpuAvbdContact rec = {};
                rec.header[0] = ia;
                rec.header[1] = ib;
                rec.header[2] = isCylinderRollingContact(m->bodyA, m->bodyB, m->contacts[i].feature.key) ? 1u : 0u;
                rec.n[0] = m->basis[0].x;
                rec.n[1] = m->basis[0].y;
                rec.n[2] = m->basis[0].z;
                rec.n[3] = m->friction;
                rec.t1[0] = m->basis[1].x;
                rec.t1[1] = m->basis[1].y;
                rec.t1[2] = m->basis[1].z;
                rec.t1[3] = m->surfaceShift.y;
                rec.t2[0] = m->basis[2].x;
                rec.t2[1] = m->basis[2].y;
                rec.t2[2] = m->basis[2].z;
                rec.t2[3] = m->surfaceShift.z;
                rec.rA[0] = m->contacts[i].rA.x;
                rec.rA[1] = m->contacts[i].rA.y;
                rec.rA[2] = m->contacts[i].rA.z;
                rec.rB[0] = m->contacts[i].rB.x;
                rec.rB[1] = m->contacts[i].rB.y;
                rec.rB[2] = m->contacts[i].rB.z;
                rec.c0[0] = m->contacts[i].C0.x;
                rec.c0[1] = m->contacts[i].C0.y;
                rec.c0[2] = m->contacts[i].C0.z;
                rec.lambda[0] = m->contacts[i].lambda.x;
                rec.lambda[1] = m->contacts[i].lambda.y;
                rec.lambda[2] = m->contacts[i].lambda.z;
                rec.lambda[3] = m->contacts[i].stick ? 1.0f : 0.0f;
                rec.penalty[0] = m->contacts[i].penalty.x;
                rec.penalty[1] = m->contacts[i].penalty.y;
                rec.penalty[2] = m->contacts[i].penalty.z;
                gpuContacts.push_back(rec);
                contactRefs.push_back({m, i});
            }
        }
        else if (Joint *j = force->type == SIM_CONSTRAINT_JOINT ? (Joint *)force : 0)
        {
            uint32_t ia = j->bodyA ? bodyIndexByDenseId[j->bodyA->denseId] : N;
            uint32_t ib = bodyIndexByDenseId[j->bodyB->denseId];
            GpuAvbdJoint rec = {};
            rec.header[0] = ia;
            rec.header[1] = ib;
            rec.header[2] = (isinf(j->stiffnessLin) ? 1u : 0u) | (isinf(j->stiffnessAng) ? 2u : 0u);
            rec.rA[0] = j->rA.x;
            rec.rA[1] = j->rA.y;
            rec.rA[2] = j->rA.z;
            rec.rA[3] = isinf(j->stiffnessLin) ? GPU_INF_SENTINEL : j->stiffnessLin;
            rec.rB[0] = j->rB.x;
            rec.rB[1] = j->rB.y;
            rec.rB[2] = j->rB.z;
            rec.rB[3] = isinf(j->stiffnessAng) ? GPU_INF_SENTINEL : j->stiffnessAng;
            rec.c0Lin[0] = j->C0Lin.x;
            rec.c0Lin[1] = j->C0Lin.y;
            rec.c0Lin[2] = j->C0Lin.z;
            rec.c0Lin[3] = j->torqueArm;
            rec.c0Ang[0] = j->C0Ang.x;
            rec.c0Ang[1] = j->C0Ang.y;
            rec.c0Ang[2] = j->C0Ang.z;
            rec.c0Ang[3] = isinf(j->fracture) ? GPU_INF_SENTINEL : j->fracture;
            rec.lambdaLin[0] = j->lambdaLin.x;
            rec.lambdaLin[1] = j->lambdaLin.y;
            rec.lambdaLin[2] = j->lambdaLin.z;
            rec.lambdaAng[0] = j->lambdaAng.x;
            rec.lambdaAng[1] = j->lambdaAng.y;
            rec.lambdaAng[2] = j->lambdaAng.z;
            rec.penaltyLin[0] = j->penaltyLin.x;
            rec.penaltyLin[1] = j->penaltyLin.y;
            rec.penaltyLin[2] = j->penaltyLin.z;
            rec.penaltyAng[0] = j->penaltyAng.x;
            rec.penaltyAng[1] = j->penaltyAng.y;
            rec.penaltyAng[2] = j->penaltyAng.z;
            gpuJoints.push_back(rec);
            jointRefs.push_back(j);
        }
        else if (Spring *sp = force->type == SIM_CONSTRAINT_SPRING ? (Spring *)force : 0)
        {
            GpuAvbdSpring rec = {};
            rec.header[0] = bodyIndexByDenseId[sp->bodyA->denseId];
            rec.header[1] = bodyIndexByDenseId[sp->bodyB->denseId];
            rec.rA[0] = sp->rA.x;
            rec.rA[1] = sp->rA.y;
            rec.rA[2] = sp->rA.z;
            rec.rA[3] = sp->rest;
            rec.rB[0] = sp->rB.x;
            rec.rB[1] = sp->rB.y;
            rec.rB[2] = sp->rB.z;
            rec.rB[3] = sp->stiffness;
            gpuSprings.push_back(rec);
        }
        // IgnoreCollision has no solver effect; skip.
    }

    cpuContactBase = (uint32_t)gpuContacts.size();
    Clock::time_point slotsBegin = Clock::now();
    g_avbdGpuStats.buildRecordsMs = elapsedMsAvbd(recordsBegin, slotsBegin);
    sphereSlots.retire(frameIndex);
    manifoldSlots.retire(frameIndex);
    g_avbdGpuStats.buildSlotsMs = elapsedMsAvbd(slotsBegin, Clock::now());
    uint32_t pairCount = (uint32_t)spherePairScratch.size();
    Clock::time_point adjBegin = Clock::now();

    // CSR adjacency: count, prefix-sum, fill. Entries exist only for dynamic
    // bodies; the fill order matches the counting order exactly.
    adjOffsetsFlat.assign(N + 1, 0);
    auto countFor = [&](uint32_t bi)
    {
        if (bi < N && bodyPtrs[bi]->mass > 0.0f)
            adjOffsetsFlat[bi + 1]++;
    };
    for (const GpuAvbdContact &rec : gpuContacts)
    {
        countFor(rec.header[0]);
        countFor(rec.header[1]);
    }
    for (const GpuAvbdJoint &rec : gpuJoints)
    {
        if (rec.header[0] != N)
            countFor(rec.header[0]);
        countFor(rec.header[1]);
    }
    for (const GpuAvbdSpring &rec : gpuSprings)
    {
        countFor(rec.header[0]);
        countFor(rec.header[1]);
    }
    for (const std::pair<Rigid *, Rigid *> &pr : spherePairScratch)
    {
        countFor(bodyIndexByDenseId[pr.first->denseId]);
        countFor(bodyIndexByDenseId[pr.second->denseId]);
    }
    for (const std::pair<Rigid *, Rigid *> &pr : manifoldPairScratch)
    {
        countFor(bodyIndexByDenseId[pr.first->denseId]);
        countFor(bodyIndexByDenseId[pr.second->denseId]);
    }
    for (uint32_t i = 0; i < N; ++i)
        adjOffsetsFlat[i + 1] += adjOffsetsFlat[i];

    uint32_t manifoldPairCount = (uint32_t)manifoldPairScratch.size();
    uint32_t entryCount = adjOffsetsFlat[N];
    spherePairBase = entryCount;
    manifoldPairBase = spherePairBase + pairCount * 4;
    manifoldContactBase = cpuContactBase + pairCount;
    adjEntriesFlat.resize((size_t)entryCount + ((size_t)pairCount + (size_t)manifoldPairCount) * 4);
    adjPartnersFlat.resize(entryCount);
    adjCursor.assign(adjOffsetsFlat.begin(), adjOffsetsFlat.end());
    auto put = [&](uint32_t bi, uint32_t kind, bool isA, uint32_t idx, uint32_t partner)
    {
        if (bi < N && bodyPtrs[bi]->mass > 0.0f)
        {
            adjPartnersFlat[adjCursor[bi]] = partner;
            adjEntriesFlat[adjCursor[bi]++] = adjEntryEncode(kind, isA, idx);
        }
    };
    for (uint32_t k = 0; k < (uint32_t)gpuContacts.size(); ++k)
    {
        put(gpuContacts[k].header[0], ADJ_KIND_CONTACT, true, k, gpuContacts[k].header[1]);
        put(gpuContacts[k].header[1], ADJ_KIND_CONTACT, false, k, gpuContacts[k].header[0]);
    }
    for (uint32_t k = 0; k < (uint32_t)gpuJoints.size(); ++k)
    {
        if (gpuJoints[k].header[0] != N)
            put(gpuJoints[k].header[0], ADJ_KIND_JOINT, true, k, gpuJoints[k].header[1]);
        put(gpuJoints[k].header[1], ADJ_KIND_JOINT, false, k, gpuJoints[k].header[0]);
    }
    for (uint32_t k = 0; k < (uint32_t)gpuSprings.size(); ++k)
    {
        put(gpuSprings[k].header[0], ADJ_KIND_SPRING, true, k, gpuSprings[k].header[1]);
        put(gpuSprings[k].header[1], ADJ_KIND_SPRING, false, k, gpuSprings[k].header[0]);
    }

    Clock::time_point pairsBegin = Clock::now();
    g_avbdGpuStats.buildAdjMs = elapsedMsAvbd(adjBegin, pairsBegin);

    // Sphere pairs: adjacency entries plus the (idxA, idxB, stateSlot, fresh)
    // pair records riding at the tail of the adjEntries buffer. Slot lookup
    // runs as parallel read-only probes (persisting pairs hit, ~all of them
    // in a settled scene); only the missing pairs take the serial insert
    // path, in pair order so slot assignment matches the old serial loop.
    pairBodies.resize(pairCount);
    WorkerPool::instance().parallelFor(pairCount, 1024, [&](size_t begin, size_t end)
    {
        for (size_t k = begin; k < end; ++k)
        {
            Rigid *a = spherePairScratch[k].first;
            Rigid *b = spherePairScratch[k].second;
            uint32_t ia = bodyIndexByDenseId[a->denseId];
            uint32_t ib = bodyIndexByDenseId[b->denseId];
            pairBodies[k] = {ia, ib};

            bool fresh = false;
            uint32_t stateSlot = sphereSlots.probe(PairSlotTable::pairKey(a, b), fresh, frameIndex);
            size_t base = (size_t)spherePairBase + (size_t)k * 4;
            adjEntriesFlat[base + 0] = ia;
            adjEntriesFlat[base + 1] = ib;
            adjEntriesFlat[base + 2] = stateSlot;
            adjEntriesFlat[base + 3] = fresh ? 1u : 0u;
        }
    });
    for (uint32_t k = 0; k < pairCount; ++k)
    {
        uint32_t ia = pairBodies[k].first;
        uint32_t ib = pairBodies[k].second;
        uint32_t contactSlot = cpuContactBase + k;
        put(ia, ADJ_KIND_CONTACT, true, contactSlot, ib);
        put(ib, ADJ_KIND_CONTACT, false, contactSlot, ia);

        size_t base = (size_t)spherePairBase + (size_t)k * 4;
        if (adjEntriesFlat[base + 2] == UINT32_MAX)
        {
            bool fresh = true;
            adjEntriesFlat[base + 2] = sphereSlots.acquire(PairSlotTable::pairKey(spherePairScratch[k].first, spherePairScratch[k].second), fresh, frameIndex);
            adjEntriesFlat[base + 3] = fresh ? 1u : 0u;
        }
    }

    // Box and cylinder pairs, the same way: one adjacency entry per body
    // standing for the pair's whole block of contact slots, and the pair
    // records after the sphere pairs' records.
    manifoldPairBodies.resize(manifoldPairCount);
    WorkerPool::instance().parallelFor(manifoldPairCount, 1024, [&](size_t begin, size_t end)
    {
        for (size_t k = begin; k < end; ++k)
        {
            Rigid *a = manifoldPairScratch[k].first;
            Rigid *b = manifoldPairScratch[k].second;
            uint32_t ia = bodyIndexByDenseId[a->denseId];
            uint32_t ib = bodyIndexByDenseId[b->denseId];
            manifoldPairBodies[k] = {ia, ib};
            bool fresh = false;
            uint32_t stateSlot = manifoldSlots.probe(PairSlotTable::pairKey(a, b), fresh, frameIndex);
            size_t base = (size_t)manifoldPairBase + (size_t)k * 4;
            adjEntriesFlat[base + 0] = ia;
            adjEntriesFlat[base + 1] = ib;
            adjEntriesFlat[base + 2] = stateSlot;
            adjEntriesFlat[base + 3] = fresh ? 1u : 0u;
        }
    });
    for (uint32_t k = 0; k < manifoldPairCount; ++k)
    {
        uint32_t ia = manifoldPairBodies[k].first;
        uint32_t ib = manifoldPairBodies[k].second;
        uint32_t firstSlot = manifoldContactBase + k * PAIR_CONTACT_SLOTS;
        put(ia, ADJ_KIND_PAIR, true, firstSlot, ib);
        put(ib, ADJ_KIND_PAIR, false, firstSlot, ia);

        size_t base = (size_t)manifoldPairBase + (size_t)k * 4;
        if (adjEntriesFlat[base + 2] == UINT32_MAX)
        {
            bool fresh = true;
            adjEntriesFlat[base + 2] = manifoldSlots.acquire(PairSlotTable::pairKey(manifoldPairScratch[k].first, manifoldPairScratch[k].second), fresh, frameIndex);
            adjEntriesFlat[base + 3] = fresh ? 1u : 0u;
        }
    }

    Clock::time_point colorBegin = Clock::now();
    g_avbdGpuStats.buildSlotsMs += elapsedMsAvbd(pairsBegin, colorBegin);

    // Greedy graph coloring over solved bodies. Partners were recorded
    // alongside the CSR fill (adjPartnersFlat), so the inner loop is a
    // contiguous scan instead of chasing record headers. Solved == dynamic
    // with any attached force or GPU pair, matching the CPU primal loop's
    // skip conditions.
    bodyColors.assign(N, -1);
    int maxColor = -1;
    std::vector<char> used;
    for (uint32_t i = 0; i < N; ++i)
    {
        Rigid *b = bodyPtrs[i];
        if (b->mass <= 0.0f || (b->forces == 0 && b->gpuPairCount == 0))
            continue;
        used.assign((size_t)maxColor + 2, 0);
        for (uint32_t k = adjOffsetsFlat[i]; k < adjOffsetsFlat[i + 1]; ++k)
        {
            uint32_t partner = adjPartnersFlat[k];
            if (partner < N)
            {
                int c = bodyColors[partner];
                if (c >= 0 && c < (int)used.size())
                    used[c] = 1;
            }
        }
        int color = 0;
        while (color < (int)used.size() && used[color])
            ++color;
        bodyColors[i] = color;
        if (color > maxColor)
            maxColor = color;
    }

    uint32_t colorCount = (uint32_t)(maxColor + 1);
    colorRanges.assign(colorCount, {0, 0});
    for (uint32_t i = 0; i < N; ++i)
        if (bodyColors[i] >= 0)
            colorRanges[bodyColors[i]].second++;
    uint32_t offset = 0;
    for (uint32_t c = 0; c < colorCount; ++c)
    {
        colorRanges[c].first = offset;
        offset += colorRanges[c].second;
        colorRanges[c].second = 0;
    }
    solvedBodiesFlat.resize(offset);
    for (uint32_t i = 0; i < N; ++i)
    {
        int c = bodyColors[i];
        if (c >= 0)
        {
            solvedBodiesFlat[colorRanges[c].first + colorRanges[c].second] = i;
            colorRanges[c].second++;
        }
    }
    g_avbdGpuStats.buildColorMs = elapsedMsAvbd(colorBegin, Clock::now());
}

bool WebGpuAvbdBackend::runGpuIterations(Solver &solver)
{
    uint32_t bodyCount = (uint32_t)gpuBodies.size();
    uint32_t spherePairCount = (uint32_t)spherePairScratch.size();
    uint32_t manifoldPairCount = (uint32_t)manifoldPairScratch.size();
    uint32_t contactCount = (uint32_t)gpuContacts.size() + spherePairCount + manifoldPairCount * PAIR_CONTACT_SLOTS;
    uint32_t jointCount = (uint32_t)gpuJoints.size();
    uint32_t springCount = (uint32_t)gpuSprings.size();
    uint32_t colorCount = (uint32_t)colorRanges.size();

    if (!ensureBuffers(bodyCount, contactCount, jointCount, springCount,
                       adjOffsetsFlat.size(), adjEntriesFlat.size(),
                       solvedBodiesFlat.size(), colorCount))
        return false;

    wgpu::Queue queue = ctx->queue;

    GpuAvbdParams params = {};
    params.dt = solver.dt;
    params.alpha = solver.alpha;
    params.betaLin = solver.betaLin;
    params.betaAng = solver.betaAng;
    params.bodyCount = bodyCount;
    params.contactCount = contactCount;
    params.jointCount = jointCount;
    params.springCount = springCount;
    params.gamma = solver.gamma;
    params.collisionMargin = COLLISION_MARGIN;
    params.spherePairCount = spherePairCount;
    params.spherePairBase = spherePairBase;
    params.cpuContactBase = cpuContactBase;
    params.manifoldPairCount = manifoldPairCount;
    params.manifoldPairBase = manifoldPairBase;
    params.manifoldContactBase = manifoldContactBase;
    queue.WriteBuffer(paramsBuffer, 0, &params, sizeof(params));

    colorSlotStaging.assign((size_t)colorCount * COLOR_SLOT_STRIDE, 0);
    for (uint32_t c = 0; c < colorCount; ++c)
    {
        uint32_t *slot = (uint32_t *)(colorSlotStaging.data() + (size_t)c * COLOR_SLOT_STRIDE);
        slot[0] = colorRanges[c].first;
        slot[1] = colorRanges[c].second;
    }
    queue.WriteBuffer(colorParamsBuffer, 0, colorSlotStaging.data(), colorSlotStaging.size());

    queue.WriteBuffer(bodiesBuffer, 0, gpuBodies.data(), gpuBodies.size() * sizeof(GpuAvbdBody));
    if (!gpuContacts.empty())
        queue.WriteBuffer(contactsBuffer, 0, gpuContacts.data(), gpuContacts.size() * sizeof(GpuAvbdContact));
    if (jointCount > 0)
        queue.WriteBuffer(jointsBuffer, 0, gpuJoints.data(), gpuJoints.size() * sizeof(GpuAvbdJoint));
    if (springCount > 0)
        queue.WriteBuffer(springsBuffer, 0, gpuSprings.data(), gpuSprings.size() * sizeof(GpuAvbdSpring));
    queue.WriteBuffer(adjOffsetsBuffer, 0, adjOffsetsFlat.data(), adjOffsetsFlat.size() * sizeof(uint32_t));
    if (!adjEntriesFlat.empty())
        queue.WriteBuffer(adjEntriesBuffer, 0, adjEntriesFlat.data(), adjEntriesFlat.size() * sizeof(uint32_t));
    if (!solvedBodiesFlat.empty())
        queue.WriteBuffer(solvedBodiesBuffer, 0, solvedBodiesFlat.data(), solvedBodiesFlat.size() * sizeof(uint32_t));

    wgpu::CommandEncoder encoder = ctx->device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetBindGroup(0, bindGroup0);
    uint32_t zeroOffset = 0;
    pass.SetBindGroup(1, bindGroup1, 1, &zeroOffset);

    if (spherePairCount > 0)
    {
        pass.SetPipeline(sphereNarrowphasePipeline);
        pass.DispatchWorkgroups((spherePairCount + 63u) / 64u);
    }
    if (manifoldPairCount > 0)
    {
        pass.SetPipeline(pairNarrowphasePipeline);
        pass.SetBindGroup(0, pairBindGroup);
        pass.DispatchWorkgroups((manifoldPairCount + 63u) / 64u);
        pass.SetBindGroup(0, bindGroup0);
    }

    for (int it = 0; it < solver.iterations; ++it)
    {
        pass.SetPipeline(primalPipeline);
        for (uint32_t c = 0; c < (uint32_t)colorRanges.size(); ++c)
        {
            if (colorRanges[c].second == 0)
                continue;
            uint32_t dynOffset = c * COLOR_SLOT_STRIDE;
            pass.SetBindGroup(1, bindGroup1, 1, &dynOffset);
            pass.DispatchWorkgroups((colorRanges[c].second + 63u) / 64u);
        }
        if (contactCount + jointCount > 0)
        {
            pass.SetPipeline(constraintDualPipeline);
            pass.DispatchWorkgroups((contactCount + jointCount + 63u) / 64u);
        }
    }
    if (spherePairCount > 0)
    {
        pass.SetPipeline(spherePersistPipeline);
        pass.DispatchWorkgroups((spherePairCount + 63u) / 64u);
    }
    if (manifoldPairCount > 0)
    {
        pass.SetPipeline(pairPersistPipeline);
        pass.SetBindGroup(0, pairBindGroup);
        pass.DispatchWorkgroups((manifoldPairCount + 63u) / 64u);
    }
    pass.End();

    encoder.CopyBufferToBuffer(bodiesBuffer, 0, combinedReadback, 0, gpuBodies.size() * sizeof(GpuAvbdBody));
    if (!gpuContacts.empty())
        encoder.CopyBufferToBuffer(contactsBuffer, 0, combinedReadback, readbackContactsOffset, gpuContacts.size() * sizeof(GpuAvbdContact));
    if (!gpuJoints.empty())
        encoder.CopyBufferToBuffer(jointsBuffer, 0, combinedReadback, readbackJointsOffset, gpuJoints.size() * sizeof(GpuAvbdJoint));
    if (manifoldPairCount > 0)
        encoder.CopyBufferToBuffer(pairFlagsBuffer, 0, combinedReadback, readbackPairFlagsOffset, (uint64_t)manifoldPairCount * sizeof(uint32_t));

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);
    return true;
}

bool WebGpuAvbdBackend::readbackAndApply(Solver &solver)
{
    (void)solver;
    uint32_t N = (uint32_t)bodyPtrs.size();

    const void *ptr = nullptr;
    if (!mapReadback(combinedReadback, readbackTotalBytes, &ptr))
        return false;
    // A validation error anywhere this frame means the GPU work did not run
    // and the readback holds stale/zero data; do not apply it.
    if (ctx->errorCount != errorCountAtStepStart)
    {
        combinedReadback.Unmap();
        return false;
    }
    const uint8_t *base = (const uint8_t *)ptr;

    const GpuAvbdBody *outBodies = (const GpuAvbdBody *)base;
    for (uint32_t i = 0; i < N; ++i)
    {
        Rigid *b = bodyPtrs[i];
        if (b->mass <= 0.0f || bodyColors[i] < 0)
            continue;
        b->positionLin = float3{outBodies[i].posLin[0], outBodies[i].posLin[1], outBodies[i].posLin[2]};
        b->positionAng = quat{outBodies[i].posAng[0], outBodies[i].posAng[1], outBodies[i].posAng[2], outBodies[i].posAng[3]};
    }

    const GpuAvbdContact *outContacts = (const GpuAvbdContact *)(base + readbackContactsOffset);
    for (size_t k = 0; k < contactRefs.size(); ++k)
    {
        Manifold *m = contactRefs[k].first;
        int ci = contactRefs[k].second;
        const GpuAvbdContact &rec = outContacts[k];
        m->contacts[ci].lambda = float3{rec.lambda[0], rec.lambda[1], rec.lambda[2]};
        m->contacts[ci].penalty = float3{rec.penalty[0], rec.penalty[1], rec.penalty[2]};
        m->contacts[ci].stick = rec.lambda[3] > 0.5f;
    }

    const GpuAvbdJoint *outJoints = (const GpuAvbdJoint *)(base + readbackJointsOffset);
    for (size_t k = 0; k < jointRefs.size(); ++k)
    {
        Joint *j = jointRefs[k];
        const GpuAvbdJoint &rec = outJoints[k];
        j->lambdaLin = float3{rec.lambdaLin[0], rec.lambdaLin[1], rec.lambdaLin[2]};
        j->lambdaAng = float3{rec.lambdaAng[0], rec.lambdaAng[1], rec.lambdaAng[2]};
        j->penaltyLin = float3{rec.penaltyLin[0], rec.penaltyLin[1], rec.penaltyLin[2]};
        j->penaltyAng = float3{rec.penaltyAng[0], rec.penaltyAng[1], rec.penaltyAng[2]};
        if (rec.header[2] & 4u)
            j->broken = true;
    }

    const uint32_t *outFlags = (const uint32_t *)(base + readbackPairFlagsOffset);
    manifoldPairFlags.assign(outFlags, outFlags + manifoldPairScratch.size());
    combinedReadback.Unmap();
    return true;
}

// Port of solver.cpp's applySphereRollingFriction for sphere-vs-box and
// sphere-vs-cylinder pairs whose manifolds now live on the GPU. Geometry is evaluated at q- (the same
// positions the narrowphase used); runs after finishStep so velocities exist,
// mirroring the CPU ordering.
void WebGpuAvbdBackend::applyGpuPairRollingFriction(Solver &solver)
{
    for (const std::pair<Rigid *, Rigid *> &pair : spherePairScratch)
    {
        Rigid *sphere = 0;
        Rigid *other = 0;
        if (pair.first->shape.type == RIGID_SHAPE_SPHERE && pair.second->shape.type != RIGID_SHAPE_SPHERE)
        {
            sphere = pair.first;
            other = pair.second;
        }
        else if (pair.second->shape.type == RIGID_SHAPE_SPHERE && pair.first->shape.type != RIGID_SHAPE_SPHERE)
        {
            sphere = pair.second;
            other = pair.first;
        }
        if (!sphere || sphere->mass <= 0.0f)
            continue;
        // Against a moving box or cylinder only rolling resistance applies
        // (applySphereRollingFriction leaves such a pair alone otherwise).
        bool otherIsDynamic = other->mass > 0.0f;
        if (otherIsDynamic && (!solver.sphereContactFriction || solver.sphereRollingResistance <= 0.0f))
            continue;

        float materialFriction = sqrtf(sphere->friction * other->friction);
        if (materialFriction <= 0.0f)
            continue;

        // Contact existence + box->sphere normal at q-.
        float3 normal;
        bool hit = false;
        if (other->shape.type == RIGID_SHAPE_CYLINDER)
        {
            float3 axis = rotate(other->initialAng, float3{0.0f, 0.0f, 1.0f});
            float3 offset = sphere->initialLin - other->initialLin;
            float t = dot(offset, axis);
            float3 radial = offset - axis * t;
            float radialLen = length(radial);
            if (radialLen <= other->shape.radius && fabsf(t) <= other->shape.halfLength)
            {
                hit = true;
                if (other->shape.radius - radialLen < other->shape.halfLength - fabsf(t))
                    normal = radialLen > 1.0e-6f ? radial / radialLen : float3{0.0f, 0.0f, 1.0f};
                else
                    normal = axis * (t >= 0.0f ? 1.0f : -1.0f);
            }
            else
            {
                float scale = radialLen > other->shape.radius ? other->shape.radius / radialLen : 1.0f;
                float3 closest = other->initialLin + axis * clamp(t, -other->shape.halfLength, other->shape.halfLength) + radial * scale;
                float3 d = sphere->initialLin - closest;
                float distSq = lengthSq(d);
                if (distSq <= sphere->shape.radius * sphere->shape.radius && distSq > 1.0e-6f)
                {
                    hit = true;
                    normal = d / sqrtf(distSq);
                }
            }
        }
        else
        {
            float3 half = other->size * 0.5f;
            quat invRot = conjugate(other->initialAng);
            float3 local = rotate(invRot, sphere->initialLin - other->initialLin);
            float3 clamped = {clamp(local.x, -half.x, half.x), clamp(local.y, -half.y, half.y), clamp(local.z, -half.z, half.z)};
            float3 d = local - clamped;
            bool inside = d.x == 0.0f && d.y == 0.0f && d.z == 0.0f;
            if (inside || lengthSq(d) <= sphere->shape.radius * sphere->shape.radius)
            {
                hit = true;
                if (inside)
                {
                    normal = float3{0.0f, 0.0f, 1.0f};
                }
                else
                {
                    float3 worldD = rotate(other->initialAng, d);
                    float len = sqrtf(lengthSq(worldD));
                    normal = len > 1.0e-6f ? worldD / len : float3{0.0f, 0.0f, 1.0f};
                }
            }
        }
        if (!hit)
            continue;

        if (solver.sphereContactFriction)
        {
            // As applyRollingResistance(Solver &, Manifold *): each side
            // resists its spin relative to the other, both taken before
            // either changes. A box does not roll; a cylinder on its side
            // resists only the roll about its axis.
            float3 relative = sphere->velocityAng - other->velocityAng;
            solver.applyRollingResistance(sphere, relative, otherIsDynamic);
            solver.world.updateBodyFromRigid(sphere);
            if (otherIsDynamic && other->shape.type == RIGID_SHAPE_CYLINDER)
            {
                relative = -relative;
                float3 axis = rotate(other->positionAng, float3{0.0f, 0.0f, 1.0f});
                if (fabsf(dot(axis, normal)) <= 0.5f)
                    relative = axis * dot(relative, axis);
                solver.applyRollingResistance(other, relative, true);
                solver.world.updateBodyFromRigid(other);
            }
            continue;
        }

        float blend = clamp(materialFriction * 0.08f, 0.0f, 0.18f);
        float3 rWorld = -normal * sphere->shape.radius;
        float3 contactVelocity = sphere->velocityLin + cross(sphere->velocityAng, rWorld);
        float3 tangentVelocity = contactVelocity - normal * dot(contactVelocity, normal);
        sphere->velocityLin -= tangentVelocity * blend;
        float3 desiredOmega = cross(normal, sphere->velocityLin) / sphere->shape.radius;
        sphere->velocityAng += (desiredOmega - sphere->velocityAng) * blend;
        solver.world.updateBodyFromRigid(sphere);
    }
}

// Port of solver.cpp's applyRollingResistance(Solver &, Manifold *) for box
// and cylinder pairs whose manifolds live on the GPU. The narrowphase
// reports which pairs touch, which roll, and which cylinders lie on their
// side.
void WebGpuAvbdBackend::applyManifoldPairRollingResistance(Solver &solver)
{
    if (solver.sphereRollingResistance <= 0.0f || manifoldPairFlags.size() != manifoldPairScratch.size())
        return;
    for (size_t k = 0; k < manifoldPairScratch.size(); ++k)
    {
        uint32_t flags = manifoldPairFlags[k];
        if ((flags & 3u) != 3u) // touching and rolling
            continue;
        Rigid *bodyA = manifoldPairScratch[k].first;
        Rigid *bodyB = manifoldPairScratch[k].second;
        if (bodyA->friction * bodyB->friction <= 0.0f)
            continue;
        float3 spinA = bodyA->velocityAng;
        float3 spinB = bodyB->velocityAng;
        for (int side = 0; side < 2; ++side)
        {
            Rigid *body = side == 0 ? bodyA : bodyB;
            Rigid *other = side == 0 ? bodyB : bodyA;
            if (body->shape.type != RIGID_SHAPE_CYLINDER || body->mass <= 0.0f)
                continue;
            float3 relative = side == 0 ? spinA - spinB : spinB - spinA;
            if (flags & (side == 0 ? 4u : 8u))
            {
                float3 axis = rotate(body->positionAng, float3{0.0f, 0.0f, 1.0f});
                relative = axis * dot(relative, axis); // on its side: only the roll about its axis
            }
            solver.applyRollingResistance(body, relative, other->mass > 0.0f);
            solver.world.updateBodyFromRigid(body);
        }
    }
}

void WebGpuAvbdBackend::step(Solver &solver)
{
    if (ctx == nullptr || !ctx->deviceReady || gpuBroken || !ensurePipelines())
    {
        solver.stepCpuReference();
        return;
    }
    errorCountAtStepStart = ctx->errorCount;

    // Route broadphase-overlapping sphere-sphere pairs to the GPU
    // narrowphase instead of CPU manifolds.
    frameIndex++;
    spherePairScratch.clear();
    solver.spherePairSink = &spherePairScratch;
    manifoldPairScratch.clear();
    // AVBD_CPU_MANIFOLDS=1 keeps box and cylinder contacts on the CPU, for
    // telling a contact kernel fault from a solver one. That includes a
    // sphere against a moving box or cylinder (see isGpuNarrowphasePair).
    static const bool cpuManifolds = std::getenv("AVBD_CPU_MANIFOLDS") != nullptr;
    solver.manifoldPairSink = cpuManifolds ? nullptr : &manifoldPairScratch;

    // finishStep's end-of-step sync leaves SimWorld current, and nothing in
    // prepare/solve reads it, so skip the redundant start-of-step sync.
    solver.prepareStep(true);
    solver.spherePairSink = nullptr;
    solver.manifoldPairSink = nullptr;
    Clock::time_point buildBegin = Clock::now();
    buildFrame(solver);
    g_avbdGpuStats.buildFrameMs = elapsedMsAvbd(buildBegin, Clock::now());

    bool gpuOk = false;
    g_avbdGpuStats.submitMs = 0.0f;
    g_avbdGpuStats.waitMs = 0.0f;
    g_avbdGpuStats.applyMs = 0.0f;
    if (!solvedBodiesFlat.empty())
    {
        Clock::time_point begin = Clock::now();
        frameWaitMs = 0.0f;
        bool submitted = runGpuIterations(solver);
        g_avbdGpuStats.submitMs = elapsedMsAvbd(begin, Clock::now());
        Clock::time_point readbackBegin = Clock::now();
        gpuOk = submitted && readbackAndApply(solver);
        float readbackMs = elapsedMsAvbd(readbackBegin, Clock::now());
        g_avbdGpuStats.waitMs = frameWaitMs;
        g_avbdGpuStats.applyMs = readbackMs - frameWaitMs;
        if (gpuOk)
            solver.stats.primalSolveMs = elapsedMsAvbd(begin, Clock::now());
    }

    if (!gpuOk && !solvedBodiesFlat.empty())
    {
        if (ctx->errorCount != errorCountAtStepStart)
        {
            // Device errors are not transient: route every following step
            // through the full CPU reference path (with CPU sphere manifolds)
            // instead of limping on without the GPU-resident contacts.
            gpuBroken = true;
            std::fprintf(stderr, "WebGPU AVBD: device errors detected (%s); falling back to CPU permanently\n",
                         ctx->statusText());
        }
        else if (!warnedFallback)
        {
            std::fprintf(stderr, "WebGPU AVBD: GPU iteration unavailable, using CPU iterate fallback\n");
            warnedFallback = true;
        }
        g_avbdGpuStats.cpuIterateFallbacks++;
        solver.iteratePrimalDualCpu();
    }

    g_avbdGpuStats.active = true;
    g_avbdGpuStats.gpuIterateMs = gpuOk ? solver.stats.primalSolveMs : 0.0f;
    g_avbdGpuStats.bodies = (int)solvedBodiesFlat.size();
    g_avbdGpuStats.contacts = (int)(gpuContacts.size() + spherePairScratch.size());
    g_avbdGpuStats.spherePairs = (int)spherePairScratch.size();
    g_avbdGpuStats.manifoldPairs = (int)manifoldPairScratch.size();
    int touching = 0;
    if (manifoldPairFlags.size() == manifoldPairScratch.size())
    {
        for (uint32_t flags : manifoldPairFlags)
            touching += (int)(flags & 1u);
    }
    g_avbdGpuStats.manifoldPairsTouching = touching;
    g_avbdGpuStats.joints = (int)gpuJoints.size();
    g_avbdGpuStats.springs = (int)gpuSprings.size();
    g_avbdGpuStats.colors = (int)colorRanges.size();

    solver.finishStep();

    if (gpuOk)
    {
        applyGpuPairRollingFriction(solver);
        applyManifoldPairRollingResistance(solver);
    }
}

} // namespace

std::unique_ptr<PhysicsBackend> makeWebGpuAvbdPhysicsBackend(WebGpuDevice *device)
{
    if (device == nullptr)
        return std::unique_ptr<PhysicsBackend>(new CpuFallbackAvbdBackend());
    return std::unique_ptr<PhysicsBackend>(new WebGpuAvbdBackend(device));
}

#else // !(AVBD_ENABLE_WEBGPU && AVBD_HAS_DAWN)

std::unique_ptr<PhysicsBackend> makeWebGpuAvbdPhysicsBackend(WebGpuDevice *device)
{
    (void)device;
    return std::unique_ptr<PhysicsBackend>(new CpuFallbackAvbdBackend());
}

#endif
