/*
 * GPU narrowphase for box and cylinder pairs (box-box, cylinder-box,
 * cylinder-cylinder), with the contact warmstart that Manifold::initialize
 * does on the CPU.
 *
 * Each function here is a port of the function of the same name in
 * collide.cpp, evaluated at q- (the positions a step starts from). Change one
 * and change the other: viewer/scripts/native-backend-compare.mjs and the
 * check scripts hold the two together.
 *
 * A pair owns MAX_PAIR_CONTACTS contact slots in the shared contact buffer
 * and one block of the pair state buffer, which carries each contact's
 * lambda, penalty, stick flag, feature key and local offsets to the next
 * step. Split into several raw strings: MSVC caps one literal at 16 KB.
 *
 * Compile time: Direct3D's FXC inlines every call and its cost grows much
 * faster than the code, so each heavy routine (the clip, the planar and edge
 * builders, the direction tests) has exactly one call site. The first version
 * of this file, written as a straight port with several call sites each, took
 * five minutes to compile. Keep it this way when changing it, and time it:
 * tint --format hlsl-fxc, then fxc /T cs_5_1.
 */

#pragma once

static const char *AVBD_PAIR_WGSL = R"(
struct Body {
    posLin : vec4<f32>,
    posAng : vec4<f32>,
    initialLin : vec4<f32>, // w: friction (always the body's own)
    initialAng : vec4<f32>,
    inertialLin : vec4<f32>,
    inertialAng : vec4<f32>,
    moment : vec4<f32>,
    shape : vec4<f32>,
    velocity : vec4<f32>,
    halfSize : vec4<f32>,
};

struct ContactC {
    header : vec4<u32>, // bodyA, bodyB, flags, feature key
    n : vec4<f32>,
    t1 : vec4<f32>,
    t2 : vec4<f32>,
    rA : vec4<f32>,
    rB : vec4<f32>,
    c0 : vec4<f32>,
    lambda : vec4<f32>,
    penalty : vec4<f32>,
};

struct Params {
    dtAlphaBeta : vec4<f32>,
    counts : vec4<u32>,
    misc : vec4<f32>,
    sphere : vec4<u32>,
    pairs : vec4<u32>, // pair count, offset of pair records, first contact slot, unused
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read_write> bodies : array<Body>;
@group(0) @binding(2) var<storage, read_write> contacts : array<ContactC>;
@group(0) @binding(3) var<storage, read> pairList : array<u32>;
@group(0) @binding(4) var<storage, read_write> pairState : array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> pairFlags : array<u32>;

const PENALTY_MIN : f32 = 1.0;
const PENALTY_MAX : f32 = 10000000000.0;
const SAT_AXIS_EPSILON : f32 = 1.0e-6;
const PLANE_EPSILON : f32 = 1.0e-5;
const CONTACT_MERGE_DIST_SQ : f32 = 1.0e-6;
const MAX_PAIR_CONTACTS : i32 = 8;
const FEATURE_ROLLING : u32 = 0x00800000u;
const CYLINDER_FEATURE_CAP_FLAT : i32 = 4;
const CYLINDER_FEATURE_CAP_TILTED : i32 = 5;
const CYLINDER_FEATURE_SIDE : i32 = 6;
const KIND_BOX : u32 = 0u;
const KIND_CYLINDER : u32 = 3u;

fn qconj(q : vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

fn qrot(q : vec4<f32>, v : vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    let t = cross(u, v) * 2.0;
    return v + t * q.w + cross(u, t);
}

struct Frame {
    r0 : vec3<f32>,
    r1 : vec3<f32>,
    r2 : vec3<f32>,
};

// maths.h orthonormal
fn orthonormal(n : vec3<f32>) -> Frame {
    var t1 = vec3<f32>(0.0, -n.z, n.y);
    if (abs(n.x) > abs(n.z)) {
        t1 = vec3<f32>(-n.y, n.x, 0.0);
    }
    t1 = normalize(t1);
    return Frame(n, t1, cross(n, t1));
}

// A box (OBB) or a cylinder (CylinderShape; its axis is ax2).
struct Shape {
    kind : u32,
    center : vec3<f32>,
    rot : vec4<f32>,
    ax0 : vec3<f32>,
    ax1 : vec3<f32>,
    ax2 : vec3<f32>,
    half : vec3<f32>,
    radius : f32,
    halfLen : f32,
};

fn makeShape(b : Body) -> Shape {
    var s : Shape;
    s.kind = u32(b.moment.w);
    s.center = b.initialLin.xyz;
    s.rot = b.initialAng;
    s.ax0 = qrot(s.rot, vec3<f32>(1.0, 0.0, 0.0));
    s.ax1 = qrot(s.rot, vec3<f32>(0.0, 1.0, 0.0));
    s.ax2 = qrot(s.rot, vec3<f32>(0.0, 0.0, 1.0));
    s.half = b.halfSize.xyz;
    s.radius = b.shape.x;
    s.halfLen = b.shape.y;
    return s;
}

fn isCyl(s : Shape) -> bool {
    return s.kind == KIND_CYLINDER;
}

fn sAxis(s : Shape, i : i32) -> vec3<f32> {
    if (i == 0) { return s.ax0; }
    if (i == 1) { return s.ax1; }
    return s.ax2;
}

fn sgnGe(x : f32) -> f32 {
    return select(-1.0, 1.0, x >= 0.0);
}

// ---- contact list (addContact) ----

struct Acc {
    count : i32,
    xA : array<vec3<f32>, 8>,
    xB : array<vec3<f32>, 8>,
    key : array<u32, 8>,
};

fn addContact(acc : ptr<function, Acc>, xA : vec3<f32>, xB : vec3<f32>, key : u32) -> bool {
    let mid = (xA + xB) * 0.5;
    let n = (*acc).count;
    for (var i = 0; i < n; i = i + 1) {
        let d = mid - ((*acc).xA[i] + (*acc).xB[i]) * 0.5;
        if (dot(d, d) < CONTACT_MERGE_DIST_SQ) {
            return false;
        }
    }
    if (n >= MAX_PAIR_CONTACTS) {
        return false;
    }
    (*acc).xA[n] = xA;
    (*acc).xB[n] = xB;
    (*acc).key[n] = key;
    (*acc).count = n + 1;
    return true;
}

// ---- box helpers ----

fn supportPoint(box : Shape, dir : vec3<f32>) -> vec3<f32> {
    return box.center
        + box.ax0 * (box.half.x * sgnGe(dot(dir, box.ax0)))
        + box.ax1 * (box.half.y * sgnGe(dot(dir, box.ax1)))
        + box.ax2 * (box.half.z * sgnGe(dot(dir, box.ax2)));
}

fn closestPointOnOBB(box : Shape, p : vec3<f32>) -> vec3<f32> {
    let d = p - box.center;
    return box.center
        + box.ax0 * clamp(dot(d, box.ax0), -box.half.x, box.half.x)
        + box.ax1 * clamp(dot(d, box.ax1), -box.half.y, box.half.y)
        + box.ax2 * clamp(dot(d, box.ax2), -box.half.z, box.half.z);
}

fn boxExtent(box : Shape, n : vec3<f32>) -> f32 {
    return box.half.x * abs(dot(n, box.ax0)) + box.half.y * abs(dot(n, box.ax1)) + box.half.z * abs(dot(n, box.ax2));
}

fn chooseIncidentFaceAxis(box : Shape, referenceNormal : vec3<f32>) -> i32 {
    var axis = 0;
    var best = -3.0e38;
    for (var i = 0; i < 3; i = i + 1) {
        let d = abs(dot(sAxis(box, i), referenceNormal));
        if (d > best) {
            best = d;
            axis = i;
        }
    }
    return axis;
}

struct FaceAxes {
    u : vec3<f32>,
    v : vec3<f32>,
    extentU : f32,
    extentV : f32,
};

fn getFaceAxes(box : Shape, axisIndex : i32) -> FaceAxes {
    if (axisIndex == 0) {
        return FaceAxes(box.ax1, box.ax2, box.half.y, box.half.z);
    }
    if (axisIndex == 1) {
        return FaceAxes(box.ax0, box.ax2, box.half.x, box.half.z);
    }
    return FaceAxes(box.ax0, box.ax1, box.half.x, box.half.y);
}

fn buildIncidentFace(box : Shape, axisIndex : i32, referenceNormal : vec3<f32>, verts : ptr<function, array<vec3<f32>, 16>>) {
    let axis = sAxis(box, axisIndex);
    let faceNormal = axis * select(1.0, -1.0, dot(axis, referenceNormal) > 0.0);
    let faceCenter = box.center + faceNormal * box.half[axisIndex];
    let f = getFaceAxes(box, axisIndex);
    (*verts)[0] = faceCenter + f.u * f.extentU + f.v * f.extentV;
    (*verts)[1] = faceCenter - f.u * f.extentU + f.v * f.extentV;
    (*verts)[2] = faceCenter - f.u * f.extentU - f.v * f.extentV;
    (*verts)[3] = faceCenter + f.u * f.extentU - f.v * f.extentV;
}

fn clipPolygonAgainstPlane(src : ptr<function, array<vec3<f32>, 16>>, srcCount : i32, planeNormal : vec3<f32>, planeOffset : f32,
                           dst : ptr<function, array<vec3<f32>, 16>>) -> i32 {
    if (srcCount <= 0) {
        return 0;
    }
    var outCount = 0;
    var a = (*src)[srcCount - 1];
    var da = dot(planeNormal, a) - planeOffset;
    for (var i = 0; i < srcCount; i = i + 1) {
        let b = (*src)[i];
        let db = dot(planeNormal, b) - planeOffset;
        let aInside = da <= PLANE_EPSILON;
        let bInside = db <= PLANE_EPSILON;
        if (aInside != bInside) {
            var t = 0.0;
            let denom = da - db;
            if (abs(denom) > SAT_AXIS_EPSILON) {
                t = clamp(da / denom, 0.0, 1.0);
            }
            if (outCount < 16) {
                (*dst)[outCount] = a + (b - a) * t;
                outCount = outCount + 1;
            }
        }
        if (bInside && outCount < 16) {
            (*dst)[outCount] = b;
            outCount = outCount + 1;
        }
        a = b;
        da = db;
    }
    return outCount;
}

struct SegPair {
    c0 : vec3<f32>,
    c1 : vec3<f32>,
};

fn closestPointsOnSegments(p0 : vec3<f32>, p1 : vec3<f32>, q0 : vec3<f32>, q1 : vec3<f32>) -> SegPair {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a <= SAT_AXIS_EPSILON && e <= SAT_AXIS_EPSILON) {
        return SegPair(p0, q0);
    }
    if (a <= SAT_AXIS_EPSILON) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if (e <= SAT_AXIS_EPSILON) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (abs(denom) > SAT_AXIS_EPSILON) {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return SegPair(p0 + d1 * s, q0 + d2 * t);
}

fn closestPointOnSegment(a : vec3<f32>, b : vec3<f32>, p : vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let denom = dot(ab, ab);
    if (denom < SAT_AXIS_EPSILON) {
        return a;
    }
    return a + ab * clamp(dot(p - a, ab) / denom, 0.0, 1.0);
}

)" R"(
// ---- flat faces and what meets them (PlanarFace, incidentFeature, buildPlanarManifold) ----

struct PlanarFace {
    center : vec3<f32>,
    normal : vec3<f32>,
    planeNormal : array<vec3<f32>, 8>,
    planeOffset : array<f32, 8>,
    planeCount : i32,
    id : i32,
};

fn boxPlanarFace(box : Shape, axisIndex : i32, outward : vec3<f32>) -> PlanarFace {
    let axis = sAxis(box, axisIndex);
    var face : PlanarFace;
    face.normal = axis * sgnGe(dot(outward, axis));
    face.center = box.center + face.normal * box.half[axisIndex];
    let f = getFaceAxes(box, axisIndex);
    face.planeCount = 4;
    face.planeNormal[0] = f.u;
    face.planeNormal[1] = -f.u;
    face.planeNormal[2] = f.v;
    face.planeNormal[3] = -f.v;
    face.planeOffset[0] = dot(f.u, face.center) + f.extentU;
    face.planeOffset[1] = -dot(f.u, face.center) + f.extentU;
    face.planeOffset[2] = dot(f.v, face.center) + f.extentV;
    face.planeOffset[3] = -dot(f.v, face.center) + f.extentV;
    face.id = axisIndex;
    return face;
}

fn capPlanarFace(c : Shape, outward : vec3<f32>) -> PlanarFace {
    var face : PlanarFace;
    face.normal = c.ax2 * sgnGe(dot(outward, c.ax2));
    face.center = c.center + face.normal * c.halfLen;
    let frame = orthonormal(face.normal);
    face.planeCount = 8;
    for (var i = 0; i < 8; i = i + 1) {
        let angle = f32(i) * 0.78539816;
        let d = frame.r1 * cos(angle) + frame.r2 * sin(angle);
        face.planeNormal[i] = d;
        face.planeOffset[i] = dot(d, face.center) + c.radius;
    }
    face.id = 3;
    return face;
}

fn convexPlanarFace(s : Shape, faceIndex : i32, outward : vec3<f32>) -> PlanarFace {
    if (isCyl(s)) {
        return capPlanarFace(s, outward);
    }
    return boxPlanarFace(s, faceIndex, outward);
}

// Returns the vertex count; the feature id goes to idOut.
fn incidentFeature(s : Shape, referenceCenter : vec3<f32>, referenceNormal : vec3<f32>,
                   verts : ptr<function, array<vec3<f32>, 16>>, idOut : ptr<function, i32>) -> i32 {
    if (!isCyl(s)) {
        let id = chooseIncidentFaceAxis(s, referenceNormal);
        *idOut = id;
        buildIncidentFace(s, id, referenceNormal, verts);
        return 4;
    }

    let toward = -referenceNormal;
    let along = dot(s.ax2, toward);
    let radial = toward - s.ax2 * along;
    let radialLen = length(radial);

    if (abs(along) >= 0.7071) {
        let capCenter = s.center + s.ax2 * select(-s.halfLen, s.halfLen, along >= 0.0);
        var e0 = s.ax0;
        var lyingFlat = radialLen < 1.0e-4;
        if (!lyingFlat) {
            let highest = capCenter - radial * (s.radius / radialLen);
            lyingFlat = dot(highest - referenceCenter, referenceNormal) <= 0.0;
        }
        if (lyingFlat) {
            *idOut = CYLINDER_FEATURE_CAP_FLAT;
        } else {
            e0 = radial / radialLen;
            *idOut = CYLINDER_FEATURE_CAP_TILTED;
        }
        let e1 = cross(s.ax2, e0);
        (*verts)[0] = capCenter + e0 * s.radius;
        (*verts)[1] = capCenter + e1 * s.radius;
        (*verts)[2] = capCenter - e0 * s.radius;
        (*verts)[3] = capCenter - e1 * s.radius;
        return 4;
    }

    var e0 = orthonormal(s.ax2).r1;
    if (radialLen > 1.0e-6) {
        e0 = radial / radialLen;
    }
    (*verts)[0] = s.center - s.ax2 * s.halfLen + e0 * s.radius;
    (*verts)[1] = s.center + s.ax2 * s.halfLen + e0 * s.radius;
    *idOut = CYLINDER_FEATURE_SIDE;
    return 2;
}

// boxStyle false: buildPlanarManifold (keys 0x08/0x09, rolling bit).
// boxStyle true: the clipping half of buildFaceManifold (keys 0x00/0x01).
// Returns the number of contacts added, or -1 when the incident feature was
// clipped away entirely.
fn buildPlanarManifold(acc : ptr<function, Acc>, incident : Shape, referenceIsA : bool, face : PlanarFace, boxStyle : bool) -> i32 {
    var clip0 : array<vec3<f32>, 16>;
    var clip1 : array<vec3<f32>, 16>;
    var incidentId = 0;
    var count = incidentFeature(incident, face.center, face.normal, &clip0, &incidentId);

    // One call site for the clip (see the note on compile time at the top).
    var clippedAway = false;
    for (var i = 0; i < face.planeCount; i = i + 1) {
        count = clipPolygonAgainstPlane(&clip0, count, face.planeNormal[i], face.planeOffset[i], &clip1);
        clip0 = clip1;
        if (count == 0) {
            clippedAway = true;
            break;
        }
    }
    if (clippedAway) {
        return -1;
    }

    var prefix : u32;
    if (boxStyle) {
        prefix = select(1u, 0u, referenceIsA) << 24u;
        prefix = prefix | ((u32(face.id) & 0xFFu) << 16u);
    } else {
        prefix = select(0x09u, 0x08u, referenceIsA) << 24u;
        prefix = prefix | ((u32(face.id) & 0x7Fu) << 16u);
    }
    prefix = prefix | ((u32(incidentId) & 0xFFu) << 8u);
    if (!boxStyle && isCyl(incident) && incidentId != CYLINDER_FEATURE_CAP_FLAT) {
        prefix = prefix | FEATURE_ROLLING;
    }

    let before = (*acc).count;
    for (var i = 0; i < count; i = i + 1) {
        if ((*acc).count >= MAX_PAIR_CONTACTS) {
            break;
        }
        let pIncident = clip0[i];
        let dist = dot(pIncident - face.center, face.normal);
        if (dist > PLANE_EPSILON) {
            continue;
        }
        let pReference = pIncident - face.normal * dist;
        if (referenceIsA) {
            addContact(acc, pReference, pIncident, prefix | (u32(i) & 0xFFu));
        } else {
            addContact(acc, pIncident, pReference, prefix | (u32(i) & 0xFFu));
        }
    }
    return (*acc).count - before;
}

// ---- which features meet (the deciding half of collideBoxes and collideConvexPair) ----

// What a pair's test settled on. The contact points are built afterwards, in
// one place, from the features named here.
struct Decision {
    hit : bool,
    edge : bool,            // edges, rims or sides meet; otherwise a flat face is the reference
    normalAB : vec3<f32>,   // A to B: the face normal, or the edge direction of two boxes
    referenceIsA : bool,
    faceIndex : i32,
    indexA : i32,           // box edges
    indexB : i32,
    refinedN : vec3<f32>,   // collideConvexPair's refined direction and overlap
    refinedSeparation : f32,
};

fn supportEdge(box : Shape, axisIndex : i32, dir : vec3<f32>) -> SegPair {
    let axis1 = (axisIndex + 1) % 3;
    let axis2 = (axisIndex + 2) % 3;
    let a1 = sAxis(box, axis1);
    let a2 = sAxis(box, axis2);
    let edgeCenter = box.center
        + a1 * (box.half[axis1] * sgnGe(dot(dir, a1)))
        + a2 * (box.half[axis2] * sgnGe(dot(dir, a2)));
    let along = sAxis(box, axisIndex) * box.half[axisIndex];
    return SegPair(edgeCenter - along, edgeCenter + along);
}

// collideBoxes up to the choice of axis. Candidates are tested in the CPU's
// order: A's faces, B's faces, then the nine edge crosses.
fn satBoxes(boxA : Shape, boxB : Shape) -> Decision {
    var dec : Decision;
    dec.hit = false;
    let delta = boxB.center - boxA.center;

    var faceValid = false;
    var faceSeparation = -3.0e38;
    var faceNormal = vec3<f32>(0.0);
    var faceKind = 0;
    var faceIndex = 0;
    var edgeValid = false;
    var edgeSeparation = -3.0e38;
    var edgeNormal = vec3<f32>(0.0);
    var edgeA = 0;
    var edgeB = 0;
    var apart = false;

    for (var k = 0; k < 15; k = k + 1) {
        var axis : vec3<f32>;
        var i = 0;
        var j = 0;
        if (k < 3) {
            i = k;
            axis = sAxis(boxA, i);
        } else if (k < 6) {
            j = k - 3;
            axis = sAxis(boxB, j);
        } else {
            i = (k - 6) / 3;
            j = (k - 6) % 3;
            axis = cross(sAxis(boxA, i), sAxis(boxB, j));
        }
        let lenSq = dot(axis, axis);
        if (lenSq < SAT_AXIS_EPSILON) {
            continue;
        }
        var n = axis / sqrt(lenSq);
        if (dot(n, delta) < 0.0) {
            n = -n;
        }
        let separation = abs(dot(delta, n)) - (boxExtent(boxA, n) + boxExtent(boxB, n));
        if (separation > 0.0) {
            apart = true;
        } else if (k < 6) {
            if (!faceValid || separation > faceSeparation + 5.0e-4) { // faceBias: see testAxis
                faceValid = true;
                faceSeparation = separation;
                faceNormal = n;
                faceKind = select(1, 0, k < 3);
                faceIndex = select(j, i, k < 3);
            }
        } else if (!edgeValid || separation > edgeSeparation) {
            edgeValid = true;
            edgeSeparation = separation;
            edgeNormal = n;
            edgeA = i;
            edgeB = j;
        }
    }
    if (apart || !faceValid) {
        return dec;
    }

    dec.hit = true;
    if (edgeValid && 0.95 * edgeSeparation > faceSeparation + 0.01) {
        dec.edge = true;
        dec.normalAB = edgeNormal;
        dec.indexA = edgeA;
        dec.indexB = edgeB;
    } else {
        dec.edge = false;
        dec.normalAB = faceNormal;
        dec.referenceIsA = faceKind == 0;
        dec.faceIndex = faceIndex;
    }
    return dec;
}

)" R"(
// ---- cylinders (convexExtent ... collideConvexPair) ----

fn convexExtent(s : Shape, n : vec3<f32>) -> f32 {
    if (isCyl(s)) {
        let along = dot(n, s.ax2);
        return abs(along) * s.halfLen + s.radius * sqrt(max(0.0, 1.0 - along * along));
    }
    return boxExtent(s, n);
}

fn convexSupport(s : Shape, n : vec3<f32>) -> vec3<f32> {
    if (isCyl(s)) {
        let along = dot(n, s.ax2);
        let radial = n - s.ax2 * along;
        let radialLenSq = dot(radial, radial);
        var p = s.center + s.ax2 * select(-s.halfLen, s.halfLen, along >= 0.0);
        if (radialLenSq > SAT_AXIS_EPSILON) {
            p = p + radial * (s.radius / sqrt(radialLenSq));
        }
        return p;
    }
    return supportPoint(s, n);
}

fn closestPointOnCylinder(c : Shape, p : vec3<f32>) -> vec3<f32> {
    let d = p - c.center;
    let t = dot(d, c.ax2);
    let radial = d - c.ax2 * t;
    let radialLen = length(radial);
    var scale = 1.0;
    if (radialLen > c.radius) {
        scale = c.radius / radialLen;
    }
    return c.center + c.ax2 * clamp(t, -c.halfLen, c.halfLen) + radial * scale;
}

fn closestPointOnConvex(s : Shape, p : vec3<f32>) -> vec3<f32> {
    if (isCyl(s)) {
        return closestPointOnCylinder(s, p);
    }
    return closestPointOnOBB(s, p);
}

fn convexSeparation(a : Shape, b : Shape, delta : vec3<f32>, n : vec3<f32>) -> f32 {
    return dot(n, delta) - convexExtent(a, n) - convexExtent(b, n);
}

fn supportSegment(s : Shape, dir : vec3<f32>) -> SegPair {
    let flatTol = 0.02;
    if (isCyl(s)) {
        let along = dot(dir, s.ax2);
        let radial = dir - s.ax2 * along;
        let radialLen = length(radial);
        if (abs(along) < flatTol && radialLen > 1.0e-6) {
            let e = radial * (s.radius / radialLen);
            return SegPair(s.center - s.ax2 * s.halfLen + e, s.center + s.ax2 * s.halfLen + e);
        }
        let p = convexSupport(s, dir);
        return SegPair(p, p);
    }

    var point = s.center;
    var freeAxis = -1;
    for (var i = 0; i < 3; i = i + 1) {
        let axis = sAxis(s, i);
        let d = dot(dir, axis);
        if (abs(d) < flatTol) {
            if (freeAxis < 0) {
                freeAxis = i;
            }
        } else {
            point = point + axis * select(-s.half[i], s.half[i], d >= 0.0);
        }
    }
    if (freeAxis < 0) {
        return SegPair(point, point);
    }
    let along = sAxis(s, freeAxis) * s.half[freeAxis];
    return SegPair(point - along, point + along);
}

fn buildEdgeManifold(acc : ptr<function, Acc>, a : Shape, b : Shape, normalAB : vec3<f32>, separation : f32) {
    // One call site for supportSegment: side 0 is A along the normal, side 1
    // is B against it.
    var segs : array<SegPair, 2>;
    for (var side = 0; side < 2; side = side + 1) {
        var s = a;
        var dir = normalAB;
        if (side == 1) {
            s = b;
            dir = -normalAB;
        }
        segs[side] = supportSegment(s, dir);
    }
    let sa = segs[0];
    let sb = segs[1];
    let key = 0x0A000000u | FEATURE_ROLLING;

    let dA = sa.c1 - sa.c0;
    let dB = sb.c1 - sb.c0;
    let lenA = length(dA);
    let lenB = length(dB);
    if (lenA > 1.0e-4 && lenB > 1.0e-4) {
        let uA = dA / lenA;
        let uB = dB / lenB;
        let c = cross(uA, uB);
        if (dot(c, c) < 1.0e-3) {
            let t0 = dot(sb.c0 - sa.c0, uA);
            let t1 = dot(sb.c1 - sa.c0, uA);
            let lo = max(0.0, min(t0, t1));
            let hi = min(lenA, max(t0, t1));
            if (hi > lo) {
                let offset = normalAB * separation;
                addContact(acc, sa.c0 + uA * lo, sa.c0 + uA * lo + offset, key | 0x100u);
                addContact(acc, sa.c0 + uA * hi, sa.c0 + uA * hi + offset, key | 0x101u);
                return;
            }
        }
    }

    let cp = closestPointsOnSegments(sa.c0, sa.c1, sb.c0, sb.c1);
    let mid = (cp.c0 + cp.c1) * 0.5;
    addContact(acc, mid - normalAB * (separation * 0.5), mid + normalAB * (separation * 0.5), key);
}

fn faceCountOf(s : Shape) -> i32 {
    return select(3, 1, isCyl(s));
}

fn faceAxisOf(s : Shape, i : i32) -> vec3<f32> {
    if (isCyl(s)) {
        return s.ax2;
    }
    return sAxis(s, i);
}

// collideConvexPair up to the choice of direction. The candidate directions
// are listed first, in the CPU's order, and then offered one by one
// (offerAxis), so the offering code exists once.
fn satConvex(a : Shape, b : Shape) -> Decision {
    var dec : Decision;
    dec.hit = false;
    let delta = b.center - a.center;
    let faceBias = 5.0e-4;
    let faceCountA = faceCountOf(a);
    let faceCountB = faceCountOf(b);

    var axes : array<vec3<f32>, 20>;
    var axisInfo : array<u32, 20>; // bit0 face, bit1 face of A, bits 2.. face index
    var count = 0;

    // Flat faces: box faces before cylinder caps, A before B.
    for (var phase = 0; phase < 2; phase = phase + 1) {
        for (var side = 0; side < 2; side = side + 1) {
            var s = a;
            if (side == 1) {
                s = b;
            }
            if (isCyl(s) != (phase == 1)) {
                continue;
            }
            let faces = faceCountOf(s);
            for (var i = 0; i < faces; i = i + 1) {
                axes[count] = faceAxisOf(s, i);
                axisInfo[count] = 1u | select(0u, 2u, side == 0) | (u32(i) << 2u);
                count = count + 1;
            }
        }
    }
    // Edges, rims and sides.
    for (var i = 0; i < faceCountA; i = i + 1) {
        for (var j = 0; j < faceCountB; j = j + 1) {
            axes[count] = cross(faceAxisOf(a, i), faceAxisOf(b, j));
            axisInfo[count] = 0u;
            count = count + 1;
        }
    }
    // From each cylinder's axis to the nearest point of the other shape
    // (nearestToCylinderAxis), and the same with its along-axis part removed.
    for (var side = 0; side < 2; side = side + 1) {
        var c = a;
        var other = b;
        if (side == 1) {
            c = b;
            other = a;
        }
        if (!isCyl(c)) {
            continue;
        }
        let p0 = c.center - c.ax2 * c.halfLen;
        let p1 = c.center + c.ax2 * c.halfLen;
        var onAxis = closestPointOnSegment(p0, p1, other.center);
        var onOther = onAxis;
        for (var i = 0; i < 3; i = i + 1) {
            onOther = closestPointOnConvex(other, onAxis);
            onAxis = closestPointOnSegment(p0, p1, onOther);
        }
        let toOther = onOther - onAxis;
        axes[count] = toOther;
        axisInfo[count] = 0u;
        axes[count + 1] = toOther - c.ax2 * dot(toOther, c.ax2);
        axisInfo[count + 1] = 0u;
        count = count + 2;
    }

    // best[0]: flat faces. best[1]: everything else.
    var bestN : array<vec3<f32>, 2>;
    var bestSeparation : array<f32, 2>;
    var bestValid : array<bool, 2>;
    bestValid[0] = false;
    bestValid[1] = false;
    var bestFaceOfA = false;
    var bestFaceIndex = 0;
    var apart = false;
    for (var k = 0; k < count; k = k + 1) {
        let axis = axes[k];
        let lenSq = dot(axis, axis);
        if (lenSq < SAT_AXIS_EPSILON) {
            continue;
        }
        var n = axis / sqrt(lenSq);
        if (dot(n, delta) < 0.0) {
            n = -n;
        }
        let separation = convexSeparation(a, b, delta, n);
        if (separation > 0.0) {
            apart = true;
            break;
        }
        let isFace = (axisInfo[k] & 1u) != 0u;
        let slot = select(1, 0, isFace);
        let bias = select(0.0, faceBias, isFace);
        if (!bestValid[slot] || separation > bestSeparation[slot] + bias) {
            bestValid[slot] = true;
            bestN[slot] = n;
            bestSeparation[slot] = separation;
            if (isFace) {
                bestFaceOfA = (axisInfo[k] & 2u) != 0u;
                bestFaceIndex = i32(axisInfo[k] >> 2u);
            }
        }
    }
    if (apart || !bestValid[0]) {
        return dec;
    }

    // refineAxis, from the better of the two.
    var n = bestN[0];
    var separation = bestSeparation[0];
    if (bestValid[1] && bestSeparation[1] > bestSeparation[0]) {
        n = bestN[1];
        separation = bestSeparation[1];
    }
    var stepSize = 0.1;
    for (var iteration = 0; iteration < 14 && stepSize > 5.0e-4; iteration = iteration + 1) {
        let frame = orthonormal(n);
        var stepN = n;
        var stepSeparation = separation;
        for (var i = 0; i < 4; i = i + 1) {
            var tangent = frame.r1;
            if (i >= 2) {
                tangent = frame.r2;
            }
            tangent = tangent * select(stepSize, -stepSize, (i & 1) == 1);
            let candidate = normalize(n + tangent);
            let sep = convexSeparation(a, b, delta, candidate);
            if (sep > stepSeparation + 1.0e-7) {
                stepSeparation = sep;
                stepN = candidate;
            }
        }
        if (stepSeparation > separation) {
            n = stepN;
            separation = stepSeparation;
        } else {
            stepSize = stepSize * 0.5;
        }
    }
    if (separation > 0.0) {
        return dec;
    }

    dec.hit = true;
    dec.refinedN = n;
    dec.refinedSeparation = separation;
    if (0.95 * separation > bestSeparation[0] + 0.01) {
        dec.edge = true;
        dec.normalAB = n;
    } else {
        dec.edge = false;
        dec.normalAB = bestN[0];
        dec.referenceIsA = bestFaceOfA;
        dec.faceIndex = bestFaceIndex;
    }
    return dec;
}

)" R"(
// ---- kernels ----

fn f2u(v : vec3<f32>) -> vec3<u32> {
    return bitcast<vec3<u32>>(v);
}

fn u2f(v : vec3<u32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(v);
}

@compute @workgroup_size(64)
fn pairNarrowphase(@builtin(global_invocation_id) gid : vec3<u32>) {
    let p = gid.x;
    if (p >= params.pairs.x) {
        return;
    }
    let base = params.pairs.y + p * 4u;
    let ia = pairList[base];
    let ib = pairList[base + 1u];
    let stateBase = pairList[base + 2u] * 32u;
    let fresh = pairList[base + 3u] != 0u;
    let slotBase = params.pairs.z + p * 8u;

    let bA = bodies[ia];
    let bB = bodies[ib];
    let a = makeShape(bA);
    let b = makeShape(bB);

    var acc : Acc;
    acc.count = 0;
    var normalAB = vec3<f32>(0.0, 0.0, 1.0);
    var hit = false;

    let boxPair = !isCyl(a) && !isCyl(b);

    // collideThinStaticBoxTopCylinder's test: a thin static box holds a
    // cylinder on one face however deep it has sunk.
    var topFace : PlanarFace;
    var topNormal = vec3<f32>(0.0); // box to cylinder
    var tryTop = false;
    let cylinderIsA = isCyl(a);
    if (isCyl(a) != isCyl(b)) {
        var box = a;
        var cyl = b;
        var boxBody = bA;
        var cylBody = bB;
        if (cylinderIsA) {
            box = b;
            cyl = a;
            boxBody = bB;
            cylBody = bA;
        }
        if (boxBody.posLin.w <= 0.0) {
            var thinAxis = 0;
            if (box.half.y < box.half[thinAxis]) { thinAxis = 1; }
            if (box.half.z < box.half[thinAxis]) { thinAxis = 2; }
            let axisA = (thinAxis + 1) % 3;
            let axisB = (thinAxis + 2) % 3;
            if (box.half[thinAxis] * 4.0 <= min(box.half[axisA], box.half[axisB])) {
                // thinStaticBoxSide
                let thin = sAxis(box, thinAxis);
                var topSign = sgnGe(thin.z);
                if (abs(thin.z) < 0.5) {
                    let before = cyl.center - (cylBody.velocity.xyz - boxBody.velocity.xyz) * params.dtAlphaBeta.x;
                    topSign = sgnGe(dot(before - box.center, thin));
                }
                topNormal = thin * topSign;
                topFace = boxPlanarFace(box, thinAxis, topNormal);
                tryTop = dot(cyl.center - topFace.center, topNormal) - convexExtent(cyl, topNormal) <= 0.0;
            }
        }
    }

    // Stage 0 tries the thin static top, stage 1 is the general test. Each
    // stage names a flat face or an edge direction; the contact points are
    // then built by the one call of each builder below.
    var stage = select(1, 0, tryTop);
    var finished = false;
    for (var guard = 0; guard < 2 && !finished; guard = guard + 1) {
        var dec : Decision;
        dec.hit = false;
        var planar = false;
        var face : PlanarFace;
        var incident = b;
        var referenceIsA = true;
        if (stage == 0) {
            planar = true;
            face = topFace;
            referenceIsA = !cylinderIsA;
        } else {
            if (boxPair) {
                dec = satBoxes(a, b);
            } else {
                dec = satConvex(a, b);
            }
            if (dec.hit && !dec.edge) {
                planar = true;
                referenceIsA = dec.referenceIsA;
                var reference = a;
                var outward = dec.normalAB;
                if (!referenceIsA) {
                    reference = b;
                    outward = -dec.normalAB;
                }
                face = convexPlanarFace(reference, dec.faceIndex, outward);
            }
        }
        if (!referenceIsA) {
            incident = a;
        }

        var added = 0;
        if (planar) {
            added = buildPlanarManifold(&acc, incident, referenceIsA, face, boxPair);
        }

        if (stage == 0) {
            if (added > 0) {
                hit = true;
                normalAB = select(topNormal, -topNormal, cylinderIsA);
                finished = true;
            } else {
                acc.count = 0;
                stage = 1;
            }
        } else {
            finished = true;
            if (dec.hit) {
                normalAB = dec.normalAB;
                if (boxPair) {
                    if (dec.edge) {
                        // buildEdgeContact
                        let ea = supportEdge(a, dec.indexA, normalAB);
                        let eb = supportEdge(b, dec.indexB, -normalAB);
                        let cp = closestPointsOnSegments(ea.c0, ea.c1, eb.c0, eb.c1);
                        addContact(&acc, cp.c0, cp.c1, (2u << 24u) | ((u32(dec.indexA) & 0xFFu) << 8u) | (u32(dec.indexB) & 0xFFu));
                    } else if (added == 0) {
                        // buildFaceManifold: the face overlaps but nothing lies below it
                        let incidentAxis = chooseIncidentFaceAxis(incident, face.normal);
                        let prefix = (select(1u, 0u, referenceIsA) << 24u) | ((u32(face.id) & 0xFFu) << 16u)
                            | ((u32(incidentAxis) & 0xFFu) << 8u);
                        addContact(&acc, supportPoint(a, normalAB), supportPoint(b, -normalAB), prefix);
                    }
                } else if (dec.edge || added <= 0) {
                    // An edge, a rim or a side; or nothing of the other shape
                    // lies over the face after all.
                    acc.count = 0;
                    normalAB = dec.refinedN;
                    buildEdgeManifold(&acc, a, b, dec.refinedN, dec.refinedSeparation);
                }
                hit = acc.count > 0;
            }
        }
    }
    if (!hit) {
        acc.count = 0;
    }

    // Manifold::initialize: basis, friction, running surfaces, then merge
    // with last step's contacts by feature key.
    let basis = orthonormal(-normalAB);
    let dt = params.dtAlphaBeta.x;
    let alpha = params.dtAlphaBeta.y;
    let gamma = params.misc.x;
    let mu = sqrt(bA.initialLin.w * bB.initialLin.w);
    let surfaceVelocity = vec3<f32>(bA.shape.w - bB.shape.w, bA.velocity.w - bB.velocity.w, bA.halfSize.w - bB.halfSize.w);
    let movingSurface = dot(surfaceVelocity, surfaceVelocity) > 0.0;
    let shift1 = dot(basis.r1, surfaceVelocity) * dt;
    let shift2 = dot(basis.r2, surfaceVelocity) * dt;
    let invA = qconj(bA.initialAng);
    let invB = qconj(bB.initialAng);

    var flags = 0u;
    for (var i = 0; i < MAX_PAIR_CONTACTS; i = i + 1) {
        var rec : ContactC; // zero: an unused slot contributes nothing
        rec.header = vec4<u32>(ia, ib, 0u, 0u);
        if (i < acc.count) {
            let key = acc.key[i];
            let rolling = (key & FEATURE_ROLLING) != 0u;
            var rA = qrot(invA, acc.xA[i] - bA.initialLin.xyz);
            var rB = qrot(invB, acc.xB[i] - bB.initialLin.xyz);
            var lambda = vec3<f32>(0.0);
            var penalty = vec3<f32>(0.0);
            var stick = 0u;
            if (!fresh) {
                for (var j = 0u; j < 8u; j = j + 1u) {
                    let s1 = pairState[stateBase + j * 4u + 1u];
                    let s2 = pairState[stateBase + j * 4u + 2u];
                    if (s2.w == 0u) {
                        break; // valid contacts are packed at the front
                    }
                    if (s1.w == key) {
                        let s0 = pairState[stateBase + j * 4u];
                        lambda = u2f(s0.xyz);
                        penalty = u2f(s1.xyz);
                        stick = s0.w;
                        if (!(rolling || movingSurface || stick == 0u)) {
                            rA = u2f(s2.xyz);
                            rB = u2f(pairState[stateBase + j * 4u + 3u].xyz);
                        }
                        if (rolling) {
                            lambda = vec3<f32>(lambda.x, 0.0, 0.0);
                            stick = 0u;
                        }
                        break;
                    }
                }
            }

            let xA = bA.initialLin.xyz + qrot(bA.initialAng, rA);
            let xB = bB.initialLin.xyz + qrot(bB.initialAng, rB);
            let diff = xA - xB;
            let c0 = vec3<f32>(dot(basis.r0, diff) + params.misc.y, dot(basis.r1, diff), dot(basis.r2, diff));
            lambda = lambda * (alpha * gamma);
            penalty = clamp(penalty * gamma, vec3<f32>(PENALTY_MIN), vec3<f32>(PENALTY_MAX));

            rec.header = vec4<u32>(ia, ib, select(0u, 1u, rolling), key);
            rec.n = vec4<f32>(basis.r0, mu);
            rec.t1 = vec4<f32>(basis.r1, shift1);
            rec.t2 = vec4<f32>(basis.r2, shift2);
            rec.rA = vec4<f32>(rA, 0.0);
            rec.rB = vec4<f32>(rB, 0.0);
            rec.c0 = vec4<f32>(c0, 0.0);
            rec.lambda = vec4<f32>(lambda, f32(stick));
            rec.penalty = vec4<f32>(penalty, 0.0);

            flags = flags | 1u;
            if (rolling) {
                flags = flags | 2u;
            }
        }
        contacts[slotBase + u32(i)] = rec;
    }
    // Which cylinders lie on their side (solver.cpp applyRollingResistance).
    if (abs(dot(a.ax2, basis.r0)) <= 0.5) {
        flags = flags | 4u;
    }
    if (abs(dot(b.ax2, basis.r0)) <= 0.5) {
        flags = flags | 8u;
    }
    pairFlags[p] = flags;
}

@compute @workgroup_size(64)
fn pairPersist(@builtin(global_invocation_id) gid : vec3<u32>) {
    let p = gid.x;
    if (p >= params.pairs.x) {
        return;
    }
    let stateBase = pairList[params.pairs.y + p * 4u + 2u] * 32u;
    let slotBase = params.pairs.z + p * 8u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let c = contacts[slotBase + i];
        let valid = select(0u, 1u, c.penalty.x > 0.0);
        pairState[stateBase + i * 4u] = vec4<u32>(f2u(c.lambda.xyz), select(0u, 1u, c.lambda.w > 0.5));
        pairState[stateBase + i * 4u + 1u] = vec4<u32>(f2u(c.penalty.xyz), c.header.w);
        pairState[stateBase + i * 4u + 2u] = vec4<u32>(f2u(c.rA.xyz), valid);
        pairState[stateBase + i * 4u + 3u] = vec4<u32>(f2u(c.rB.xyz), 0u);
    }
}
)";
