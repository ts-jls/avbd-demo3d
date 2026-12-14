/*
* Copyright (c) 2026 Chris Giles
*
* Permission to use, copy, modify, distribute and sell this software
* and its documentation for any purpose is hereby granted without fee,
* provided that the above copyright notice appear in all copies.
* Chris Giles makes no representations about the suitability
* of this software for any purpose.
* It is provided "as is" without express or implied warranty.
*/

#include "solver.h"
#include <cfloat>
#include <cmath>

namespace
{
constexpr int MAX_CONTACTS = 8;
constexpr int MAX_POLY_VERTS = 16;
constexpr float SAT_AXIS_EPSILON = 1.0e-6f;
constexpr float PLANE_EPSILON = 1.0e-5f;
constexpr float CONTACT_MERGE_DIST_SQ = 1.0e-6f;

enum AxisType
{
    AXIS_FACE_A,
    AXIS_FACE_B,
    AXIS_EDGE
};

struct OBB
{
    float3 center;
    quat rotation;
    float3 half;
    float3 axis[3];
};

struct SatAxis
{
    AxisType type;
    int indexA;
    int indexB;
    float separation;
    float3 normalAB;
    bool valid;
};

struct FaceFrame
{
    int axisIndex;
    float3 normal;
    float3 center;
    float3 u;
    float3 v;
    float extentU;
    float extentV;
};

inline OBB makeOBB(const Rigid* body)
{
    OBB box{};
    box.center = body->positionLin;
    box.rotation = body->positionAng;
    box.half = body->size * 0.5f;
    box.axis[0] = rotate(body->positionAng, float3{ 1.0f, 0.0f, 0.0f });
    box.axis[1] = rotate(body->positionAng, float3{ 0.0f, 1.0f, 0.0f });
    box.axis[2] = rotate(body->positionAng, float3{ 0.0f, 0.0f, 1.0f });
    return box;
}

inline float absDot(float3 a, float3 b)
{
    return fabsf(dot(a, b));
}

inline float3 supportPoint(const OBB& box, const float3& dir)
{
    float sx = dot(dir, box.axis[0]) >= 0.0f ? 1.0f : -1.0f;
    float sy = dot(dir, box.axis[1]) >= 0.0f ? 1.0f : -1.0f;
    float sz = dot(dir, box.axis[2]) >= 0.0f ? 1.0f : -1.0f;

    return box.center
        + box.axis[0] * (box.half.x * sx)
        + box.axis[1] * (box.half.y * sy)
        + box.axis[2] * (box.half.z * sz);
}

inline void getFaceAxes(const OBB& box, int axisIndex, float3& u, float3& v, float& extentU, float& extentV)
{
    if (axisIndex == 0)
    {
        u = box.axis[1];
        v = box.axis[2];
        extentU = box.half.y;
        extentV = box.half.z;
    }
    else if (axisIndex == 1)
    {
        u = box.axis[0];
        v = box.axis[2];
        extentU = box.half.x;
        extentV = box.half.z;
    }
    else
    {
        u = box.axis[0];
        v = box.axis[1];
        extentU = box.half.x;
        extentV = box.half.y;
    }
}

inline void buildFaceFrame(const OBB& box, int axisIndex, const float3& outwardNormal, FaceFrame& frame)
{
    float sign = dot(outwardNormal, box.axis[axisIndex]) >= 0.0f ? 1.0f : -1.0f;
    frame.axisIndex = axisIndex;
    frame.normal = box.axis[axisIndex] * sign;
    frame.center = box.center + frame.normal * box.half[axisIndex];
    getFaceAxes(box, axisIndex, frame.u, frame.v, frame.extentU, frame.extentV);
}

inline int chooseIncidentFaceAxis(const OBB& box, const float3& referenceNormal)
{
    int axis = 0;
    float best = -FLT_MAX;

    for (int i = 0; i < 3; ++i)
    {
        float d = absDot(box.axis[i], referenceNormal);
        if (d > best)
        {
            best = d;
            axis = i;
        }
    }

    return axis;
}

inline void buildIncidentFace(const OBB& box, int axisIndex, const float3& referenceNormal, float3 outVerts[4])
{
    float sign = dot(box.axis[axisIndex], referenceNormal) > 0.0f ? -1.0f : 1.0f;
    float3 faceNormal = box.axis[axisIndex] * sign;
    float3 faceCenter = box.center + faceNormal * box.half[axisIndex];

    float3 u;
    float3 v;
    float extentU;
    float extentV;
    getFaceAxes(box, axisIndex, u, v, extentU, extentV);

    outVerts[0] = faceCenter + u * extentU + v * extentV;
    outVerts[1] = faceCenter - u * extentU + v * extentV;
    outVerts[2] = faceCenter - u * extentU - v * extentV;
    outVerts[3] = faceCenter + u * extentU - v * extentV;
}

inline int clipPolygonAgainstPlane(const float3* inVerts, int inCount, const float3& planeNormal, float planeOffset, float3* outVerts)
{
    if (inCount <= 0)
        return 0;

    int outCount = 0;
    float3 a = inVerts[inCount - 1];
    float da = dot(planeNormal, a) - planeOffset;

    for (int i = 0; i < inCount; ++i)
    {
        float3 b = inVerts[i];
        float db = dot(planeNormal, b) - planeOffset;

        bool aInside = da <= PLANE_EPSILON;
        bool bInside = db <= PLANE_EPSILON;

        if (aInside != bInside)
        {
            float t = 0.0f;
            float denom = da - db;
            if (fabsf(denom) > SAT_AXIS_EPSILON)
                t = clamp(da / denom, 0.0f, 1.0f);

            if (outCount < MAX_POLY_VERTS)
                outVerts[outCount++] = a + (b - a) * t;
        }

        if (bInside && outCount < MAX_POLY_VERTS)
            outVerts[outCount++] = b;

        a = b;
        da = db;
    }

    return outCount;
}

inline bool addContact(Rigid* bodyA, Rigid* bodyB, Manifold::Contact* contacts, int& contactCount, float3* contactMidpoints, float3 xA, float3 xB, int featureKey)
{
    float3 midpoint = (xA + xB) * 0.5f;

    for (int i = 0; i < contactCount; ++i)
    {
        float3 d = midpoint - contactMidpoints[i];
        if (lengthSq(d) < CONTACT_MERGE_DIST_SQ)
            return false;
    }

    if (contactCount >= MAX_CONTACTS)
        return false;

    Manifold::FeaturePair feature{};
    feature.key = featureKey;

    Manifold::Contact& c = contacts[contactCount];
    c.feature = feature;
    c.rA = rotate(conjugate(bodyA->positionAng), xA - bodyA->positionLin);
    c.rB = rotate(conjugate(bodyB->positionAng), xB - bodyB->positionLin);
    contactMidpoints[contactCount] = midpoint;
    ++contactCount;

    return true;
}

// `bias` is how much better a later candidate must be to replace an earlier
// one. Two parallel faces overlap by the same amount to within rounding, and
// without it the reference face, and with it every contact's feature key and
// remembered force, would change hands from step to step.
inline bool testAxis(const OBB& boxA, const OBB& boxB, const float3& delta, const float3& axis, AxisType type, int indexA, int indexB, float bias, SatAxis& best)
{
    float lenSq = lengthSq(axis);
    if (lenSq < SAT_AXIS_EPSILON)
        return true;

    float invLen = 1.0f / sqrtf(lenSq);
    float3 n = axis * invLen;
    if (dot(n, delta) < 0.0f)
        n = -n;

    float distance = fabsf(dot(delta, n));

    float rA =
        boxA.half.x * absDot(n, boxA.axis[0]) +
        boxA.half.y * absDot(n, boxA.axis[1]) +
        boxA.half.z * absDot(n, boxA.axis[2]);

    float rB =
        boxB.half.x * absDot(n, boxB.axis[0]) +
        boxB.half.y * absDot(n, boxB.axis[1]) +
        boxB.half.z * absDot(n, boxB.axis[2]);

    float separation = distance - (rA + rB);
    if (separation > 0.0f)
        return false;

    if (!best.valid || separation > best.separation + bias)
    {
        best.valid = true;
        best.type = type;
        best.indexA = indexA;
        best.indexB = indexB;
        best.separation = separation;
        best.normalAB = n;
    }

    return true;
}

inline void supportEdge(const OBB& box, int axisIndex, const float3& dir, float3& edgeA, float3& edgeB)
{
    int axis1 = (axisIndex + 1) % 3;
    int axis2 = (axisIndex + 2) % 3;

    float sign1 = dot(dir, box.axis[axis1]) >= 0.0f ? 1.0f : -1.0f;
    float sign2 = dot(dir, box.axis[axis2]) >= 0.0f ? 1.0f : -1.0f;

    float3 edgeCenter = box.center
        + box.axis[axis1] * (box.half[axis1] * sign1)
        + box.axis[axis2] * (box.half[axis2] * sign2);

    edgeA = edgeCenter - box.axis[axisIndex] * box.half[axisIndex];
    edgeB = edgeCenter + box.axis[axisIndex] * box.half[axisIndex];
}

inline void closestPointsOnSegments(const float3& p0, const float3& p1, const float3& q0, const float3& q1, float3& c0, float3& c1)
{
    float3 d1 = p1 - p0;
    float3 d2 = q1 - q0;
    float3 r = p0 - q0;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);

    float s = 0.0f;
    float t = 0.0f;

    if (a <= SAT_AXIS_EPSILON && e <= SAT_AXIS_EPSILON)
    {
        c0 = p0;
        c1 = q0;
        return;
    }

    if (a <= SAT_AXIS_EPSILON)
    {
        t = clamp(f / e, 0.0f, 1.0f);
    }
    else
    {
        float c = dot(d1, r);
        if (e <= SAT_AXIS_EPSILON)
        {
            s = clamp(-c / a, 0.0f, 1.0f);
        }
        else
        {
            float b = dot(d1, d2);
            float denom = a * e - b * b;

            if (fabsf(denom) > SAT_AXIS_EPSILON)
                s = clamp((b * f - c * e) / denom, 0.0f, 1.0f);

            t = (b * s + f) / e;

            if (t < 0.0f)
            {
                t = 0.0f;
                s = clamp(-c / a, 0.0f, 1.0f);
            }
            else if (t > 1.0f)
            {
                t = 1.0f;
                s = clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }

    c0 = p0 + d1 * s;
    c1 = q0 + d2 * t;
}

inline int buildFaceManifold(Rigid* bodyA, Rigid* bodyB, const OBB& boxA, const OBB& boxB, bool referenceIsA, int referenceAxis, const float3& normalAB, Manifold::Contact* contacts)
{
    const OBB& referenceBox = referenceIsA ? boxA : boxB;
    const OBB& incidentBox = referenceIsA ? boxB : boxA;
    float3 referenceOutward = referenceIsA ? normalAB : -normalAB;

    FaceFrame referenceFace{};
    buildFaceFrame(referenceBox, referenceAxis, referenceOutward, referenceFace);

    int incidentAxis = chooseIncidentFaceAxis(incidentBox, referenceFace.normal);

    float3 clip0[MAX_POLY_VERTS];
    float3 clip1[MAX_POLY_VERTS];
    buildIncidentFace(incidentBox, incidentAxis, referenceFace.normal, clip0);
    int count = 4;

    float3 n0 = referenceFace.u;
    float o0 = dot(n0, referenceFace.center) + referenceFace.extentU;
    count = clipPolygonAgainstPlane(clip0, count, n0, o0, clip1);
    if (!count)
        return 0;

    float3 n1 = -referenceFace.u;
    float o1 = dot(n1, referenceFace.center) + referenceFace.extentU;
    count = clipPolygonAgainstPlane(clip1, count, n1, o1, clip0);
    if (!count)
        return 0;

    float3 n2 = referenceFace.v;
    float o2 = dot(n2, referenceFace.center) + referenceFace.extentV;
    count = clipPolygonAgainstPlane(clip0, count, n2, o2, clip1);
    if (!count)
        return 0;

    float3 n3 = -referenceFace.v;
    float o3 = dot(n3, referenceFace.center) + referenceFace.extentV;
    count = clipPolygonAgainstPlane(clip1, count, n3, o3, clip0);
    if (!count)
        return 0;

    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    int featurePrefix = (referenceIsA ? AXIS_FACE_A : AXIS_FACE_B) << 24;
    featurePrefix |= (referenceAxis & 0xFF) << 16;
    featurePrefix |= (incidentAxis & 0xFF) << 8;

    for (int i = 0; i < count && contactCount < MAX_CONTACTS; ++i)
    {
        float3 pIncident = clip0[i];
        float distance = dot(pIncident - referenceFace.center, referenceFace.normal);
        if (distance > PLANE_EPSILON)
            continue;

        float3 pReference = pIncident - referenceFace.normal * distance;
        float3 xA = referenceIsA ? pReference : pIncident;
        float3 xB = referenceIsA ? pIncident : pReference;

        addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featurePrefix | (i & 0xFF));
    }

    if (!contactCount)
    {
        float3 xA = supportPoint(boxA, normalAB);
        float3 xB = supportPoint(boxB, -normalAB);
        addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featurePrefix);
    }

    return contactCount;
}

inline int buildEdgeContact(Rigid* bodyA, Rigid* bodyB, const OBB& boxA, const OBB& boxB, int axisA, int axisB, const float3& normalAB, Manifold::Contact* contacts)
{
    float3 a0;
    float3 a1;
    float3 b0;
    float3 b1;
    supportEdge(boxA, axisA, normalAB, a0, a1);
    supportEdge(boxB, axisB, -normalAB, b0, b1);

    float3 xA;
    float3 xB;
    closestPointsOnSegments(a0, a1, b0, b1, xA, xB);

    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    int featureKey = (AXIS_EDGE << 24) | ((axisA & 0xFF) << 8) | (axisB & 0xFF);
    addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featureKey);

    if (!contactCount)
    {
        xA = supportPoint(boxA, normalAB);
        xB = supportPoint(boxB, -normalAB);
        addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featureKey);
    }

    return contactCount;
}

inline float3 closestPointOnOBB(const OBB& box, const float3& point)
{
    float3 d = point - box.center;
    return box.center
        + box.axis[0] * clamp(dot(d, box.axis[0]), -box.half.x, box.half.x)
        + box.axis[1] * clamp(dot(d, box.axis[1]), -box.half.y, box.half.y)
        + box.axis[2] * clamp(dot(d, box.axis[2]), -box.half.z, box.half.z);
}

inline bool pointInsideOBB(const OBB& box, const float3& point, float3& local)
{
    float3 d = point - box.center;
    local = {dot(d, box.axis[0]), dot(d, box.axis[1]), dot(d, box.axis[2])};
    return fabsf(local.x) <= box.half.x
        && fabsf(local.y) <= box.half.y
        && fabsf(local.z) <= box.half.z;
}

inline float3 localToOBBWorld(const OBB& box, const float3& local)
{
    return box.center + box.axis[0] * local.x + box.axis[1] * local.y + box.axis[2] * local.z;
}

inline bool isRoundShape(const Rigid* body)
{
    return body->shape.type == RIGID_SHAPE_SPHERE || body->shape.type == RIGID_SHAPE_CAPSULE;
}

inline bool isCylinderShape(const Rigid* body)
{
    return body->shape.type == RIGID_SHAPE_CYLINDER;
}

inline void capsuleSegment(Rigid* body, float3& a, float3& b)
{
    if (body->shape.type == RIGID_SHAPE_CAPSULE)
    {
        float3 axis = rotate(body->positionAng, float3{0.0f, 0.0f, 1.0f});
        a = body->positionLin - axis * body->shape.halfLength;
        b = body->positionLin + axis * body->shape.halfLength;
    }
    else
    {
        a = body->positionLin;
        b = body->positionLin;
    }
}

inline void cylinderSegment(Rigid* body, float3& a, float3& b)
{
    float3 axis = rotate(body->positionAng, float3{0.0f, 0.0f, 1.0f});
    a = body->positionLin - axis * body->shape.halfLength;
    b = body->positionLin + axis * body->shape.halfLength;
}

inline float3 closestPointOnSegment(float3 a, float3 b, float3 p)
{
    float3 ab = b - a;
    float denom = lengthSq(ab);
    if (denom < SAT_AXIS_EPSILON)
        return a;
    float t = clamp(dot(p - a, ab) / denom, 0.0f, 1.0f);
    return a + ab * t;
}

inline int addRoundContact(Rigid* bodyA, Rigid* bodyB, float3 centerA, float radiusA, float3 centerB, float radiusB, int featureKey, Manifold::Contact* contacts, float3x3& basisOut)
{
    float3 delta = centerB - centerA;
    float radiusSum = radiusA + radiusB;
    float distSq = lengthSq(delta);
    if (distSq > radiusSum * radiusSum)
        return 0;

    float3 normalAB = distSq > SAT_AXIS_EPSILON ? delta / sqrtf(distSq) : float3{1.0f, 0.0f, 0.0f};
    float3 xA = centerA + normalAB * radiusA;
    float3 xB = centerB - normalAB * radiusB;

    basisOut = orthonormal(-normalAB);
    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featureKey);
    return contactCount;
}

inline bool sweptSphereBoxContact(const OBB& box, Rigid* sphere, Rigid* boxBody, float3& normalBoxToSphere, float3& xBox)
{
    float3 relativeVelocity = sphere->velocityLin - boxBody->velocityLin;
    float dt = sphere->solver ? sphere->solver->dt : 0.0f;
    if (dt <= 0.0f || lengthSq(relativeVelocity) < SAT_AXIS_EPSILON)
        return false;

    float3 current = sphere->positionLin;
    float3 previous = current - relativeVelocity * dt;
    float3 p0 = previous - box.center;
    float3 p1 = current - box.center;
    float3 local0 = {dot(p0, box.axis[0]), dot(p0, box.axis[1]), dot(p0, box.axis[2])};
    float3 local1 = {dot(p1, box.axis[0]), dot(p1, box.axis[1]), dot(p1, box.axis[2])};
    float3 delta = local1 - local0;
    float3 expandedHalf = box.half + float3{sphere->shape.radius, sphere->shape.radius, sphere->shape.radius};

    float tEnter = 0.0f;
    float tExit = 1.0f;
    int hitAxis = -1;
    float hitSign = 1.0f;

    for (int axis = 0; axis < 3; ++axis)
    {
        if (fabsf(delta[axis]) < SAT_AXIS_EPSILON)
        {
            if (local0[axis] < -expandedHalf[axis] || local0[axis] > expandedHalf[axis])
                return false;
            continue;
        }

        float invD = 1.0f / delta[axis];
        float t0 = (-expandedHalf[axis] - local0[axis]) * invD;
        float t1 = (expandedHalf[axis] - local0[axis]) * invD;
        float sign = -1.0f;
        if (t0 > t1)
        {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
            sign = 1.0f;
        }

        if (t0 > tEnter)
        {
            tEnter = t0;
            hitAxis = axis;
            hitSign = sign;
        }
        tExit = min(tExit, t1);
        if (tEnter > tExit)
            return false;
    }

    if (hitAxis < 0 || tEnter < 0.0f || tEnter > 1.0f)
        return false;

    float3 hitLocal = local0 + delta * tEnter;
    float3 surfaceLocal = hitLocal;
    surfaceLocal[hitAxis] = box.half[hitAxis] * hitSign;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis != hitAxis)
            surfaceLocal[axis] = clamp(surfaceLocal[axis], -box.half[axis], box.half[axis]);
    }

    normalBoxToSphere = box.axis[hitAxis] * hitSign;
    xBox = localToOBBWorld(box, surfaceLocal);
    return true;
}

// Which face of a thin static box a round body meets, as a sign along the
// thin axis. A box lying flat answers with its top whatever the body's
// position, so a body that has sunk past the middle is still pushed up and
// out. A wall has no top: its face is the one on the side the body was on a
// step ago, so a wall keeps bodies on both of its sides.
inline float thinStaticBoxSide(const OBB& box, int thinAxis, Rigid* roundBody, Rigid* boxBody, float3 roundCenter)
{
    float up = box.axis[thinAxis].z;
    if (fabsf(up) >= 0.5f)
        return up >= 0.0f ? 1.0f : -1.0f;
    float3 before = roundCenter - (roundBody->velocityLin - boxBody->velocityLin) * roundBody->solver->dt;
    return dot(before - box.center, box.axis[thinAxis]) >= 0.0f ? 1.0f : -1.0f;
}

// The flat top holds a round body only while its centre is over the plate.
// Once the centre is past an edge the general test takes over and the contact
// is with the edge, whose normal tilts outward, so the body rolls off as it
// would in the world. Treating the top as reaching a radius past the edge kept
// a sphere level until all of it had cleared the plate.
inline bool thinStaticBoxTopContact(const OBB& box, Rigid* sphere, Rigid* boxBody, float3& normalBoxToSphere, float3& xBox)
{
    if (boxBody->mass > 0.0f)
        return false;

    int thinAxis = 0;
    if (box.half.y < box.half[thinAxis])
        thinAxis = 1;
    if (box.half.z < box.half[thinAxis])
        thinAxis = 2;

    int axisA = (thinAxis + 1) % 3;
    int axisB = (thinAxis + 2) % 3;
    if (box.half[thinAxis] * 4.0f > min(box.half[axisA], box.half[axisB]))
        return false;

    float3 d = sphere->positionLin - box.center;
    float3 local = {dot(d, box.axis[0]), dot(d, box.axis[1]), dot(d, box.axis[2])};
    float sign = thinStaticBoxSide(box, thinAxis, sphere, boxBody, sphere->positionLin);
    float signedDistance = local[thinAxis] * sign - box.half[thinAxis];
    if (signedDistance > sphere->shape.radius)
        return false;

    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis == thinAxis)
            continue;
        if (local[axis] < -box.half[axis] || local[axis] > box.half[axis])
            return false;
    }

    local[thinAxis] = box.half[thinAxis] * sign;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis != thinAxis)
            local[axis] = clamp(local[axis], -box.half[axis], box.half[axis]);
    }

    normalBoxToSphere = box.axis[thinAxis] * sign;
    xBox = localToOBBWorld(box, local);
    return true;
}

inline bool thinStaticBoxTopContactRound(const OBB& box, Rigid* roundBody, Rigid* boxBody, float3& roundCenter, float3& normalBoxToRound, float3& xBox)
{
    if (boxBody->mass > 0.0f)
        return false;

    int thinAxis = 0;
    if (box.half.y < box.half[thinAxis])
        thinAxis = 1;
    if (box.half.z < box.half[thinAxis])
        thinAxis = 2;

    int axisA = (thinAxis + 1) % 3;
    int axisB = (thinAxis + 2) % 3;
    if (box.half[thinAxis] * 4.0f > min(box.half[axisA], box.half[axisB]))
        return false;

    float sign = thinStaticBoxSide(box, thinAxis, roundBody, boxBody, roundBody->positionLin);
    float3 normal = box.axis[thinAxis] * sign;

    float3 segA;
    float3 segB;
    capsuleSegment(roundBody, segA, segB);
    float signedA = dot(segA, normal);
    float signedB = dot(segB, normal);
    if (roundBody->shape.type == RIGID_SHAPE_CAPSULE && fabsf(signedA - signedB) < 1.0e-4f)
        roundCenter = closestPointOnSegment(segA, segB, roundBody->positionLin);
    else
        roundCenter = signedA <= signedB ? segA : segB;

    float3 d = roundCenter - box.center;
    float3 local = {dot(d, box.axis[0]), dot(d, box.axis[1]), dot(d, box.axis[2])};
    float signedDistance = local[thinAxis] * sign - box.half[thinAxis];
    if (signedDistance > roundBody->shape.radius)
        return false;

    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis == thinAxis)
            continue;
        if (local[axis] < -box.half[axis] || local[axis] > box.half[axis])
            return false;
    }

    local[thinAxis] = box.half[thinAxis] * sign;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis != thinAxis)
            local[axis] = clamp(local[axis], -box.half[axis], box.half[axis]);
    }

    normalBoxToRound = normal;
    xBox = localToOBBWorld(box, local);
    return true;
}

inline bool addThinStaticBoxTopRoundContact(const OBB& box, Rigid* roundBody, Rigid* boxBody, bool roundIsA, int thinAxis, float sign, const float3& normal, float3 roundCenter, int featureKey, Manifold::Contact* contacts, int& contactCount, float3* contactMidpoints)
{
    float3 d = roundCenter - box.center;
    float3 local = {dot(d, box.axis[0]), dot(d, box.axis[1]), dot(d, box.axis[2])};
    float signedDistance = local[thinAxis] * sign - box.half[thinAxis];
    if (signedDistance > roundBody->shape.radius)
        return false;

    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis == thinAxis)
            continue;
        if (local[axis] < -box.half[axis] || local[axis] > box.half[axis])
            return false;
    }

    local[thinAxis] = box.half[thinAxis] * sign;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (axis != thinAxis)
            local[axis] = clamp(local[axis], -box.half[axis], box.half[axis]);
    }

    float3 xRound = roundCenter - normal * roundBody->shape.radius;
    float3 xBox = localToOBBWorld(box, local);
    float3 xA = roundIsA ? xRound : xBox;
    float3 xB = roundIsA ? xBox : xRound;
    return addContact(roundIsA ? roundBody : boxBody, roundIsA ? boxBody : roundBody, contacts, contactCount, contactMidpoints, xA, xB, featureKey);
}

inline int collideThinStaticBoxTopRound(const OBB& box, Rigid* roundBody, Rigid* boxBody, bool roundIsA, Manifold::Contact* contacts, float3x3& basisOut)
{
    if (boxBody->mass > 0.0f)
        return -1;

    int thinAxis = 0;
    if (box.half.y < box.half[thinAxis])
        thinAxis = 1;
    if (box.half.z < box.half[thinAxis])
        thinAxis = 2;

    int axisA = (thinAxis + 1) % 3;
    int axisB = (thinAxis + 2) % 3;
    if (box.half[thinAxis] * 4.0f > min(box.half[axisA], box.half[axisB]))
        return -1;

    float sign = thinStaticBoxSide(box, thinAxis, roundBody, boxBody, roundBody->positionLin);
    float3 normal = box.axis[thinAxis] * sign;
    float3 normalAB = roundIsA ? -normal : normal;
    basisOut = orthonormal(-normalAB);

    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    if (roundBody->shape.type == RIGID_SHAPE_CAPSULE)
    {
        float3 segA;
        float3 segB;
        capsuleSegment(roundBody, segA, segB);
        addThinStaticBoxTopRoundContact(box, roundBody, boxBody, roundIsA, thinAxis, sign, normal, segA, 0x04000000, contacts, contactCount, contactMidpoints);
        addThinStaticBoxTopRoundContact(box, roundBody, boxBody, roundIsA, thinAxis, sign, normal, segB, 0x04000001, contacts, contactCount, contactMidpoints);
    }
    else
    {
        addThinStaticBoxTopRoundContact(box, roundBody, boxBody, roundIsA, thinAxis, sign, normal, roundBody->positionLin, 0x02000000, contacts, contactCount, contactMidpoints);
    }

    return contactCount > 0 ? contactCount : -1;
}

inline int collideRoundRound(Rigid* bodyA, Rigid* bodyB, Manifold::Contact* contacts, float3x3& basisOut)
{
    float3 a0, a1, b0, b1;
    capsuleSegment(bodyA, a0, a1);
    capsuleSegment(bodyB, b0, b1);
    float3 centerA;
    float3 centerB;
    closestPointsOnSegments(a0, a1, b0, b1, centerA, centerB);
    return addRoundContact(bodyA, bodyB, centerA, bodyA->shape.radius, centerB, bodyB->shape.radius, 0x03000000, contacts, basisOut);
}

inline int collideRoundBox(Rigid* roundBody, Rigid* boxBody, bool roundIsA, Manifold::Contact* contacts, float3x3& basisOut)
{
    OBB box = makeOBB(boxBody);
    int topContactCount = collideThinStaticBoxTopRound(box, roundBody, boxBody, roundIsA, contacts, basisOut);
    if (topContactCount >= 0)
        return topContactCount;

    float3 roundCenter = roundBody->positionLin;
    if (roundBody->shape.type == RIGID_SHAPE_CAPSULE)
    {
        float3 segA, segB;
        capsuleSegment(roundBody, segA, segB);
        float3 closestA = closestPointOnOBB(box, segA);
        float3 closestB = closestPointOnOBB(box, segB);
        roundCenter = lengthSq(segA - closestA) <= lengthSq(segB - closestB) ? segA : segB;
    }

    float roundRadius = roundBody->shape.radius;
    float3 closest = closestPointOnOBB(box, roundCenter);
    float3 boxToRound = roundCenter - closest;
    float distSq = lengthSq(boxToRound);

    float3 local;
    float3 topNormal;
    float3 topPoint;
    float3 topRoundCenter;
    if (thinStaticBoxTopContactRound(box, roundBody, boxBody, topRoundCenter, topNormal, topPoint))
    {
        roundCenter = topRoundCenter;
        boxToRound = topNormal;
        closest = topPoint;
        distSq = 1.0f;
    }
    else if (pointInsideOBB(box, roundCenter, local))
    {
        float3 sweptNormal;
        float3 sweptBoxPoint;
        if (roundBody->shape.type == RIGID_SHAPE_SPHERE && sweptSphereBoxContact(box, roundBody, boxBody, sweptNormal, sweptBoxPoint))
        {
            boxToRound = sweptNormal;
            closest = sweptBoxPoint;
            distSq = 1.0f;
        }
        else
        {
            int axis = 0;
            float sign = local.x >= 0.0f ? 1.0f : -1.0f;
            float bestDistance = box.half.x - fabsf(local.x);
            float3 relativeVelocity = roundBody->velocityLin - boxBody->velocityLin;

            if (boxBody->mass <= 0.0f)
            {
                axis = 0;
                if (box.half.y < box.half[axis])
                    axis = 1;
                if (box.half.z < box.half[axis])
                    axis = 2;
                sign = thinStaticBoxSide(box, axis, roundBody, boxBody, roundCenter);
            }
            else if (lengthSq(relativeVelocity) > SAT_AXIS_EPSILON)
            {
                float3 againstMotion = -relativeVelocity;
                float bestDot = -FLT_MAX;
                for (int candidateAxis = 0; candidateAxis < 3; ++candidateAxis)
                {
                    for (int candidateSignIndex = 0; candidateSignIndex < 2; ++candidateSignIndex)
                    {
                        float candidateSign = candidateSignIndex == 0 ? -1.0f : 1.0f;
                        float d = dot(box.axis[candidateAxis] * candidateSign, againstMotion);
                        if (d > bestDot)
                        {
                            bestDot = d;
                            axis = candidateAxis;
                            sign = candidateSign;
                        }
                    }
                }
            }
            else
            {

                float distanceY = box.half.y - fabsf(local.y);
                if (distanceY < bestDistance)
                {
                    axis = 1;
                    sign = local.y >= 0.0f ? 1.0f : -1.0f;
                    bestDistance = distanceY;
                }

                float distanceZ = box.half.z - fabsf(local.z);
                if (distanceZ < bestDistance)
                {
                    axis = 2;
                    sign = local.z >= 0.0f ? 1.0f : -1.0f;
                }
            }

            float3 surfaceLocal = local;
            surfaceLocal[axis] = box.half[axis] * sign;
            closest = localToOBBWorld(box, surfaceLocal);
            boxToRound = box.axis[axis] * sign;
            distSq = 1.0f;
        }
    }
    else if (distSq > roundRadius * roundRadius)
    {
        float3 sweptNormal;
        float3 sweptBoxPoint;
        if (roundBody->shape.type != RIGID_SHAPE_SPHERE || !sweptSphereBoxContact(box, roundBody, boxBody, sweptNormal, sweptBoxPoint))
            return 0;

        boxToRound = sweptNormal;
        closest = sweptBoxPoint;
        distSq = 1.0f;
    }

    float3 normalBoxToRound = distSq > SAT_AXIS_EPSILON ? boxToRound / sqrtf(distSq) : float3{0.0f, 0.0f, 1.0f};
    float3 normalAB = roundIsA ? -normalBoxToRound : normalBoxToRound;
    float3 xRound = roundCenter - normalBoxToRound * roundRadius;
    float3 xBox = closest;
    float3 xA = roundIsA ? xRound : xBox;
    float3 xB = roundIsA ? xBox : xRound;

    basisOut = orthonormal(-normalAB);
    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    int featureKey = roundBody->shape.type == RIGID_SHAPE_CAPSULE ? 0x04000000 : 0x02000000;
    addContact(roundIsA ? roundBody : boxBody, roundIsA ? boxBody : roundBody, contacts, contactCount, contactMidpoints, xA, xB, featureKey);
    return contactCount;
}

inline int collideBoxes(Rigid* bodyA, Rigid* bodyB, Manifold::Contact* contacts, float3x3& basisOut)
{
    OBB boxA = makeOBB(bodyA);
    OBB boxB = makeOBB(bodyB);
    float3 delta = boxB.center - boxA.center;

    SatAxis bestFace{};
    bestFace.separation = -FLT_MAX;
    bestFace.valid = false;

    SatAxis bestEdge{};
    bestEdge.separation = -FLT_MAX;
    bestEdge.valid = false;

    const float faceBias = 5.0e-4f;

    for (int i = 0; i < 3; ++i)
    {
        if (!testAxis(boxA, boxB, delta, boxA.axis[i], AXIS_FACE_A, i, -1, faceBias, bestFace))
            return 0;
    }

    for (int i = 0; i < 3; ++i)
    {
        if (!testAxis(boxA, boxB, delta, boxB.axis[i], AXIS_FACE_B, -1, i, faceBias, bestFace))
            return 0;
    }

    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            float3 axis = cross(boxA.axis[i], boxB.axis[j]);
            if (!testAxis(boxA, boxB, delta, axis, AXIS_EDGE, i, j, 0.0f, bestEdge))
                return 0;
        }
    }

    if (!bestFace.valid)
        return 0;

    SatAxis best = bestFace;
    if (bestEdge.valid)
    {
        const float edgeRelTol = 0.95f;
        const float edgeAbsTol = 0.01f;
        if (edgeRelTol * bestEdge.separation > bestFace.separation + edgeAbsTol)
            best = bestEdge;
    }

    basisOut = orthonormal(-best.normalAB);

    if (best.type == AXIS_EDGE)
        return buildEdgeContact(bodyA, bodyB, boxA, boxB, best.indexA, best.indexB, best.normalAB, contacts);

    if (best.type == AXIS_FACE_A)
        return buildFaceManifold(bodyA, bodyB, boxA, boxB, true, best.indexA, best.normalAB, contacts);

    return buildFaceManifold(bodyA, bodyB, boxA, boxB, false, best.indexB, best.normalAB, contacts);
}

// ---------------------------------------------------------------------------
// Cylinders
//
// A cylinder meets a box or another cylinder through its real surface: two
// flat caps, a curved side and the two rims between them. The contact
// direction is the one of least overlap among the directions that can
// separate the pair, found from each shape's extent along a direction, and
// the contact points come from the surface features that face each other
// along it.

struct CylinderShape
{
    float3 center;
    float3 axis;
    quat rotation;
    float radius;
    float halfLength;
};

inline CylinderShape makeCylinderShape(const Rigid* body)
{
    CylinderShape cylinder{};
    cylinder.center = body->positionLin;
    cylinder.rotation = body->positionAng;
    cylinder.axis = rotate(body->positionAng, float3{0.0f, 0.0f, 1.0f});
    cylinder.radius = body->shape.radius;
    cylinder.halfLength = body->shape.halfLength;
    return cylinder;
}

// A box or a cylinder, whichever pointer is set.
struct Convex
{
    const OBB* box;
    const CylinderShape* cylinder;
    float3 center;
};

inline Convex makeConvex(const OBB* box, const CylinderShape* cylinder)
{
    Convex shape{};
    shape.box = box;
    shape.cylinder = cylinder;
    shape.center = cylinder ? cylinder->center : box->center;
    return shape;
}

// Half the shape's width along a unit direction.
inline float convexExtent(const Convex& shape, const float3& n)
{
    if (shape.cylinder)
    {
        float along = dot(n, shape.cylinder->axis);
        return fabsf(along) * shape.cylinder->halfLength + shape.cylinder->radius * sqrtf(max(0.0f, 1.0f - along * along));
    }
    return shape.box->half.x * absDot(n, shape.box->axis[0])
        + shape.box->half.y * absDot(n, shape.box->axis[1])
        + shape.box->half.z * absDot(n, shape.box->axis[2]);
}

inline float3 convexSupport(const Convex& shape, const float3& n)
{
    if (shape.cylinder)
    {
        const CylinderShape& c = *shape.cylinder;
        float along = dot(n, c.axis);
        float3 radial = n - c.axis * along;
        float radialLenSq = lengthSq(radial);
        float3 p = c.center + c.axis * (along >= 0.0f ? c.halfLength : -c.halfLength);
        if (radialLenSq > SAT_AXIS_EPSILON)
            p = p + radial * (c.radius / sqrtf(radialLenSq));
        return p;
    }
    return supportPoint(*shape.box, n);
}

inline float3 closestPointOnCylinder(const CylinderShape& c, const float3& p)
{
    float3 d = p - c.center;
    float t = dot(d, c.axis);
    float3 radial = d - c.axis * t;
    float radialLen = length(radial);
    float scale = radialLen > c.radius ? c.radius / radialLen : 1.0f;
    return c.center + c.axis * clamp(t, -c.halfLength, c.halfLength) + radial * scale;
}

inline float3 closestPointOnConvex(const Convex& shape, const float3& p)
{
    return shape.cylinder ? closestPointOnCylinder(*shape.cylinder, p) : closestPointOnOBB(*shape.box, p);
}

// Gap between the shapes along n, negative when they overlap along it.
inline float convexSeparation(const Convex& a, const Convex& b, const float3& delta, const float3& n)
{
    return dot(n, delta) - convexExtent(a, n) - convexExtent(b, n);
}

struct ConvexAxis
{
    float3 n;
    float separation;
    bool valid;
    bool faceOfA;
    int faceIndex;
};

// Offers a direction. False means it separates the shapes.
inline bool offerAxis(const Convex& a, const Convex& b, const float3& delta, float3 axis, bool faceOfA, int faceIndex, float bias, ConvexAxis& best)
{
    float lenSq = lengthSq(axis);
    if (lenSq < SAT_AXIS_EPSILON)
        return true;
    float3 n = axis / sqrtf(lenSq);
    if (dot(n, delta) < 0.0f)
        n = -n;
    float separation = convexSeparation(a, b, delta, n);
    if (separation > 0.0f)
        return false;
    if (!best.valid || separation > best.separation + bias)
    {
        best.valid = true;
        best.n = n;
        best.separation = separation;
        best.faceOfA = faceOfA;
        best.faceIndex = faceIndex;
    }
    return true;
}

// Climbs to the nearby direction of least overlap. Flat-on-flat and
// side-on-flat directions are already peaks and stay put; a rim against an
// edge or a corner has no closed form and is found here.
inline void refineAxis(const Convex& a, const Convex& b, const float3& delta, float3& n, float& separation)
{
    float step = 0.1f;
    for (int iteration = 0; iteration < 14 && step > 5.0e-4f; ++iteration)
    {
        float3x3 frame = orthonormal(n);
        float3 bestN = n;
        float bestSeparation = separation;
        for (int i = 0; i < 4; ++i)
        {
            float3 tangent = frame[1 + (i >> 1)] * ((i & 1) ? -step : step);
            float3 candidate = normalize(n + tangent);
            float s = convexSeparation(a, b, delta, candidate);
            if (s > bestSeparation + 1.0e-7f)
            {
                bestSeparation = s;
                bestN = candidate;
            }
        }
        if (bestSeparation > separation)
        {
            n = bestN;
            separation = bestSeparation;
        }
        else
        {
            step *= 0.5f;
        }
    }
}

// A flat face that other features are clipped against: a box face, or a
// cylinder cap bounded by the eight-sided outline around its circle.
struct PlanarFace
{
    float3 center;
    float3 normal;
    float3 planeNormal[8];
    float planeOffset[8];
    int planeCount;
    int id;
};

inline PlanarFace boxPlanarFace(const OBB& box, int axisIndex, const float3& outward)
{
    FaceFrame frame{};
    buildFaceFrame(box, axisIndex, outward, frame);
    PlanarFace face{};
    face.center = frame.center;
    face.normal = frame.normal;
    face.planeCount = 4;
    face.planeNormal[0] = frame.u;
    face.planeNormal[1] = -frame.u;
    face.planeNormal[2] = frame.v;
    face.planeNormal[3] = -frame.v;
    face.planeOffset[0] = dot(frame.u, frame.center) + frame.extentU;
    face.planeOffset[1] = -dot(frame.u, frame.center) + frame.extentU;
    face.planeOffset[2] = dot(frame.v, frame.center) + frame.extentV;
    face.planeOffset[3] = -dot(frame.v, frame.center) + frame.extentV;
    face.id = axisIndex;
    return face;
}

inline PlanarFace capPlanarFace(const CylinderShape& c, const float3& outward)
{
    float sign = dot(outward, c.axis) >= 0.0f ? 1.0f : -1.0f;
    PlanarFace face{};
    face.normal = c.axis * sign;
    face.center = c.center + face.normal * c.halfLength;
    float3x3 frame = orthonormal(face.normal);
    face.planeCount = 8;
    for (int i = 0; i < 8; ++i)
    {
        float angle = (float)i * 0.78539816f;
        float3 d = frame[1] * cosf(angle) + frame[2] * sinf(angle);
        face.planeNormal[i] = d;
        face.planeOffset[i] = dot(d, face.center) + c.radius;
    }
    face.id = 3;
    return face;
}

inline PlanarFace convexPlanarFace(const Convex& shape, int faceIndex, const float3& outward)
{
    return shape.cylinder ? capPlanarFace(*shape.cylinder, outward) : boxPlanarFace(*shape.box, faceIndex, outward);
}

// Feature ids of a cylinder facing a flat face.
constexpr int CYLINDER_FEATURE_CAP_FLAT = 4;   // cap lying flat: four rim points fixed on the body
constexpr int CYLINDER_FEATURE_CAP_TILTED = 5; // cap on its rim: the lowest rim point first
constexpr int CYLINDER_FEATURE_SIDE = 6;       // the line along the side

// The part of a shape that faces a flat face with the given centre and
// outward normal.
inline int incidentFeature(const Convex& shape, const float3& referenceCenter, const float3& referenceNormal, float3 outVerts[4], int& id)
{
    if (!shape.cylinder)
    {
        id = chooseIncidentFaceAxis(*shape.box, referenceNormal);
        buildIncidentFace(*shape.box, id, referenceNormal, outVerts);
        return 4;
    }

    const CylinderShape& c = *shape.cylinder;
    float3 toward = -referenceNormal;
    float along = dot(c.axis, toward);
    float3 radial = toward - c.axis * along;
    float radialLen = length(radial);

    if (fabsf(along) >= 0.7071f)
    {
        float3 capCenter = c.center + c.axis * (along >= 0.0f ? c.halfLength : -c.halfLength);
        // The cap lies flat while its highest rim point still touches the
        // face. Its lowest point is then no better known than the tilt,
        // which at rest is noise, so the four points stay fixed on the body.
        float3 e0;
        bool flat = radialLen < 1.0e-4f;
        if (!flat)
        {
            float3 highest = capCenter - radial * (c.radius / radialLen);
            flat = dot(highest - referenceCenter, referenceNormal) <= 0.0f;
        }
        if (flat)
        {
            e0 = rotate(c.rotation, float3{1.0f, 0.0f, 0.0f});
            id = CYLINDER_FEATURE_CAP_FLAT;
        }
        else
        {
            e0 = radial / radialLen;
            id = CYLINDER_FEATURE_CAP_TILTED;
        }
        float3 e1 = cross(c.axis, e0);
        outVerts[0] = capCenter + e0 * c.radius;
        outVerts[1] = capCenter + e1 * c.radius;
        outVerts[2] = capCenter - e0 * c.radius;
        outVerts[3] = capCenter - e1 * c.radius;
        return 4;
    }

    float3 e0 = radialLen > 1.0e-6f ? radial / radialLen : orthonormal(c.axis)[1];
    outVerts[0] = c.center - c.axis * c.halfLength + e0 * c.radius;
    outVerts[1] = c.center + c.axis * c.halfLength + e0 * c.radius;
    id = CYLINDER_FEATURE_SIDE;
    return 2;
}

// Contacts between a flat face of one shape and whatever part of the other
// faces it. Returns the number of contacts added.
inline int buildPlanarManifold(Rigid* bodyA, Rigid* bodyB, const Convex& a, const Convex& b, bool referenceIsA, const PlanarFace& face, Manifold::Contact* contacts)
{
    const Convex& incident = referenceIsA ? b : a;

    float3 clip0[MAX_POLY_VERTS];
    float3 clip1[MAX_POLY_VERTS];
    int incidentId = 0;
    int count = incidentFeature(incident, face.center, face.normal, clip0, incidentId);

    float3* in = clip0;
    float3* out = clip1;
    for (int i = 0; i < face.planeCount; ++i)
    {
        count = clipPolygonAgainstPlane(in, count, face.planeNormal[i], face.planeOffset[i], out);
        if (!count)
            return 0;
        float3* swap = in;
        in = out;
        out = swap;
    }

    int featurePrefix = (referenceIsA ? 0x08 : 0x09) << 24;
    featurePrefix |= (face.id & 0x7F) << 16;
    featurePrefix |= (incidentId & 0xFF) << 8;
    if (incident.cylinder && incidentId != CYLINDER_FEATURE_CAP_FLAT)
        featurePrefix |= MANIFOLD_FEATURE_ROLLING;

    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    for (int i = 0; i < count && contactCount < MAX_CONTACTS; ++i)
    {
        float3 pIncident = in[i];
        float distance = dot(pIncident - face.center, face.normal);
        if (distance > PLANE_EPSILON)
            continue;

        float3 pReference = pIncident - face.normal * distance;
        float3 xA = referenceIsA ? pReference : pIncident;
        float3 xB = referenceIsA ? pIncident : pReference;
        addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featurePrefix | (i & 0xFF));
    }
    return contactCount;
}

// The edge, side line or single point of a shape that lies furthest along a
// direction. A single point comes back as a segment of no length.
inline void supportSegment(const Convex& shape, const float3& dir, float3& p0, float3& p1)
{
    const float flat = 0.02f;
    if (shape.cylinder)
    {
        const CylinderShape& c = *shape.cylinder;
        float along = dot(dir, c.axis);
        float3 radial = dir - c.axis * along;
        float radialLen = length(radial);
        if (fabsf(along) < flat && radialLen > 1.0e-6f)
        {
            float3 e = radial * (c.radius / radialLen);
            p0 = c.center - c.axis * c.halfLength + e;
            p1 = c.center + c.axis * c.halfLength + e;
            return;
        }
        p0 = convexSupport(shape, dir);
        p1 = p0;
        return;
    }

    const OBB& box = *shape.box;
    float3 point = box.center;
    int freeAxis = -1;
    for (int i = 0; i < 3; ++i)
    {
        float d = dot(dir, box.axis[i]);
        if (fabsf(d) < flat)
        {
            if (freeAxis < 0)
                freeAxis = i;
        }
        else
        {
            point = point + box.axis[i] * (d >= 0.0f ? box.half[i] : -box.half[i]);
        }
    }
    if (freeAxis < 0)
    {
        p0 = point;
        p1 = point;
        return;
    }
    p0 = point - box.axis[freeAxis] * box.half[freeAxis];
    p1 = point + box.axis[freeAxis] * box.half[freeAxis];
}

// One contact where an edge, a rim or a side meets another, or two along
// the shared length when two straight features lie side by side.
inline int buildEdgeManifold(Rigid* bodyA, Rigid* bodyB, const Convex& a, const Convex& b, const float3& normalAB, float separation, Manifold::Contact* contacts)
{
    float3 a0, a1, b0, b1;
    supportSegment(a, normalAB, a0, a1);
    supportSegment(b, -normalAB, b0, b1);

    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    int featureKey = 0x0A000000 | MANIFOLD_FEATURE_ROLLING;

    float3 dA = a1 - a0;
    float3 dB = b1 - b0;
    float lenA = length(dA);
    float lenB = length(dB);
    if (lenA > 1.0e-4f && lenB > 1.0e-4f)
    {
        float3 uA = dA / lenA;
        float3 uB = dB / lenB;
        if (lengthSq(cross(uA, uB)) < 1.0e-3f)
        {
            float t0 = dot(b0 - a0, uA);
            float t1 = dot(b1 - a0, uA);
            float lo = max(0.0f, min(t0, t1));
            float hi = min(lenA, max(t0, t1));
            if (hi > lo)
            {
                float3 offset = normalAB * separation;
                addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, a0 + uA * lo, a0 + uA * lo + offset, featureKey | 0x100);
                addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, a0 + uA * hi, a0 + uA * hi + offset, featureKey | 0x101);
                return contactCount;
            }
        }
    }

    float3 xA, xB;
    closestPointsOnSegments(a0, a1, b0, b1, xA, xB);
    // Both points sit on their shape's furthest plane along the normal; keep
    // the pair in line along it so the contact carries no sideways offset.
    float3 mid = (xA + xB) * 0.5f;
    xA = mid - normalAB * (separation * 0.5f);
    xB = mid + normalAB * (separation * 0.5f);
    addContact(bodyA, bodyB, contacts, contactCount, contactMidpoints, xA, xB, featureKey);
    return contactCount;
}

// Point of `other` nearest to the cylinder's axis, and the axis point
// nearest to it.
inline void nearestToCylinderAxis(const CylinderShape& c, const Convex& other, float3& onAxis, float3& onOther)
{
    float3 a = c.center - c.axis * c.halfLength;
    float3 b = c.center + c.axis * c.halfLength;
    onAxis = closestPointOnSegment(a, b, other.center);
    for (int i = 0; i < 3; ++i)
    {
        onOther = closestPointOnConvex(other, onAxis);
        onAxis = closestPointOnSegment(a, b, onOther);
    }
}

inline int collideConvexPair(Rigid* bodyA, Rigid* bodyB, const Convex& a, const Convex& b, Manifold::Contact* contacts, float3x3& basisOut)
{
    float3 delta = b.center - a.center;

    // Flat faces: three per box, the caps of a cylinder. An earlier face
    // keeps the contact unless a later one is clearly better, so a pair at
    // rest does not swap its reference face from step to step.
    const float faceBias = 5.0e-4f;
    ConvexAxis bestFace{};
    int faceCountA = a.cylinder ? 1 : 3;
    int faceCountB = b.cylinder ? 1 : 3;
    for (int pass = 0; pass < 2; ++pass)
    {
        // Box faces before cylinder caps.
        for (int i = 0; i < faceCountA; ++i)
        {
            if ((a.cylinder != 0) != (pass == 1))
                continue;
            float3 axis = a.cylinder ? a.cylinder->axis : a.box->axis[i];
            if (!offerAxis(a, b, delta, axis, true, i, faceBias, bestFace))
                return 0;
        }
        for (int i = 0; i < faceCountB; ++i)
        {
            if ((b.cylinder != 0) != (pass == 1))
                continue;
            float3 axis = b.cylinder ? b.cylinder->axis : b.box->axis[i];
            if (!offerAxis(a, b, delta, axis, false, i, faceBias, bestFace))
                return 0;
        }
    }
    if (!bestFace.valid)
        return 0;

    // Edges, rims and sides.
    ConvexAxis bestEdge{};
    for (int i = 0; i < faceCountA; ++i)
    {
        float3 axisA = a.cylinder ? a.cylinder->axis : a.box->axis[i];
        for (int j = 0; j < faceCountB; ++j)
        {
            float3 axisB = b.cylinder ? b.cylinder->axis : b.box->axis[j];
            if (!offerAxis(a, b, delta, cross(axisA, axisB), false, -1, 0.0f, bestEdge))
                return 0;
        }
    }
    for (int side = 0; side < 2; ++side)
    {
        const Convex& shape = side == 0 ? a : b;
        const Convex& other = side == 0 ? b : a;
        if (!shape.cylinder)
            continue;
        float3 onAxis, onOther;
        nearestToCylinderAxis(*shape.cylinder, other, onAxis, onOther);
        float3 toOther = onOther - onAxis;
        if (!offerAxis(a, b, delta, toOther, false, -1, 0.0f, bestEdge))
            return 0;
        // The same direction with its along-axis part removed: side by side.
        float3 radial = toOther - shape.cylinder->axis * dot(toOther, shape.cylinder->axis);
        if (!offerAxis(a, b, delta, radial, false, -1, 0.0f, bestEdge))
            return 0;
    }

    ConvexAxis refined = bestEdge.valid && bestEdge.separation > bestFace.separation ? bestEdge : bestFace;
    refineAxis(a, b, delta, refined.n, refined.separation);
    if (refined.separation > 0.0f)
        return 0;

    const float edgeRelTol = 0.95f;
    const float edgeAbsTol = 0.01f;
    if (edgeRelTol * refined.separation > bestFace.separation + edgeAbsTol)
    {
        basisOut = orthonormal(-refined.n);
        return buildEdgeManifold(bodyA, bodyB, a, b, refined.n, refined.separation, contacts);
    }

    basisOut = orthonormal(-bestFace.n);
    const Convex& reference = bestFace.faceOfA ? a : b;
    PlanarFace face = convexPlanarFace(reference, bestFace.faceIndex, bestFace.faceOfA ? bestFace.n : -bestFace.n);
    int contactCount = buildPlanarManifold(bodyA, bodyB, a, b, bestFace.faceOfA, face, contacts);
    if (contactCount > 0)
        return contactCount;
    // Nothing of the other shape lies over the face: the pair meets at an
    // edge or a rim after all, along the refined direction and by no more
    // than its overlap.
    basisOut = orthonormal(-refined.n);
    return buildEdgeManifold(bodyA, bodyB, a, b, refined.n, refined.separation, contacts);
}

inline bool thinStaticBoxTopFrame(const OBB& box, Rigid* roundBody, Rigid* boxBody, int& thinAxis, float& topSign, float3& normal)
{
    if (boxBody->mass > 0.0f)
        return false;

    thinAxis = 0;
    if (box.half.y < box.half[thinAxis])
        thinAxis = 1;
    if (box.half.z < box.half[thinAxis])
        thinAxis = 2;

    int axisA = (thinAxis + 1) % 3;
    int axisB = (thinAxis + 2) % 3;
    if (box.half[thinAxis] * 4.0f > min(box.half[axisA], box.half[axisB]))
        return false;

    topSign = thinStaticBoxSide(box, thinAxis, roundBody, boxBody, roundBody->positionLin);
    normal = box.axis[thinAxis] * topSign;
    return true;
}

// A thin static box (a floor, a belt, a rail) holds a cylinder on one face
// however deep the cylinder has sunk, so a fast one cannot pass through.
// Returns -1 when that face is not touched and the general test should run.
inline int collideThinStaticBoxTopCylinder(const OBB& box, const CylinderShape& shape, Rigid* cylinder, Rigid* boxBody, bool cylinderIsA, Manifold::Contact* contacts, float3x3& basisOut)
{
    int thinAxis = 0;
    float topSign = 1.0f;
    float3 normal;
    if (!thinStaticBoxTopFrame(box, cylinder, boxBody, thinAxis, topSign, normal))
        return -1;

    Convex cylinderConvex = makeConvex(0, &shape);
    Convex boxConvex = makeConvex(&box, 0);
    PlanarFace face = boxPlanarFace(box, thinAxis, normal);
    if (dot(shape.center - face.center, normal) - convexExtent(cylinderConvex, normal) > 0.0f)
        return -1;

    float3 normalAB = cylinderIsA ? -normal : normal;
    float3x3 basis = orthonormal(-normalAB);
    int contactCount = cylinderIsA
        ? buildPlanarManifold(cylinder, boxBody, cylinderConvex, boxConvex, false, face, contacts)
        : buildPlanarManifold(boxBody, cylinder, boxConvex, cylinderConvex, true, face, contacts);
    if (contactCount <= 0)
        return -1;
    basisOut = basis;
    return contactCount;
}

inline int collideCylinderBox(Rigid* cylinder, Rigid* boxBody, bool cylinderIsA, Manifold::Contact* contacts, float3x3& basisOut)
{
    OBB box = makeOBB(boxBody);
    CylinderShape shape = makeCylinderShape(cylinder);
    int topContactCount = collideThinStaticBoxTopCylinder(box, shape, cylinder, boxBody, cylinderIsA, contacts, basisOut);
    if (topContactCount >= 0)
        return topContactCount;

    Convex cylinderConvex = makeConvex(0, &shape);
    Convex boxConvex = makeConvex(&box, 0);
    if (cylinderIsA)
        return collideConvexPair(cylinder, boxBody, cylinderConvex, boxConvex, contacts, basisOut);
    return collideConvexPair(boxBody, cylinder, boxConvex, cylinderConvex, contacts, basisOut);
}

// A sphere, or the nearest part of a capsule, against the cylinder's real
// surface: flat on a cap, round on the side, and a point on a rim.
inline int collideCylinderRound(Rigid* cylinder, Rigid* roundBody, bool cylinderIsA, Manifold::Contact* contacts, float3x3& basisOut)
{
    CylinderShape shape = makeCylinderShape(cylinder);
    float3 cylA, cylB;
    cylinderSegment(cylinder, cylA, cylB);
    float3 roundA, roundB;
    capsuleSegment(roundBody, roundA, roundB);
    float3 onAxis;
    float3 roundCenter;
    closestPointsOnSegments(cylA, cylB, roundA, roundB, onAxis, roundCenter);

    float roundRadius = roundBody->shape.radius;
    float3 d = roundCenter - shape.center;
    float t = dot(d, shape.axis);
    float3 radial = d - shape.axis * t;
    float radialLen = length(radial);

    float3 normal; // from the cylinder to the round body
    float3 xCylinder;
    bool insideSide = radialLen <= shape.radius;
    bool insideCaps = fabsf(t) <= shape.halfLength;
    if (insideSide && insideCaps)
    {
        float3 radialDir = radialLen > 1.0e-6f ? radial / radialLen : orthonormal(shape.axis)[1];
        if (shape.radius - radialLen < shape.halfLength - fabsf(t))
        {
            normal = radialDir;
            xCylinder = shape.center + shape.axis * t + radialDir * shape.radius;
        }
        else
        {
            normal = shape.axis * (t >= 0.0f ? 1.0f : -1.0f);
            xCylinder = shape.center + radial + normal * shape.halfLength;
        }
    }
    else
    {
        xCylinder = closestPointOnCylinder(shape, roundCenter);
        float3 gap = roundCenter - xCylinder;
        float distSq = lengthSq(gap);
        if (distSq > roundRadius * roundRadius)
            return 0;
        if (distSq <= SAT_AXIS_EPSILON)
            return 0;
        normal = gap / sqrtf(distSq);
    }

    float3 xRound = roundCenter - normal * roundRadius;
    float3 normalAB = cylinderIsA ? normal : -normal;
    basisOut = orthonormal(-normalAB);
    int contactCount = 0;
    float3 contactMidpoints[MAX_CONTACTS];
    if (cylinderIsA)
        addContact(cylinder, roundBody, contacts, contactCount, contactMidpoints, xCylinder, xRound, 0x07000000 | MANIFOLD_FEATURE_ROLLING);
    else
        addContact(roundBody, cylinder, contacts, contactCount, contactMidpoints, xRound, xCylinder, 0x07000000 | MANIFOLD_FEATURE_ROLLING);
    return contactCount;
}

inline int collideCylinders(Rigid* bodyA, Rigid* bodyB, Manifold::Contact* contacts, float3x3& basisOut)
{
    CylinderShape shapeA = makeCylinderShape(bodyA);
    CylinderShape shapeB = makeCylinderShape(bodyB);
    return collideConvexPair(bodyA, bodyB, makeConvex(0, &shapeA), makeConvex(0, &shapeB), contacts, basisOut);
}

} // namespace

int Manifold::collide(Rigid* bodyA, Rigid* bodyB, Contact* contacts, float3x3& basisOut)
{
    if (isCylinderShape(bodyA) && isCylinderShape(bodyB))
        return collideCylinders(bodyA, bodyB, contacts, basisOut);

    if (isCylinderShape(bodyA) && isRoundShape(bodyB))
        return collideCylinderRound(bodyA, bodyB, true, contacts, basisOut);

    if (isRoundShape(bodyA) && isCylinderShape(bodyB))
        return collideCylinderRound(bodyB, bodyA, false, contacts, basisOut);

    if (isCylinderShape(bodyA) && bodyB->shape.type == RIGID_SHAPE_BOX)
        return collideCylinderBox(bodyA, bodyB, true, contacts, basisOut);

    if (bodyA->shape.type == RIGID_SHAPE_BOX && isCylinderShape(bodyB))
        return collideCylinderBox(bodyB, bodyA, false, contacts, basisOut);

    if (isRoundShape(bodyA) && isRoundShape(bodyB))
        return collideRoundRound(bodyA, bodyB, contacts, basisOut);

    if (isRoundShape(bodyA) && bodyB->shape.type == RIGID_SHAPE_BOX)
        return collideRoundBox(bodyA, bodyB, true, contacts, basisOut);

    if (bodyA->shape.type == RIGID_SHAPE_BOX && isRoundShape(bodyB))
        return collideRoundBox(bodyB, bodyA, false, contacts, basisOut);

    return collideBoxes(bodyA, bodyB, contacts, basisOut);
}
