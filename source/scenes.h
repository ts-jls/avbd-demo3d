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

#pragma once

#include "maths.h"
#include "mesh_lattice.h"
#include "solver.h"

static void sceneEmpty(Solver *solver)
{
    solver->clear();
}

static void sceneGround(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0}, {0, 0, 0});
    new Rigid(solver, {1, 1, 1}, 1.0f, 0.5f, {0, 0, 4});
}

static void sceneDynamicFriction(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0}, {0, 0, 0});
    for (int x = 0; x <= 10; x++)
        new Rigid(solver, {1, 1, 0.5f}, 1.0f, 5.0f - (x / 10.0f * 5.0f), {0, -30.0f + x * 2.0f, 0.75f}, {10.0f, 0, 0});
}

static void sceneStaticFriction(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float angle = rad(30.0f);
    Rigid *ramp = new Rigid(solver, {40, 24, 1}, 0.0f, 1.0f, {0, 0, 3});
    ramp->positionAng = {0, sinf(angle * 0.5f), 0, cosf(angle * 0.5f)};

    float3 rampTangent = normalize(rotate(ramp->positionAng, float3{1, 0, 0}));
    float3 rampNormal = normalize(rotate(ramp->positionAng, float3{0, 0, 1}));

    for (int i = 0; i <= 10; i++)
    {
        float friction = i / 10.0f * 0.25f + 0.25f;
        float y = -10.0f + i * 2.0f;
        float3 pos = ramp->positionLin + rampTangent * -12.0f + float3{0, y, 0} + rampNormal * 1.05f;
        new Rigid(solver, {1, 1, 1}, 1.0f, friction, pos);
    }
}

// A flat ramp hinged along its low edge. The viewer's "Ramp" slider (bridge
// command "rampAngle", degrees) lifts the far edge. The ramp has friction 1,
// so each box's pair coefficient with it is sqrt(box friction) and the box
// should start to slide when tan(angle) passes that coefficient.
static const int FRICTION_TILT_BOX_COUNT = 5;
static const float frictionTiltPairFriction[FRICTION_TILT_BOX_COUNT] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f};

static void sceneFrictionTiltRamp(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {200, 200, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float3 rampSize = {24.0f, 14.0f, 0.5f};
    const float halfLength = rampSize.x * 0.5f;
    const float halfWidth = rampSize.y * 0.5f;
    const float3 pivot = {-halfLength, 0.0f, 2.0f};
    Rigid *ramp = new Rigid(solver, rampSize, 1.0f, 1.0f, pivot + float3{halfLength, 0, 0});

    new Joint(solver, 0, ramp, pivot + float3{0, -halfWidth, 0}, {-halfLength, -halfWidth, 0});
    new Joint(solver, 0, ramp, pivot + float3{0, halfWidth, 0}, {-halfLength, halfWidth, 0});
    solver->tilt.lift = new Joint(solver, 0, ramp, pivot + float3{rampSize.x, 0, 0}, {halfLength, 0, 0});
    solver->tilt.pivot = pivot;
    solver->tilt.radius = rampSize.x;
    solver->tilt.maxAngle = rad(60.0f);
    solver->tilt.rate = rad(8.0f);
    solver->tilt.accel = rad(4.0f);

    const float3 boxSize = {1.5f, 1.5f, 0.5f};
    for (int i = 0; i < FRICTION_TILT_BOX_COUNT; i++)
    {
        float mu = frictionTiltPairFriction[i];
        float y = (i - (FRICTION_TILT_BOX_COUNT - 1) * 0.5f) * 2.5f;
        float3 pos = ramp->positionLin + float3{halfLength - 3.0f, y, (rampSize.z + boxSize.z) * 0.5f};
        new Rigid(solver, boxSize, 1.0f, mu * mu, pos);
    }
}

// ---- Moving surfaces: a conveyor belt and a vibrating pan ----------------

static const float MOVING_SURFACE_OBJECT_FRICTION = 0.5f;
static const float MOVING_SURFACE_DEFAULT_MU = 0.6f;

// A block of small mixed objects: cubes, flat rectangles, upright cylinders
// and spheres, nudged off the grid so they do not stack in neat columns.
// Layers sit close together: a pile dropped from a height lands hard enough
// to squeeze a light object out sideways at speed.
static void addMixedPile(Solver *solver, float3 corner, int nx, int ny, int nz, float spacing, float layerSpacing)
{
    for (int iz = 0; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++)
            {
                uint32_t h = (uint32_t)(ix * 73856093) ^ (uint32_t)(iy * 19349663) ^ (uint32_t)(iz * 83492791);
                float jx = ((h & 0xFF) / 255.0f - 0.5f) * 0.12f;
                float jy = (((h >> 8) & 0xFF) / 255.0f - 0.5f) * 0.12f;
                float3 pos = corner + float3{ix * spacing + jx, iy * spacing + jy, iz * layerSpacing};
                const float friction = MOVING_SURFACE_OBJECT_FRICTION;
                switch ((ix + 2 * iy + 3 * iz) % 4)
                {
                case 0:
                    new Rigid(solver, {0.5f, 0.5f, 0.5f}, 1.0f, friction, pos);
                    break;
                case 1:
                    new Rigid(solver, {0.65f, 0.4f, 0.3f}, 1.0f, friction, pos);
                    break;
                case 2:
                    Rigid::makeCylinder(solver, 0.25f, 0.2f, 1.0f, friction, pos);
                    break;
                default:
                    Rigid::makeSphere(solver, 0.26f, 1.0f, friction, pos);
                    break;
                }
            }
}

// A level belt with side rails and a pile of mixed objects at the upstream
// end. Bridge commands: "beltSpeed" (m/s, either direction) and
// "surfaceFriction" (coefficient between the belt and the objects).
static void sceneConveyorBelt(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {200, 200, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float3 beltSize = {30.0f, 6.0f, 0.5f};
    const float beltTop = 3.25f;
    Rigid *belt = new Rigid(solver, beltSize, 0.0f, 1.0f, {0, 0, beltTop - beltSize.z * 0.5f});
    for (int side = -1; side <= 1; side += 2)
        new Rigid(solver, {beltSize.x, 0.3f, 2.0f}, 0.0f, 0.1f, {0, side * (beltSize.y * 0.5f + 0.15f), beltTop + 0.75f});

    solver->belt.bodies.push_back(belt);
    solver->belt.direction = {1, 0, 0};
    solver->belt.maxSpeed = 4.0f;
    solver->setBeltSpeed(1.5f);
    solver->surfaceBodies.push_back(belt);
    solver->surfaceObjectFriction = MOVING_SURFACE_OBJECT_FRICTION;
    solver->setSurfaceFriction(MOVING_SURFACE_DEFAULT_MU);

    addMixedPile(solver, {-13.5f, -1.9f, beltTop + 0.32f}, 12, 6, 3, 0.76f, 0.62f);
}

// A pan that shakes along a line tilted up from the direction of travel, the
// way a vibratory feeder does: each stroke carries the load forward while it
// presses down, and slips back under it while it is light. Bridge commands:
// "vibrationAmplitude" (m), "vibrationFrequency" (Hz), "surfaceFriction".
static const float VIBRATION_THROW_DEGREES = 25.0f;

static void sceneVibratoryPan(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {200, 200, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float3 panSize = {24.0f, 8.0f, 0.4f};
    const float panTop = 3.2f;
    const float wall = 0.3f;
    std::vector<Rigid *> &pan = solver->vibration.bodies;
    Rigid *floor = new Rigid(solver, panSize, 0.0f, 1.0f, {0, 0, panTop - panSize.z * 0.5f});
    pan.push_back(floor);
    for (int side = -1; side <= 1; side += 2)
        pan.push_back(new Rigid(solver, {panSize.x, wall, 2.0f}, 0.0f, 0.1f, {0, side * (panSize.y + wall) * 0.5f, panTop + 0.8f}));
    pan.push_back(new Rigid(solver, {wall, panSize.y + 2.0f * wall, 2.0f}, 0.0f, 0.1f, {-(panSize.x + wall) * 0.5f, 0, panTop + 0.8f}));
    for (Rigid *body : pan)
        solver->vibration.rest.push_back(body->positionLin);

    const float angle = rad(VIBRATION_THROW_DEGREES);
    solver->vibration.direction = {cosf(angle), 0.0f, sinf(angle)};
    solver->vibration.maxAmplitude = 0.05f;
    solver->vibration.maxFrequency = 8.0f;
    solver->setVibrationAmplitude(0.02f);
    solver->setVibrationFrequency(5.0f);
    solver->surfaceBodies.push_back(floor);
    solver->surfaceObjectFriction = MOVING_SURFACE_OBJECT_FRICTION;
    solver->setSurfaceFriction(MOVING_SURFACE_DEFAULT_MU);

    addMixedPile(solver, {-11.2f, -3.2f, panTop + 0.32f}, 10, 9, 3, 0.8f, 0.62f);
}

// Measurement scene for scripts/moving-surface-check.mjs: a belt (y < 0) and
// a vibrating pan (y > 0), both stopped, each carrying five boxes whose pair
// friction with the surface is 0.2 to 1.0 in order of y.
static void sceneMovingSurfaceCheck(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {200, 200, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float top = 2.25f;
    const float3 boxSize = {1.0f, 1.0f, 0.5f};
    Rigid *belt = new Rigid(solver, {40.0f, 9.0f, 0.5f}, 0.0f, 1.0f, {0, -8.0f, top - 0.25f});
    solver->belt.bodies.push_back(belt);
    solver->belt.direction = {1, 0, 0};
    solver->belt.maxSpeed = 4.0f;

    Rigid *pan = new Rigid(solver, {24.0f, 9.0f, 0.5f}, 0.0f, 1.0f, {0, 8.0f, top - 0.25f});
    solver->vibration.bodies.push_back(pan);
    solver->vibration.rest.push_back(pan->positionLin);
    const float angle = rad(VIBRATION_THROW_DEGREES);
    solver->vibration.direction = {cosf(angle), 0.0f, sinf(angle)};
    solver->vibration.maxAmplitude = 0.05f;
    solver->vibration.maxFrequency = 8.0f;
    solver->setVibrationFrequency(4.0f);

    for (int i = 0; i < FRICTION_TILT_BOX_COUNT; i++)
    {
        float mu = frictionTiltPairFriction[i];
        float y = (i - (FRICTION_TILT_BOX_COUNT - 1) * 0.5f) * 1.7f;
        new Rigid(solver, boxSize, 1.0f, mu * mu, {-18.0f, -8.0f + y, top + boxSize.z * 0.5f});
        new Rigid(solver, boxSize, 1.0f, mu * mu, {-6.0f, 8.0f + y, top + boxSize.z * 0.5f});
    }
}

// A mixed pile dropped into a bin, and beside it a row of cylinders in the
// poses a pile leaves them in. Everything here should come to rest and stay
// there; viewer/scripts/pile-settle-check.mjs measures that.
static void scenePileSettleCheck(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {200, 200, 1}, 0.0f, 0.5f, {0, 0, 0});
    const float top = 0.5f;
    const float friction = MOVING_SURFACE_OBJECT_FRICTION;

    // Bin: four thin walls around a 6.4 x 6.4 floor area.
    const float binHalf = 3.2f;
    const float wall = 0.3f;
    const float wallHeight = 3.0f;
    for (int side = -1; side <= 1; side += 2)
    {
        new Rigid(solver, {wall, binHalf * 2.0f + wall * 2.0f, wallHeight}, 0.0f, friction, {side * (binHalf + wall * 0.5f), 0, top + wallHeight * 0.5f});
        new Rigid(solver, {binHalf * 2.0f, wall, wallHeight}, 0.0f, friction, {0, side * (binHalf + wall * 0.5f), top + wallHeight * 0.5f});
    }
    addMixedPile(solver, {-2.4f, -2.4f, top + 0.4f}, 7, 7, 4, 0.8f, 0.62f);

    // Fixtures, 1.5 apart along x from x = 10. Each starts at rest.
    const float r = 0.25f;
    const float h = 0.2f;
    float x = 10.0f;
    // 0: standing on a cap
    Rigid::makeCylinder(solver, r, h, 1.0f, friction, {x, 0, top + h});
    x += 1.5f;
    // 1: lying on its side
    Rigid *lying = Rigid::makeCylinder(solver, r, h, 1.0f, friction, {x, 0, top + r});
    lying->positionAng = {sinf(rad(45.0f)), 0.0f, 0.0f, cosf(rad(45.0f))};
    x += 1.5f;
    // 2-4: three standing cylinders stacked cap on cap
    for (int i = 0; i < 3; i++)
        Rigid::makeCylinder(solver, r, h, 1.0f, friction, {x, 0, top + h + i * h * 2.0f});
    x += 1.5f;
    // 5-6: a sphere resting off-centre on the flat end of a wide cylinder
    Rigid::makeCylinder(solver, 0.5f, 0.25f, 1.0f, friction, {x, 0, top + 0.25f});
    Rigid::makeSphere(solver, 0.2f, 1.0f, friction, {x + 0.25f, 0, top + 0.5f + 0.2f});
    x += 1.5f;
    // 7-8: a box resting off-centre on the flat end of a wide cylinder
    Rigid::makeCylinder(solver, 0.5f, 0.25f, 1.0f, friction, {x, 0, top + 0.25f});
    new Rigid(solver, {0.4f, 0.4f, 0.4f}, 1.0f, friction, {x + 0.2f, 0.1f, top + 0.5f + 0.2f});
    x += 1.5f;
    // 9-10: a cylinder standing on a box
    new Rigid(solver, {1.0f, 1.0f, 0.5f}, 1.0f, friction, {x, 0, top + 0.25f});
    Rigid::makeCylinder(solver, r, h, 1.0f, friction, {x + 0.1f, 0.1f, top + 0.5f + h});
    x += 1.5f;
    // 11-12: a cylinder lying on its side across a box
    new Rigid(solver, {1.0f, 1.0f, 0.5f}, 1.0f, friction, {x, 0, top + 0.25f});
    Rigid *across = Rigid::makeCylinder(solver, r, h, 1.0f, friction, {x, 0, top + 0.5f + r});
    across->positionAng = {sinf(rad(45.0f)), 0.0f, 0.0f, cosf(rad(45.0f))};
    x += 1.5f;
    // 13-16: four standing cylinders stacked off-centre, as a pile leaves them
    for (int i = 0; i < 4; i++)
        Rigid::makeCylinder(solver, r, h, 1.0f, friction, {x + ((i & 1) ? 0.06f : 0.0f), (i & 2) ? 0.05f : -0.02f, top + h + i * h * 2.0f});
}

// A large mixed pile dropped into a bin: a quarter each of cubes, flat
// rectangles, cylinders and spheres. Used to measure the cost of box and
// cylinder contacts at scale.
static void sceneMixedPileBin(Solver *solver, int side, int layers)
{
    solver->clear();
    new Rigid(solver, {400, 400, 1}, 0.0f, 0.5f, {0, 0, 0});
    const float top = 0.5f;
    const float friction = MOVING_SURFACE_OBJECT_FRICTION;
    const float spacing = 0.8f;
    const float binHalf = side * spacing * 0.5f + 0.4f;
    const float wall = 0.5f;
    const float wallHeight = 6.0f;
    for (int s = -1; s <= 1; s += 2)
    {
        new Rigid(solver, {wall, binHalf * 2.0f + wall * 2.0f, wallHeight}, 0.0f, friction, {s * (binHalf + wall * 0.5f), 0, top + wallHeight * 0.5f});
        new Rigid(solver, {binHalf * 2.0f, wall, wallHeight}, 0.0f, friction, {0, s * (binHalf + wall * 0.5f), top + wallHeight * 0.5f});
    }
    const float start = -(side - 1) * spacing * 0.5f;
    addMixedPile(solver, {start, start, top + 0.4f}, side, side, layers, spacing, 0.62f);
}

static void sceneMixedPile5000(Solver *solver)
{
    sceneMixedPileBin(solver, 25, 8);
}

static void sceneMixedPile20000(Solver *solver)
{
    sceneMixedPileBin(solver, 50, 8);
}

static void scenePyramid(Solver *solver)
{
    const int SIZE = 16;
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0.0f, 0.0f, -0.5f});

    for (int y = 0; y < SIZE; y++)
        for (int x = 0; x < SIZE - y; x++)
            new Rigid(solver, {1, 0.5f, 0.5f}, 1.0f, 0.5f, {x * 1.01f + y * 0.5f - SIZE / 2.0f, 0.0f, y * 0.85f + 0.5f});
}

static void sceneRope(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, -20});

    Rigid *prev = 0;
    for (int i = 0; i < 20; i++)
    {
        Rigid *curr = new Rigid(solver, {1, 0.5f, 0.5f}, i == 0 ? 0.0f : 1.0f, 0.5f, {(float)i, 0.0f, 10.0f});
        if (prev)
            new Joint(solver, prev, curr, {0.5f, 0, 0}, {-0.5f, 0, 0});
        prev = curr;
    }
}

static void sceneHeavyRope(Solver *solver)
{
    const int N = 20;
    const float SIZE = 5;
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, -20});

    Rigid *prev = 0;
    for (int i = 0; i < N; i++)
    {
        Rigid *curr = new Rigid(solver, i == N - 1 ? float3{SIZE, SIZE, SIZE} : float3{1, 0.5f, 0.5f},
                                i == 0 ? 0.0f : 1.0f, 0.5f, {(float)i + (i == N - 1 ? SIZE / 2 : 0), 0.0f, 10.0f});
        if (prev)
            new Joint(solver, prev, curr, {0.5f, 0, 0}, i == N - 1 ? float3{-SIZE / 2, 0, 0} : float3{-0.5f, 0, 0});
        prev = curr;
    }
}

static void sceneSpring(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});

    Rigid *anchor = new Rigid(solver, {1, 1, 1}, 0.0f, 0.5f, {0, 0, 14.0f});
    Rigid *block = new Rigid(solver, {2, 2, 2}, 1.0f, 0.5f, {0, 0, 8.0f});
    new Spring(solver, anchor, block, {0, 0, 0}, {0, 0, 0}, 100.0f, 4.0f);
}

static void sceneSpringsRatio(Solver *solver)
{
    const int N = 8;
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, -10});

    Rigid *prev = 0;
    for (int i = 0; i < N; i++)
    {
        float x = (i - (N - 1) * 0.5f) * 3.0f;
        Rigid *curr = new Rigid(solver, {1, 0.75f, 0.75f}, i == 0 || i == N - 1 ? 0.0f : 1.0f, 0.5f, {x, 0.0f, 12.0f});
        if (prev)
            new Spring(solver, prev, curr, {0.5f, 0, 0}, {-0.5f, 0, 0}, i % 2 == 0 ? 10.0f : 10000.0f, 3.0f);
        prev = curr;
    }
}

static void sceneStack(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});
    for (int i = 0; i < 10; i++)
        new Rigid(solver, {1, 1, 1}, 1.0f, 0.5f, {0, 0, i * 1.5f + 1.0f});
}

static void sceneStackRatio(Solver *solver)
{
    solver->clear();
    const float groundThickness = 1.0f;
    new Rigid(solver, {100, 100, groundThickness}, 0.0f, 0.5f, {0, 0, 0});

    float topZ = groundThickness * 0.5f;
    float s = 1.0f;
    for (int i = 0; i < 4; i++)
    {
        float half = s * 0.5f;
        float centerZ = topZ + half;
        new Rigid(solver, {s, s, s}, 1.0f, 0.5f, {0, 0, centerZ});
        topZ = centerZ + half;
        s *= 2.0f;
    }
}

static void sceneSphereStack(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float radius = 0.5f;
    for (int i = 0; i < 10; i++)
        Rigid::makeSphere(solver, radius, 1.0f, 0.5f, {0, 0, 0.5f + radius + i * radius * 2.05f});
}

static void sceneSphereRamp(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float angle = rad(20.0f);
    Rigid *ramp = new Rigid(solver, {36, 16, 1}, 0.0f, 0.8f, {0, 0, 3});
    ramp->positionAng = {0, sinf(angle * 0.5f), 0, cosf(angle * 0.5f)};

    float3 rampTangent = normalize(rotate(ramp->positionAng, float3{1, 0, 0}));
    float3 rampNormal = normalize(rotate(ramp->positionAng, float3{0, 0, 1}));
    const float radius = 0.55f;

    for (int i = 0; i < 8; i++)
    {
        float friction = 0.1f + i * 0.2f;
        float3 pos = ramp->positionLin + rampTangent * (-12.0f + i * 1.4f) + float3{0, -3.5f + i, 0} + rampNormal * (0.5f + radius + 0.02f);
        Rigid::makeSphere(solver, radius, 1.0f, friction, pos);
    }
}

// Friction check with a known answer: a 45 degree ramp with friction 1, so
// the pair coefficient is sqrt(sphere friction). Below (2/7)tan(45) = 0.286
// a sphere slides while spinning up; above it, it rolls without slipping.
static void sceneSphereFrictionRamp(Solver *solver)
{
    solver->clear();
    solver->sphereRollingResistance = 0.0f; // the closed-form answers assume none
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float angle = rad(45.0f);
    Rigid *ramp = new Rigid(solver, {36, 20, 1}, 0.0f, 1.0f, {0, 0, 14});
    ramp->positionAng = {0, sinf(angle * 0.5f), 0, cosf(angle * 0.5f)};

    float3 rampTangent = normalize(rotate(ramp->positionAng, float3{1, 0, 0}));
    float3 rampNormal = normalize(rotate(ramp->positionAng, float3{0, 0, 1}));
    const float radius = 0.5f;
    const float pairFriction[5] = {0.0f, 0.1f, 0.2f, 0.5f, 0.9f};

    for (int i = 0; i < 5; i++)
    {
        float3 pos = ramp->positionLin + rampTangent * -12.0f + float3{0, -6.0f + i * 3.0f, 0} + rampNormal * (0.5f + radius);
        Rigid::makeSphere(solver, radius, 1.0f, pairFriction[i] * pairFriction[i], pos);
    }
}

static void sceneCapsuleStack(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float radius = 0.35f;
    const float halfLength = 0.9f;
    for (int i = 0; i < 10; i++)
    {
        Rigid *capsule = Rigid::makeCapsule(solver, radius, halfLength, 1.0f, 0.5f, {0, 0, 0.5f + radius + i * radius * 2.4f});
        float angle = i % 2 == 0 ? rad(90.0f) : rad(90.0f);
        capsule->positionAng = i % 2 == 0
            ? quat{0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)}
            : quat{sinf(angle * 0.5f), 0.0f, 0.0f, cosf(angle * 0.5f)};
    }
}

static void sceneCapsuleRamp(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float angle = rad(20.0f);
    Rigid *ramp = new Rigid(solver, {36, 16, 1}, 0.0f, 0.8f, {0, 0, 3});
    ramp->positionAng = {0, sinf(angle * 0.5f), 0, cosf(angle * 0.5f)};

    float3 rampTangent = normalize(rotate(ramp->positionAng, float3{1, 0, 0}));
    float3 rampNormal = normalize(rotate(ramp->positionAng, float3{0, 0, 1}));
    const float radius = 0.35f;
    const float halfLength = 0.9f;

    for (int i = 0; i < 6; i++)
    {
        float friction = 0.2f + i * 0.15f;
        float3 pos = ramp->positionLin + rampTangent * (-12.0f + i * 2.0f) + float3{0, -2.5f + i, 0} + rampNormal * (0.5f + radius + 0.03f);
        Rigid *capsule = Rigid::makeCapsule(solver, radius, halfLength, 1.0f, friction, pos);
        float layDown = rad(90.0f);
        capsule->positionAng = {0.0f, sinf(layDown * 0.5f), 0.0f, cosf(layDown * 0.5f)};
    }
}

static void sceneCylinderStack(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.6f, {0, 0, 0});

    const float radius = 0.48f;
    const float halfLength = 0.35f;
    for (int i = 0; i < 10; i++)
    {
        float z = 0.5f + halfLength + i * (halfLength * 2.0f + 0.025f);
        Rigid::makeCylinder(solver, radius, halfLength, 1.0f, 0.6f, {0, 0, z});
    }
}

static void sceneCylinderRamp(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float angle = rad(20.0f);
    Rigid *ramp = new Rigid(solver, {36, 16, 1}, 0.0f, 0.8f, {0, 0, 3});
    ramp->positionAng = {0, sinf(angle * 0.5f), 0, cosf(angle * 0.5f)};

    float3 rampTangent = normalize(rotate(ramp->positionAng, float3{1, 0, 0}));
    float3 rampNormal = normalize(rotate(ramp->positionAng, float3{0, 0, 1}));
    const float radius = 0.48f;
    const float halfLength = 0.65f;
    const float layAcross = rad(-90.0f);

    for (int i = 0; i < 7; i++)
    {
        float friction = 0.2f + i * 0.12f;
        float3 pos = ramp->positionLin + rampTangent * (-12.0f + i * 2.1f) + float3{0, -3.0f + i, 0} + rampNormal * (0.5f + radius + 0.03f);
        Rigid *cylinder = Rigid::makeCylinder(solver, radius, halfLength, 1.0f, friction, pos);
        cylinder->positionAng = {sinf(layAcross * 0.5f), 0.0f, 0.0f, cosf(layAcross * 0.5f)};
    }
}

static float sceneJitter(int value)
{
    unsigned int x = (unsigned int)value * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    x = (x >> 22) ^ x;
    return (float)(x & 0xffffu) / 32767.5f - 1.0f;
}

static void sceneSpherePourOnCylindersVariant(Solver *solver, int sphereCount, int width, int depth, float startZ, float layerSpacingScale, float streamDrift, float forwardVelocity = 1.1f, float downwardVelocity = -1.5f, bool taperColumn = true)
{
    solver->clear();
    new Rigid(solver, {1000, 1000, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float cylinderRadius = 0.45f;
    const float cylinderHalfLength = 0.55f;
    const float cylinderZ = 0.5f + cylinderHalfLength;
    const float cylinderFriction = 0.85f;
    const float cylinderSpacing = 1.7f;
    const float cylinderPositions[7][2] = {
        {0.0f, 0.0f},
        {-cylinderSpacing, 0.0f},
        {cylinderSpacing, 0.0f},
        {-cylinderSpacing * 0.5f, cylinderSpacing * 0.9f},
        {cylinderSpacing * 0.5f, cylinderSpacing * 0.9f},
        {-cylinderSpacing * 0.5f, -cylinderSpacing * 0.9f},
        {cylinderSpacing * 0.5f, -cylinderSpacing * 0.9f}};

    for (int i = 0; i < 7; ++i)
    {
        Rigid::makeCylinder(solver, cylinderRadius, cylinderHalfLength, 1.0f, cylinderFriction,
            {cylinderPositions[i][0], cylinderPositions[i][1], cylinderZ});
    }

    const float sphereRadius = 0.12f;
    const float spacing = sphereRadius * 2.35f;
    const float layerSpacing = spacing * layerSpacingScale;
    int count = 0;

    for (int layer = 0; count < sphereCount; ++layer)
    {
        for (int y = 0; y < depth && count < sphereCount; ++y)
        {
            for (int x = 0; x < width && count < sphereCount; ++x)
            {
                float jitterX = sceneJitter(count * 3 + 0) * sphereRadius * 0.35f;
                float jitterY = sceneJitter(count * 3 + 1) * sphereRadius * 0.35f;
                float jitterZ = sceneJitter(count * 3 + 2) * sphereRadius * 0.20f;
                float columnTaper = taperColumn ? 1.0f - min(layer / 18.0f, 0.45f) : 1.0f;
                float px = ((float)x - (width - 1) * 0.5f) * spacing * columnTaper + jitterX - 1.2f + layer * streamDrift;
                float py = ((float)y - (depth - 1) * 0.5f) * spacing * columnTaper + jitterY - layer * streamDrift * 0.35f;
                float pz = startZ + layer * layerSpacing + jitterZ;
                float3 velocity = {
                    forwardVelocity + sceneJitter(count * 5 + 0) * 0.18f,
                    sceneJitter(count * 5 + 1) * 0.35f,
                    downwardVelocity + sceneJitter(count * 5 + 2) * 0.18f};

                Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.45f, {px, py, pz}, velocity);
                ++count;
            }
        }
    }
}

static void sceneSpherePourOnCylinders(Solver *solver)
{
    sceneSpherePourOnCylindersVariant(solver, 1000, 8, 8, 10.0f, 1.0f, 0.0f);
}

static void sceneSpherePour5000OnCylinders(Solver *solver)
{
    sceneSpherePourOnCylindersVariant(solver, 5000, 14, 8, 9.0f, 1.45f, 0.0f, 0.35f, -1.0f, false);
}

static void sceneSpherePour20000OnCylinders(Solver *solver)
{
    sceneSpherePourOnCylindersVariant(solver, 20000, 20, 14, 9.0f, 1.45f, 0.0f, 0.35f, -1.0f, false);
}

static void sceneSphereSphereContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float sphereRadius = 0.35f;
    const float centerZ = 4.0f;
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, {-sphereRadius * 0.45f, 0.0f, centerZ});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, {sphereRadius * 0.45f, 0.0f, centerZ});
}

// 300 spheres spawned almost on top of each other: every pair overlaps, so
// the contact graph is complete and graph coloring needs one color per body.
// Exists to exercise the GPU solver well past 256 colors.
static void sceneSphereOverlapStress(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {60, 60, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float sphereRadius = 0.5f;
    for (int i = 0; i < 300; ++i)
    {
        float3 offset = {sceneJitter(i * 3 + 0), sceneJitter(i * 3 + 1), sceneJitter(i * 3 + 2)};
        Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, float3{0.0f, 0.0f, 6.0f} + offset * 0.2f);
    }
}

static void sceneSphereCylinderContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float cylinderRadius = 0.45f;
    const float cylinderHalfLength = 0.55f;
    const float sphereRadius = 0.2f;
    const float centerZ = 4.0f;
    Rigid::makeCylinder(solver, cylinderRadius, cylinderHalfLength, 1.0f, 0.8f, {0.0f, 0.0f, centerZ});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, {cylinderRadius + sphereRadius * 0.45f, 0.0f, centerZ});
}

static void sceneSphereBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float sphereRadius = 0.2f;
    const float boxTop = 4.0f;
    new Rigid(solver, {0.8f, 0.8f, 1.0f}, 1.0f, 0.7f, {0.0f, 0.0f, boxTop});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, {0.4f + sphereRadius * 0.45f, 0.0f, boxTop});
}

static void sceneSphereCapsuleContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float capsuleRadius = 0.35f;
    const float capsuleHalfLength = 0.55f;
    const float sphereRadius = 0.2f;
    const float centerZ = 4.0f;
    Rigid::makeCapsule(solver, capsuleRadius, capsuleHalfLength, 1.0f, 0.8f, {0.0f, 0.0f, centerZ});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, {capsuleRadius + sphereRadius * 0.45f, 0.0f, centerZ});
}

static void sceneSphereRotatedCylinderContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float cylinderRadius = 0.45f;
    const float cylinderHalfLength = 0.55f;
    const float sphereRadius = 0.2f;
    const float angle = 0.65f;
    Rigid *cylinder = Rigid::makeCylinder(solver, cylinderRadius, cylinderHalfLength, 0.0f, 0.8f, {0.0f, 0.0f, 2.0f});
    cylinder->positionAng = {0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)};
    float3 spherePos = cylinder->positionLin + rotate(cylinder->positionAng, float3{cylinderRadius + sphereRadius * 0.45f, 0.0f, 0.0f});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
}

static void sceneSphereRotatedCapsuleContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float capsuleRadius = 0.35f;
    const float capsuleHalfLength = 0.55f;
    const float sphereRadius = 0.2f;
    const float angle = 0.65f;
    Rigid *capsule = Rigid::makeCapsule(solver, capsuleRadius, capsuleHalfLength, 0.0f, 0.8f, {0.0f, 0.0f, 2.0f});
    capsule->positionAng = {0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)};
    float3 spherePos = capsule->positionLin + rotate(capsule->positionAng, float3{capsuleRadius + sphereRadius * 0.45f, 0.0f, 0.0f});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
}

static void sceneSphereRotatedBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float sphereRadius = 0.2f;
    const float angle = 0.7f;
    Rigid *box = new Rigid(solver, {0.8f, 0.6f, 1.0f}, 0.0f, 0.7f, {0.0f, 0.0f, 2.0f});
    box->positionAng = {0.0f, 0.0f, sinf(angle * 0.5f), cosf(angle * 0.5f)};
    float3 spherePos = box->positionLin + rotate(box->positionAng, float3{0.4f + sphereRadius * 0.45f, 0.0f, 0.0f});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
}

static void sceneSphereDynamicRotatedCylinderContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float cylinderRadius = 0.45f;
    const float cylinderHalfLength = 0.55f;
    const float sphereRadius = 0.2f;
    const float angle = 0.65f;
    Rigid *cylinder = Rigid::makeCylinder(solver, cylinderRadius, cylinderHalfLength, 1.0f, 0.8f, {0.0f, 0.0f, 2.0f});
    cylinder->positionAng = {0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)};
    float3 spherePos = cylinder->positionLin + rotate(cylinder->positionAng, float3{cylinderRadius + sphereRadius * 0.45f, 0.0f, 0.0f});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
}

static void sceneSphereDynamicRotatedCapsuleContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float capsuleRadius = 0.35f;
    const float capsuleHalfLength = 0.55f;
    const float sphereRadius = 0.2f;
    const float angle = 0.65f;
    Rigid *capsule = Rigid::makeCapsule(solver, capsuleRadius, capsuleHalfLength, 1.0f, 0.8f, {0.0f, 0.0f, 2.0f});
    capsule->positionAng = {0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)};
    float3 spherePos = capsule->positionLin + rotate(capsule->positionAng, float3{capsuleRadius + sphereRadius * 0.45f, 0.0f, 0.0f});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
}

static void sceneSphereDynamicRotatedBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float sphereRadius = 0.2f;
    const float angle = 0.7f;
    Rigid *box = new Rigid(solver, {0.8f, 0.6f, 1.0f}, 1.0f, 0.7f, {0.0f, 0.0f, 2.0f});
    box->positionAng = {0.0f, 0.0f, sinf(angle * 0.5f), cosf(angle * 0.5f)};
    float3 spherePos = box->positionLin + rotate(box->positionAng, float3{0.4f + sphereRadius * 0.45f, 0.0f, 0.0f});
    Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
}

static void sceneCapsuleCapsuleContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float radius = 0.35f;
    const float halfLength = 0.55f;
    const float centerZ = 4.0f;
    Rigid::makeCapsule(solver, radius, halfLength, 1.0f, 0.8f, {0.0f, 0.0f, centerZ});
    Rigid::makeCapsule(solver, radius, halfLength, 1.0f, 0.8f, {radius * 1.2f, 0.0f, centerZ});
}

static void sceneCylinderCylinderContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float radius = 0.45f;
    const float halfLength = 0.55f;
    const float centerZ = 4.0f;
    Rigid::makeCylinder(solver, radius, halfLength, 1.0f, 0.8f, {0.0f, 0.0f, centerZ});
    Rigid::makeCylinder(solver, radius, halfLength, 1.0f, 0.8f, {radius * 1.2f, 0.0f, centerZ});
}

static void sceneCapsuleCylinderContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float capsuleRadius = 0.35f;
    const float cylinderRadius = 0.45f;
    const float halfLength = 0.55f;
    const float centerZ = 4.0f;
    Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {0.0f, 0.0f, centerZ});
    Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {capsuleRadius + cylinderRadius * 0.45f, 0.0f, centerZ});
}

static void sceneRotatedCapsuleCylinderContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float capsuleRadius = 0.35f;
    const float cylinderRadius = 0.45f;
    const float halfLength = 0.55f;
    const float centerZ = 4.0f;
    const float capsuleAngle = 0.65f;
    const float cylinderAngle = -0.55f;
    Rigid *capsule = Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {0.0f, 0.0f, centerZ});
    capsule->positionAng = {0.0f, sinf(capsuleAngle * 0.5f), 0.0f, cosf(capsuleAngle * 0.5f)};
    float3 offset = rotate(capsule->positionAng, float3{capsuleRadius + cylinderRadius * 0.45f, 0.0f, 0.0f});
    Rigid *cylinder = Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, capsule->positionLin + offset);
    cylinder->positionAng = {sinf(cylinderAngle * 0.5f), 0.0f, 0.0f, cosf(cylinderAngle * 0.5f)};
}

static void sceneMixedPrimitiveContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {32, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float z = 2.0f;
    const float sphereRadius = 0.2f;
    const float capsuleRadius = 0.35f;
    const float cylinderRadius = 0.45f;
    const float halfLength = 0.55f;

    {
        Rigid *cylinder = Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {-6.0f, 0.0f, z});
        const float angle = 0.5f;
        cylinder->positionAng = {0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)};
        float3 spherePos = cylinder->positionLin + rotate(cylinder->positionAng, float3{cylinderRadius + sphereRadius * 0.45f, 0.0f, 0.0f});
        Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
    }

    {
        Rigid *capsule = Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {-3.5f, 0.0f, z});
        const float angle = 0.55f;
        capsule->positionAng = {0.0f, sinf(angle * 0.5f), 0.0f, cosf(angle * 0.5f)};
        float3 spherePos = capsule->positionLin + rotate(capsule->positionAng, float3{capsuleRadius + sphereRadius * 0.45f, 0.0f, 0.0f});
        Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
    }

    {
        Rigid *box = new Rigid(solver, {0.8f, 0.6f, 1.0f}, 1.0f, 0.7f, {-1.0f, 0.0f, z});
        const float angle = 0.65f;
        box->positionAng = {0.0f, 0.0f, sinf(angle * 0.5f), cosf(angle * 0.5f)};
        float3 spherePos = box->positionLin + rotate(box->positionAng, float3{0.4f + sphereRadius * 0.45f, 0.0f, 0.0f});
        Rigid::makeSphere(solver, sphereRadius, 1.0f, 0.5f, spherePos);
    }

    Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {1.5f, 0.0f, z});
    Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {1.5f + capsuleRadius * 1.2f, 0.0f, z});

    Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {4.0f, 0.0f, z});
    Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {4.0f + cylinderRadius * 1.2f, 0.0f, z});

    {
        Rigid *capsule = Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {6.5f, 0.0f, z});
        Rigid *cylinder = Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {6.5f + capsuleRadius + cylinderRadius * 0.45f, 0.0f, z});
        const float capsuleAngle = 0.45f;
        const float cylinderAngle = -0.35f;
        capsule->positionAng = {0.0f, sinf(capsuleAngle * 0.5f), 0.0f, cosf(capsuleAngle * 0.5f)};
        cylinder->positionAng = {sinf(cylinderAngle * 0.5f), 0.0f, 0.0f, cosf(cylinderAngle * 0.5f)};
    }

    {
        new Rigid(solver, {0.8f, 0.6f, 1.0f}, 1.0f, 0.7f, {-2.0f, 3.0f, z});
        Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {-2.0f + 0.4f + capsuleRadius * 0.45f, 3.0f, z});
    }

    {
        new Rigid(solver, {0.8f, 0.6f, 1.0f}, 1.0f, 0.7f, {2.0f, 3.0f, z});
        Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {2.0f + 0.4f + cylinderRadius * 0.45f, 3.0f, z});
    }
}

static void sceneCapsuleBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float capsuleRadius = 0.35f;
    const float halfLength = 0.55f;
    const float centerZ = 4.0f;
    new Rigid(solver, {0.8f, 0.6f, 1.0f}, 1.0f, 0.7f, {0.0f, 0.0f, centerZ});
    Rigid::makeCapsule(solver, capsuleRadius, halfLength, 1.0f, 0.8f, {0.4f + capsuleRadius * 0.45f, 0.0f, centerZ});
}

static void sceneCylinderBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float cylinderRadius = 0.45f;
    const float halfLength = 0.55f;
    const float centerZ = 2.0f;
    new Rigid(solver, {0.8f, 0.6f, 1.0f}, 1.0f, 0.7f, {0.0f, 0.0f, centerZ});
    Rigid::makeCylinder(solver, cylinderRadius, halfLength, 1.0f, 0.8f, {0.4f + cylinderRadius * 0.45f, 0.0f, centerZ});
}

static void sceneBoxBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float centerZ = 4.0f;
    new Rigid(solver, {0.9f, 0.65f, 1.0f}, 1.0f, 0.7f, {-0.2f, 0.0f, centerZ});
    new Rigid(solver, {0.9f, 0.65f, 1.0f}, 1.0f, 0.7f, {0.45f, 0.0f, centerZ});
}

static void sceneRotatedBoxBoxContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float centerZ = 4.0f;
    Rigid *a = new Rigid(solver, {1.1f, 0.65f, 1.0f}, 1.0f, 0.7f, {-0.18f, 0.0f, centerZ});
    Rigid *b = new Rigid(solver, {1.1f, 0.65f, 1.0f}, 1.0f, 0.7f, {0.42f, 0.03f, centerZ});
    const float angleA = 0.55f;
    const float angleB = -0.35f;
    a->positionAng = {0.0f, 0.0f, sinf(angleA * 0.5f), cosf(angleA * 0.5f)};
    b->positionAng = {0.0f, 0.0f, sinf(angleB * 0.5f), cosf(angleB * 0.5f)};
}

static void sceneBoxClusterContactProbe(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {24, 24, 1}, 0.0f, 0.7f, {0, 0, 0});

    const float centerZ = 4.0f;
    const float spacing = 0.78f;
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
        {
            float3 position = {
                (float)(x - 1) * spacing + ((y & 1) ? 0.10f : 0.0f),
                (float)(y - 1) * spacing * 0.85f,
                centerZ};
            Rigid *body = new Rigid(solver, {0.9f, 0.75f, 1.0f}, 1.0f, 0.7f, position);
            float angle = 0.10f * (float)(x - y);
            body->positionAng = {0.0f, 0.0f, sinf(angle * 0.5f), cosf(angle * 0.5f)};
        }
}

static quat alignZToVector(float3 dir)
{
    dir = normalize(dir);
    float d = dot(float3{0.0f, 0.0f, 1.0f}, dir);
    if (d > 0.9999f)
        return {0.0f, 0.0f, 0.0f, 1.0f};
    if (d < -0.9999f)
        return {1.0f, 0.0f, 0.0f, 0.0f};

    float3 axis = cross(float3{0.0f, 0.0f, 1.0f}, dir);
    float s = sqrtf((1.0f + d) * 2.0f);
    float invS = 1.0f / s;
    return normalize(quat{axis.x * invS, axis.y * invS, axis.z * invS, s * 0.5f});
}

static Rigid *makeStringCapsule(Solver *solver, float3 a, float3 b, float radius, float density, float friction, float &halfLength)
{
    float3 span = b - a;
    float length = max(::length(span), radius * 2.0f);
    halfLength = length * 0.5f;

    Rigid *segment = Rigid::makeCapsule(solver, radius, halfLength, density, friction, (a + b) * 0.5f);
    segment->positionAng = alignZToVector(span);
    return segment;
}

static void addCapsuleString(Solver *solver, Rigid *ball, float3 anchor, float3 ballAnchorLocal, int segmentCount, float radius)
{
    float3 ballAnchorWorld = transform(ball->positionLin, ball->positionAng, ballAnchorLocal);
    Rigid *prev = 0;
    float prevHalf = 0.0f;

    for (int i = 0; i < segmentCount; ++i)
    {
        float t0 = (float)i / (float)segmentCount;
        float t1 = (float)(i + 1) / (float)segmentCount;
        float3 a = anchor + (ballAnchorWorld - anchor) * t0;
        float3 b = anchor + (ballAnchorWorld - anchor) * t1;

        float halfLength = 0.0f;
        Rigid *segment = makeStringCapsule(solver, a, b, radius, 0.08f, 0.6f, halfLength);
        if (prev)
            new Joint(solver, prev, segment, {0.0f, 0.0f, prevHalf}, {0.0f, 0.0f, -halfLength}, INFINITY, 0.0f);
        else
            new Joint(solver, 0, segment, anchor, {0.0f, 0.0f, -halfLength}, INFINITY, 0.0f);

        prev = segment;
        prevHalf = halfLength;
    }

    if (prev)
        new Joint(solver, prev, ball, {0.0f, 0.0f, prevHalf}, ballAnchorLocal, INFINITY, 0.0f);
}

static void sceneNewtonsCradle(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {20, 16, 1}, 0.0f, 0.5f, {0, 0, -1.0f});

    new Rigid(solver, {7.0f, 0.16f, 0.16f}, 0.0f, 0.5f, {0, -0.65f, 8.0f});
    new Rigid(solver, {7.0f, 0.16f, 0.16f}, 0.0f, 0.5f, {0, 0.65f, 8.0f});
    new Rigid(solver, {0.16f, 0.16f, 7.5f}, 0.0f, 0.5f, {-3.5f, -0.65f, 4.2f});
    new Rigid(solver, {0.16f, 0.16f, 7.5f}, 0.0f, 0.5f, {3.5f, -0.65f, 4.2f});
    new Rigid(solver, {0.16f, 0.16f, 7.5f}, 0.0f, 0.5f, {-3.5f, 0.65f, 4.2f});
    new Rigid(solver, {0.16f, 0.16f, 7.5f}, 0.0f, 0.5f, {3.5f, 0.65f, 4.2f});

    const int ballCount = 5;
    const int stringSegments = 5;
    const float ballRadius = 0.45f;
    const float spacing = ballRadius * 2.02f;
    const float anchorZ = 8.0f;
    const float restBallZ = 3.25f;
    const float stringY = 0.48f;
    const float stringRadius = 0.045f;
    const float pullX = -1.65f;

    Rigid *balls[ballCount];
    for (int i = 0; i < ballCount; ++i)
    {
        float restX = (i - (ballCount - 1) * 0.5f) * spacing;
        float x = restX;
        float z = restBallZ;
        float vx = 0.0f;
        if (i == 0)
        {
            float stringLength = anchorZ - (restBallZ + ballRadius * 0.7f);
            x += pullX;
            z = anchorZ - sqrtf(max(stringLength * stringLength - pullX * pullX, 0.0f)) - ballRadius * 0.7f;
            vx = 1.0f;
        }

        balls[i] = Rigid::makeSphere(solver, ballRadius, 1.0f, 0.65f, {x, 0.0f, z}, {vx, 0.0f, 0.0f});
        float3 frontAnchor = {restX, -stringY, anchorZ};
        float3 backAnchor = {restX, stringY, anchorZ};
        addCapsuleString(solver, balls[i], frontAnchor, {0.0f, -stringY * 0.55f, ballRadius * 0.7f}, stringSegments, stringRadius);
        addCapsuleString(solver, balls[i], backAnchor, {0.0f, stringY * 0.55f, ballRadius * 0.7f}, stringSegments, stringRadius);
    }

    for (int i = 0; i < ballCount; ++i)
    {
        for (Force *force = solver->forces; force != 0; force = force->next)
        {
            Rigid *other = 0;
            if (force->bodyA == balls[i])
                other = force->bodyB;
            else if (force->bodyB == balls[i])
                other = force->bodyA;

            if (other && other->shape.type == RIGID_SHAPE_CAPSULE)
                new IgnoreCollision(solver, balls[i], other);
        }
    }
}

static void sceneSoftBody(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float Klin = 5000.0f;
    const float Kang = 1000.0f;
    const int W = 4;
    const int D = 4;
    const int H = 4;
    const int N = 3;
    const float size = 0.8f;
    const float half = size * 0.5f;
    const float baseZ = 8.0f;
    const float stackGap = 2.0f;

    for (int i = 0; i < N; i++)
    {
        Rigid *grid[W][D][H];
        float stackX = (i - (N - 1) * 0.5f) * (W * size + stackGap);
        float stackZ = 0.0f;

        for (int x = 0; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    float px = stackX + (x - (W - 1) * 0.5f) * size;
                    float py = (y - (D - 1) * 0.5f) * size;
                    float pz = baseZ + stackZ + z * size;
                    grid[x][y][z] = new Rigid(solver, {size, size, size}, 1.0f, 0.5f, {px, py, pz});
                }
            }
        }

        for (int x = 1; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    new Joint(solver, grid[x - 1][y][z], grid[x][y][z], {half, 0, 0}, {-half, 0, 0}, Klin, Kang);
                }
            }
        }

        for (int x = 0; x < W; x++)
        {
            for (int y = 1; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    new Joint(solver, grid[x][y - 1][z], grid[x][y][z], {0, half, 0}, {0, -half, 0}, Klin, Kang);
                }
            }
        }

        for (int x = 0; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 1; z < H; z++)
                {
                    new Joint(solver, grid[x][y][z - 1], grid[x][y][z], {0, 0, half}, {0, 0, -half}, Klin, Kang);
                }
            }
        }

        for (int x = 1; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 1; z < H; z++)
                {
                    new IgnoreCollision(solver, grid[x - 1][y][z - 1], grid[x][y][z]);
                    new IgnoreCollision(solver, grid[x][y][z - 1], grid[x - 1][y][z]);
                }
            }
        }

        for (int x = 0; x < W; x++)
        {
            for (int y = 1; y < D; y++)
            {
                for (int z = 1; z < H; z++)
                {
                    new IgnoreCollision(solver, grid[x][y - 1][z - 1], grid[x][y][z]);
                    new IgnoreCollision(solver, grid[x][y][z - 1], grid[x][y - 1][z]);
                }
            }
        }

        for (int x = 1; x < W; x++)
        {
            for (int y = 1; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    new IgnoreCollision(solver, grid[x - 1][y - 1][z], grid[x][y][z]);
                    new IgnoreCollision(solver, grid[x][y - 1][z], grid[x - 1][y][z]);
                }
            }
        }
    }
}

static void sceneSoftBodyFine(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});

    const float Klin = 4000.0f;
    const float Kang = 800.0f;
    const int W = 8;
    const int D = 8;
    const int H = 8;
    const int N = 3;
    const float size = 0.4f;
    const float half = size * 0.5f;
    const float baseZ = 8.0f;
    const float stackGap = 2.0f;

    for (int i = 0; i < N; i++)
    {
        Rigid *grid[W][D][H];
        float stackX = (i - (N - 1) * 0.5f) * (W * size + stackGap);
        float stackZ = 0.0f;

        for (int x = 0; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    float px = stackX + (x - (W - 1) * 0.5f) * size;
                    float py = (y - (D - 1) * 0.5f) * size;
                    float pz = baseZ + stackZ + z * size;
                    grid[x][y][z] = new Rigid(solver, {size, size, size}, 1.0f, 0.5f, {px, py, pz});
                }
            }
        }

        for (int x = 1; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    new Joint(solver, grid[x - 1][y][z], grid[x][y][z], {half, 0, 0}, {-half, 0, 0}, Klin, Kang);
                }
            }
        }

        for (int x = 0; x < W; x++)
        {
            for (int y = 1; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    new Joint(solver, grid[x][y - 1][z], grid[x][y][z], {0, half, 0}, {0, -half, 0}, Klin, Kang);
                }
            }
        }

        for (int x = 0; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 1; z < H; z++)
                {
                    new Joint(solver, grid[x][y][z - 1], grid[x][y][z], {0, 0, half}, {0, 0, -half}, Klin, Kang);
                }
            }
        }

        for (int x = 1; x < W; x++)
        {
            for (int y = 0; y < D; y++)
            {
                for (int z = 1; z < H; z++)
                {
                    new IgnoreCollision(solver, grid[x - 1][y][z - 1], grid[x][y][z]);
                    new IgnoreCollision(solver, grid[x][y][z - 1], grid[x - 1][y][z]);
                }
            }
        }

        for (int x = 0; x < W; x++)
        {
            for (int y = 1; y < D; y++)
            {
                for (int z = 1; z < H; z++)
                {
                    new IgnoreCollision(solver, grid[x][y - 1][z - 1], grid[x][y][z]);
                    new IgnoreCollision(solver, grid[x][y][z - 1], grid[x][y - 1][z]);
                }
            }
        }

        for (int x = 1; x < W; x++)
        {
            for (int y = 1; y < D; y++)
            {
                for (int z = 0; z < H; z++)
                {
                    new IgnoreCollision(solver, grid[x - 1][y - 1][z], grid[x][y][z]);
                    new IgnoreCollision(solver, grid[x][y - 1][z], grid[x - 1][y][z]);
                }
            }
        }
    }
}

static void sceneBridge(Solver *solver)
{
    const int N = 40;
    const float plankLength = 1.0f;
    const float plankWidth = 4.0f;
    const float plankHeight = 0.5f;
    const float halfLength = plankLength * 0.5f;
    const float halfWidth = plankWidth * 0.5f;

    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});

    Rigid *prev = 0;
    for (int i = 0; i < N; i++)
    {
        Rigid *curr = new Rigid(solver, {plankLength, plankWidth, plankHeight}, i == 0 || i == N - 1 ? 0.0f : 1.0f, 0.5f, {(float)i - N / 2.0f, 0.0f, 10.0f});
        if (prev)
        {
            new Joint(solver, prev, curr, {halfLength, halfWidth, 0}, {-halfLength, halfWidth, 0}, INFINITY, 0.0f);
            new Joint(solver, prev, curr, {halfLength, -halfWidth, 0}, {-halfLength, -halfWidth, 0}, INFINITY, 0.0f);
        }
        prev = curr;
    }

    for (int x = 0; x < N / 4; x++)
    {
        for (int y = 0; y < N / 8; y++)
        {
            new Rigid(solver, {1, 1, 1}, 1.0f, 0.5f, {(float)x - N / 8.0f, 0.0f, (float)y + 12.0f});
        }
    }
}

static void sceneBreakable(Solver *solver)
{
    const int N = 10;
    const int M = 5;
    const float breakForce = 90.0f;

    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.5f, {0, 0, 0});

    Rigid *prev = 0;
    for (int i = 0; i <= N; i++)
    {
        Rigid *curr = new Rigid(solver, {1, 1, 0.5f}, 1.0f, 0.5f, {(float)i - N / 2.0f, 0.0f, 6.0f});
        if (prev)
            new Joint(solver, prev, curr, {0.5f, 0, 0}, {-0.5f, 0, 0}, INFINITY, INFINITY, breakForce);
        prev = curr;
    }

    new Rigid(solver, {1, 1, 5}, 0.0f, 0.5f, {-N / 2.0f, 0, 2.5f});
    new Rigid(solver, {1, 1, 5}, 0.0f, 0.5f, {N / 2.0f, 0, 2.5f});

    for (int i = 0; i < M; i++)
        new Rigid(solver, {2, 1, 1}, 1.0f, 0.5f, {0, 0, i * 2.0f + 8.0f});
}

// A corner-pinned cloth sheet with spheres dropped onto it. The cloth is a
// single-layer grid of sphere particles: structural joints between direct
// neighbors hold spacing, weaker diagonal joints resist shear, and zero
// angular stiffness leaves the sheet free to bend. Sphere particles ride the
// GPU narrowphase, and joint-connected neighbors are skipped by contact
// generation, so self-collision only acts between distant cloth regions.
static void sceneCloth(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.7f, {0, 0, 0});

    const int W = 30;
    const int D = 30;
    const float spacing = 0.25f;
    const float radius = 0.12f;
    const float half = spacing * 0.5f;
    // Stiffness-to-mass ratio matters more than stiffness: light particles
    // with stiff links ring at frequencies the iteration count cannot damp
    // (omega*dt >> 1) and the sheet never settles. Density 12 + Klin 1500
    // keeps omega*dt in the same regime as the stable Soft Body scenes.
    const float Klin = 1500.0f;      // structural stretch stiffness
    const float KlinShear = 450.0f;  // diagonal shear stiffness
    const float clothZ = 5.0f;
    const float particleDensity = 12.0f;
    const float particleFriction = 0.6f;

    static Rigid *grid[W][D];
    for (int x = 0; x < W; x++)
    {
        for (int y = 0; y < D; y++)
        {
            float px = (x - (W - 1) * 0.5f) * spacing;
            float py = (y - (D - 1) * 0.5f) * spacing;
            grid[x][y] = Rigid::makeSphere(solver, radius, particleDensity, particleFriction, {px, py, clothZ});
        }
    }

    // Structural links: anchors meet at the midpoint between neighbors.
    for (int x = 1; x < W; x++)
        for (int y = 0; y < D; y++)
            new Joint(solver, grid[x - 1][y], grid[x][y], {half, 0, 0}, {-half, 0, 0}, Klin, 0.0f);
    for (int x = 0; x < W; x++)
        for (int y = 1; y < D; y++)
            new Joint(solver, grid[x][y - 1], grid[x][y], {0, half, 0}, {0, -half, 0}, Klin, 0.0f);

    // Shear links across both diagonals.
    for (int x = 1; x < W; x++)
    {
        for (int y = 1; y < D; y++)
        {
            new Joint(solver, grid[x - 1][y - 1], grid[x][y], {half, half, 0}, {-half, -half, 0}, KlinShear, 0.0f);
            new Joint(solver, grid[x - 1][y], grid[x][y - 1], {half, -half, 0}, {-half, half, 0}, KlinShear, 0.0f);
        }
    }

    // Pin the four corners to the world.
    const int cornerX[4] = {0, W - 1, 0, W - 1};
    const int cornerY[4] = {0, 0, D - 1, D - 1};
    for (int c = 0; c < 4; c++)
    {
        Rigid *corner = grid[cornerX[c]][cornerY[c]];
        new Joint(solver, 0, corner, corner->positionLin, {0, 0, 0}, INFINITY, 0.0f);
    }

    // Drop a few heavy spheres onto the sheet, low enough that the sheet
    // absorbs them instead of trampolining them around.
    const float dropRadius = 0.45f;
    const float dropDensity = 2.0f;
    const float3 drops[5] = {
        {0.0f, 0.0f, 6.2f},
        {-1.6f, -1.2f, 6.8f},
        {1.5f, -1.5f, 7.4f},
        {-1.3f, 1.6f, 8.0f},
        {1.2f, 1.3f, 8.6f}};
    for (int i = 0; i < 5; i++)
        Rigid::makeSphere(solver, dropRadius, dropDensity, 0.5f, drops[i]);
}

// Mesh import demo: the same torus triangle mesh run through the lattice
// importer twice — once soft (auto omega*dt stiffness), once rigid
// (infinite-stiffness joints) — dropped side by side.
static void sceneMeshTorus(Solver *solver)
{
    solver->clear();
    new Rigid(solver, {100, 100, 1}, 0.0f, 0.7f, {0, 0, 0});

    TriMesh torus;
    makeTorusMesh(torus, 1.0f, 0.45f, 28, 14);

    MeshLatticeParams soft;
    soft.spacing = 0.26f;
    buildMeshLattice(solver, torus, {-2.0f, 0.0f, 3.0f}, 1.0f, soft);

    MeshLatticeParams hard = soft;
    hard.stiffnessLin = INFINITY;
    hard.stiffnessAng = INFINITY;
    buildMeshLattice(solver, torus, {2.0f, 0.0f, 3.0f}, 1.0f, hard);
}

static void (*scenes[])(Solver *) = {
    sceneEmpty,
    sceneGround,
    sceneDynamicFriction,
    sceneStaticFriction,
    sceneFrictionTiltRamp,
    sceneConveyorBelt,
    sceneVibratoryPan,
    sceneMovingSurfaceCheck,
    scenePileSettleCheck,
    sceneMixedPile5000,
    sceneMixedPile20000,
    scenePyramid,
    sceneRope,
    sceneHeavyRope,
    sceneSpring,
    sceneSpringsRatio,
    sceneStack,
    sceneStackRatio,
    sceneSphereStack,
    sceneSphereRamp,
    sceneSphereFrictionRamp,
    sceneCapsuleStack,
    sceneCapsuleRamp,
    sceneCylinderStack,
    sceneCylinderRamp,
    sceneSpherePourOnCylinders,
    sceneSpherePour5000OnCylinders,
    sceneSpherePour20000OnCylinders,
    sceneSphereSphereContactProbe,
    sceneSphereCylinderContactProbe,
    sceneSphereCapsuleContactProbe,
    sceneSphereBoxContactProbe,
    sceneSphereRotatedCylinderContactProbe,
    sceneSphereRotatedCapsuleContactProbe,
    sceneSphereRotatedBoxContactProbe,
    sceneSphereDynamicRotatedCylinderContactProbe,
    sceneSphereDynamicRotatedCapsuleContactProbe,
    sceneSphereDynamicRotatedBoxContactProbe,
    sceneCapsuleCapsuleContactProbe,
    sceneCylinderCylinderContactProbe,
    sceneCapsuleCylinderContactProbe,
    sceneRotatedCapsuleCylinderContactProbe,
    sceneMixedPrimitiveContactProbe,
    sceneCapsuleBoxContactProbe,
    sceneCylinderBoxContactProbe,
    sceneBoxBoxContactProbe,
    sceneRotatedBoxBoxContactProbe,
    sceneBoxClusterContactProbe,
    sceneSphereOverlapStress,
    sceneNewtonsCradle,
    sceneSoftBody,
    sceneSoftBodyFine,
    sceneCloth,
    sceneMeshTorus,
    sceneBridge,
    sceneBreakable};

static const char *sceneNames[] = {
    "Empty",
    "Ground",
    "Dynamic Friction",
    "Static Friction",
    "Friction Tilt Ramp",
    "Conveyor Belt",
    "Vibratory Pan",
    "Moving Surface Check",
    "Pile Settle Check",
    "Mixed Pile 5000",
    "Mixed Pile 20000",
    "Pyramid",
    "Rope",
    "Heavy Rope",
    "Spring",
    "Spring Ratio",
    "Stack",
    "Stack Ratio",
    "Sphere Stack",
    "Sphere Ramp",
    "Sphere Friction Ramp",
    "Capsule Stack",
    "Capsule Ramp",
    "Cylinder Stack",
    "Cylinder Ramp",
    "Sphere Pour on Cylinders",
    "Sphere Pour 5000 on Cylinders",
    "Sphere Pour 20000 on Cylinders",
    "Sphere Sphere Contact Probe",
    "Sphere Cylinder Contact Probe",
    "Sphere Capsule Contact Probe",
    "Sphere Box Contact Probe",
    "Sphere Rotated Cylinder Contact Probe",
    "Sphere Rotated Capsule Contact Probe",
    "Sphere Rotated Box Contact Probe",
    "Sphere Dynamic Rotated Cylinder Contact Probe",
    "Sphere Dynamic Rotated Capsule Contact Probe",
    "Sphere Dynamic Rotated Box Contact Probe",
    "Capsule Capsule Contact Probe",
    "Cylinder Cylinder Contact Probe",
    "Capsule Cylinder Contact Probe",
    "Rotated Capsule Cylinder Contact Probe",
    "Mixed Primitive Contact Probe",
    "Capsule Box Contact Probe",
    "Cylinder Box Contact Probe",
    "Box Box Contact Probe",
    "Rotated Box Box Contact Probe",
    "Box Cluster Contact Probe",
    "Sphere Overlap Stress 300",
    "Newton's Cradle",
    "Soft Body",
    "Soft Body 8x8x8",
    "Cloth",
    "Mesh Torus Soft+Rigid",
    "Bridge",
    "Breakable"};

static const int sceneCount = 56;
