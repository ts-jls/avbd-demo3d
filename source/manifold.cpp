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

namespace
{
// A sphere's or capsule's contact point is wherever the normal meets its
// surface. A cylinder's is a fixed point of the body for the length of a step.
bool rollingContact(const Rigid *bodyA, const Rigid *bodyB, int featureKey)
{
    if (bodyA->shape.type == RIGID_SHAPE_SPHERE || bodyA->shape.type == RIGID_SHAPE_CAPSULE
        || bodyB->shape.type == RIGID_SHAPE_SPHERE || bodyB->shape.type == RIGID_SHAPE_CAPSULE)
        return true;
    bool cylinder = bodyA->shape.type == RIGID_SHAPE_CYLINDER || bodyB->shape.type == RIGID_SHAPE_CYLINDER;
    return cylinder && (featureKey & MANIFOLD_FEATURE_ROLLING) != 0;
}

// `stepStart` gives a cylinder's rolling contact (its side or a rim) the
// offset it had when the step began. The contact point belongs to the place
// where the surfaces meet, not to the turning body: carried round with the
// body, the normal force would land behind a rolling cylinder's centre and
// spin it faster every step.
float3 contactOffsetWorld(Rigid *body, float3 localOffset, const float3x3 &basis, bool bodyA, bool stepStart = false)
{
    if (body->shape.type == RIGID_SHAPE_SPHERE)
        return basis[0] * (bodyA ? -body->shape.radius : body->shape.radius);
    if (body->shape.type == RIGID_SHAPE_CAPSULE)
    {
        float3 axis = rotate(body->positionAng, float3{0.0f, 0.0f, 1.0f});
        float3 normal = basis[0];
        float3 normalLocal = rotate(conjugate(body->positionAng), normal);
        float centerZ = bodyA
            ? localOffset.z + normalLocal.z * body->shape.radius
            : localOffset.z - normalLocal.z * body->shape.radius;
        centerZ = clamp(centerZ, -body->shape.halfLength, body->shape.halfLength);
        float3 centerOffset = axis * centerZ;
        return centerOffset + normal * (bodyA ? -body->shape.radius : body->shape.radius);
    }
    if (stepStart && body->shape.type == RIGID_SHAPE_CYLINDER)
        return rotate(body->initialAng, localOffset);
    return rotate(body->positionAng, localOffset);
}

bool cylinderRollingContact(const Rigid *bodyA, const Rigid *bodyB, int featureKey)
{
    return (featureKey & MANIFOLD_FEATURE_ROLLING) != 0
        && (bodyA->shape.type == RIGID_SHAPE_CYLINDER || bodyB->shape.type == RIGID_SHAPE_CYLINDER);
}
}

Manifold::Manifold(Solver *solver, Rigid *bodyA, Rigid *bodyB)
    : Force(solver, bodyA, bodyB), numContacts(0)
{
    type = SIM_CONSTRAINT_MANIFOLD;
    solver->world.setForceType(denseId, SIM_CONSTRAINT_MANIFOLD);
}

bool Manifold::initialize()
{
    // Compute friction
    friction = sqrtf(bodyA->friction * bodyB->friction);
    bool sphereContact = bodyA->shape.type == RIGID_SHAPE_SPHERE || bodyB->shape.type == RIGID_SHAPE_SPHERE;
    if (sphereContact && !solver->sphereContactFriction)
        friction = 0.0f;
    // Sphere contacts with friction carry their tangential stiffness from
    // frame to frame but not the friction force. Stiffness can only resist
    // this step's sliding. A remembered force keeps pushing after a hard
    // impact has changed the motion, and with contact forces hundreds of
    // times a light sphere's weight that throws it out of the pile.
    bool carryFriction = sphereContact && solver->sphereContactFriction;

    // A running surface (conveyor belt) carries the contact along with it.
    float3 surfaceVelocity = rotate(bodyA->positionAng, bodyA->surfaceVelocity) - rotate(bodyB->positionAng, bodyB->surfaceVelocity);
    bool movingSurface = lengthSq(surfaceVelocity) > 0.0f;

    // Compute new contacts
    Contact newContacts[8] = {0};
    int newNumContacts = 0;
    const ExternalManifoldContact *externalContact = solver->findExternalManifoldContact(bodyA->denseId, bodyB->denseId);
    if (externalContact)
    {
        basis = externalContact->basis;
        newNumContacts = min(externalContact->numContacts, 8);
        for (int i = 0; i < newNumContacts; ++i)
            newContacts[i] = externalContact->contacts[i];
    }
    else
    {
        newNumContacts = collide(bodyA, bodyB, newContacts, basis);
    }

    surfaceShift = float3{0, 0, 0};
    if (movingSurface)
    {
        surfaceShift = basis * surfaceVelocity * solver->dt;
        surfaceShift[0] = 0.0f;
    }

    // Merge old contact data with new contacts
    for (int i = 0; i < newNumContacts; i++)
    {
        for (int j = 0; j < numContacts; j++)
        {
            if (newContacts[i].feature.key == contacts[j].feature.key)
            {
                float3 newRA = newContacts[i].rA;
                float3 newRB = newContacts[i].rB;
                bool refreshContactLocations = rollingContact(bodyA, bodyB, newContacts[i].feature.key);
                newContacts[i] = contacts[j];

                // If no static friction in last frame, use the new contact point locations.
                // On a running surface the old locations are a step behind
                // even when the contact sticks, so they are never kept.
                if (refreshContactLocations || movingSurface || !contacts[j].stick)
                {
                    newContacts[i].rA = newRA;
                    newContacts[i].rB = newRB;
                }
                if (carryFriction)
                {
                    newContacts[i].lambda[1] = 0.0f;
                    newContacts[i].lambda[2] = 0.0f;
                    newContacts[i].stick = false;
                }
                else if (refreshContactLocations)
                {
                    // A cylinder's side or rim keeps its tangential stiffness
                    // and drops the friction force, as a sphere does: a
                    // remembered force goes on pushing a body that rolls.
                    newContacts[i].lambda[1] = 0.0f;
                    newContacts[i].lambda[2] = 0.0f;
                    newContacts[i].stick = false;
                    if (bodyA->shape.type == RIGID_SHAPE_CAPSULE || bodyB->shape.type == RIGID_SHAPE_CAPSULE)
                    {
                        newContacts[i].penalty[1] = PENALTY_MIN;
                        newContacts[i].penalty[2] = PENALTY_MIN;
                    }
                }
                break;
            }
        }
    }

    // Copy new contacts to the manifold
    numContacts = newNumContacts;
    for (int i = 0; i < numContacts; i++)
        contacts[i] = newContacts[i];

    // Compute error at q- and update penalty and lambdas
    for (int i = 0; i < numContacts; i++)
    {
        // Error at q-
        float3 xA = bodyA->positionLin + contactOffsetWorld(bodyA, contacts[i].rA, basis, true);
        float3 xB = bodyB->positionLin + contactOffsetWorld(bodyB, contacts[i].rB, basis, false);
        contacts[i].C0 = basis * (xA - xB) + float3{COLLISION_MARGIN, 0, 0};

        // Warmstart the dual variables and penalty parameters (Eq. 19)
        // Penalty is safely clamped to a minimum and maximum value
        contacts[i].lambda = contacts[i].lambda * solver->alpha * solver->gamma;
        contacts[i].penalty = clamp(contacts[i].penalty * solver->gamma, PENALTY_MIN, PENALTY_MAX);
    }

    return numContacts > 0;
}

void Manifold::updatePrimal(Rigid *body, float alpha, float3x3 &lhsLin, float3x3 &lhsAng, float3x3 &lhsCross, float3 &rhsLin, float3 &rhsAng)
{
    float3 dqALin = bodyA->positionLin - bodyA->initialLin;
    float3 dqAAng = bodyA->positionAng - bodyA->initialAng;
    float3 dqBLin = bodyB->positionLin - bodyB->initialLin;
    float3 dqBAng = bodyB->positionAng - bodyB->initialAng;

    for (int i = 0; i < numContacts; i++)
    {
        bool stepStart = cylinderRollingContact(bodyA, bodyB, contacts[i].feature.key);
        float3 rAWorld = contactOffsetWorld(bodyA, contacts[i].rA, basis, true, stepStart);
        float3 rBWorld = contactOffsetWorld(bodyB, contacts[i].rB, basis, false, stepStart);

        // Compute the Taylor series approximation of the constraint function C(x) (Sec 4)
        float3x3 jALin = basis;
        float3x3 jBLin = -basis;
        float3x3 jAAng = float3x3{cross(rAWorld, jALin[0]), cross(rAWorld, jALin[1]), cross(rAWorld, jALin[2])};
        float3x3 jBAng = float3x3{cross(rBWorld, jBLin[0]), cross(rBWorld, jBLin[1]), cross(rBWorld, jBLin[2])};

        float3x3 K = diagonal(contacts[i].penalty.x, contacts[i].penalty.y, contacts[i].penalty.z);
        float3 C = contacts[i].C0 * (1 - alpha) + jALin * dqALin + jBLin * dqBLin + jAAng * dqAAng + jBAng * dqBAng + surfaceShift;

        // Compute force
        float3 F = K * C + contacts[i].lambda;

        // Clamp normal force
        F[0] = min(F[0], 0.0f);

        // Clamp norm of friction forces to achieve a friction cone
        float bounds = fabsf(F[0]) * friction;
        float frictionScale = length(float2{F[1], F[2]});
        if (frictionScale > bounds && frictionScale > 0)
        {
            F[1] *= bounds / frictionScale;
            F[2] *= bounds / frictionScale;

            // A sliding contact's friction force is capped at the cone, so
            // its stiffness is the capped force over the same displacement.
            // Stamping the full penalty would resist the very motion that the
            // capped force is meant to produce, and kinetic friction all but
            // vanishes once the penalty has grown. PENALTY_MIN stays as the
            // floor it has always been.
            float slide = bounds / frictionScale;
            K = diagonal(contacts[i].penalty.x,
                         max(contacts[i].penalty.y * slide, min(contacts[i].penalty.y, PENALTY_MIN)),
                         max(contacts[i].penalty.z * slide, min(contacts[i].penalty.z, PENALTY_MIN)));
        }

        // Choose jacobian depending on input body
        float3x3 jLin = body == bodyA ? jALin : jBLin;
        float3x3 jAng = body == bodyA ? jAAng : jBAng;

        // Stamp into LHS
        float3x3 jLinT = transpose(jLin);
        float3x3 jAngT = transpose(jAng);
        float3x3 jAngTk = jAngT * K;

        lhsLin += jLinT * K * jLin;
        lhsAng += jAngTk * jAng;
        lhsCross += jAngTk * jLin;

        // Stamp into RHS
        rhsLin += jLinT * F;
        rhsAng += jAngT * F;
    }
}

void Manifold::updateDual(float alpha)
{
    float3 dqALin = bodyA->positionLin - bodyA->initialLin;
    float3 dqAAng = bodyA->positionAng - bodyA->initialAng;
    float3 dqBLin = bodyB->positionLin - bodyB->initialLin;
    float3 dqBAng = bodyB->positionAng - bodyB->initialAng;

    for (int i = 0; i < numContacts; i++)
    {
        bool stepStart = cylinderRollingContact(bodyA, bodyB, contacts[i].feature.key);
        float3 rAWorld = contactOffsetWorld(bodyA, contacts[i].rA, basis, true, stepStart);
        float3 rBWorld = contactOffsetWorld(bodyB, contacts[i].rB, basis, false, stepStart);

        // Compute the Taylor series approximation of the constraint function C(x) (Sec 4)
        float3x3 jALin = basis;
        float3x3 jBLin = -basis;
        float3x3 jAAng = float3x3{cross(rAWorld, jALin[0]), cross(rAWorld, jALin[1]), cross(rAWorld, jALin[2])};
        float3x3 jBAng = float3x3{cross(rBWorld, jBLin[0]), cross(rBWorld, jBLin[1]), cross(rBWorld, jBLin[2])};

        float3x3 K = diagonal(contacts[i].penalty.x, contacts[i].penalty.y, contacts[i].penalty.z);
        float3 C = contacts[i].C0 * (1 - alpha) + jALin * dqALin + jBLin * dqBLin + jAAng * dqAAng + jBAng * dqBAng + surfaceShift;

        // Compute force
        float3 F = K * C + contacts[i].lambda;

        // Clamp normal force
        F[0] = min(F[0], 0.0f);

        // Clamp norm of friction forces to achieve a friction cone
        float bounds = fabsf(F[0]) * friction;
        float frictionScale = length(float2{F[1], F[2]});
        if (frictionScale > bounds && frictionScale > 0)
        {
            F[1] *= bounds / frictionScale;
            F[2] *= bounds / frictionScale;
        }

        // Store updated force
        contacts[i].lambda = F;

        // Update the penalty parameter and clamp to material stiffness if we are within the force bounds (Eq. 16)
        if (F[0] < 0)
            contacts[i].penalty[0] = min(contacts[i].penalty[0] + solver->betaLin * fabsf(C[0]), PENALTY_MAX);
        if (frictionScale <= bounds)
        {
            contacts[i].penalty[1] = min(contacts[i].penalty[1] + solver->betaLin * fabsf(C[1]), PENALTY_MAX);
            contacts[i].penalty[2] = min(contacts[i].penalty[2] + solver->betaLin * fabsf(C[2]), PENALTY_MAX);
            contacts[i].stick = length(float2{C[1], C[2]}) < STICK_THRESH;
        }
        else
        {
            // Sliding. A contact that stuck earlier must let go of the place
            // it stuck at, or that place pulls on it for as long as it slides.
            contacts[i].stick = false;
        }
    }
}
