# Comparison with the Newton physics engine

Written 2026-12-11 as input for roadmap decisions. Revisit when Newton ships a
major release or when our own feature set changes.

**How this was gathered:** from Newton's public documentation (versions 1.0 to
1.2) and the Isaac Lab guides. Newton was not installed or run, so nothing here
is a measured side-by-side result. Rows marked "not confirmed" are things the
docs did not settle.

## Summary

Newton already has the two largest items left on our roadmap: collision for
irregular meshes and GPU collision for every shape. Its GPU path is tied to
CUDA, so it is GPU-accelerated on NVIDIA hardware only. Our main reason to keep
building our own engine is that it runs on any GPU through WebGPU, including
Apple Silicon.

## Table

| | This project | Newton |
| --- | --- | --- |
| **Solver** | AVBD, written in C++ with WebGPU compute | Several solvers behind one Python API. `SolverVBD` uses AVBD for rigid bodies and VBD for particles. Also XPBD, MuJoCo (mujoco_warp), Featherstone, semi-implicit and implicit MPM |
| **GPU** | Any vendor (NVIDIA, AMD, Intel, Apple) through Dawn/WebGPU | NVIDIA only: CUDA through Warp, Turing-class GPU or newer. Other hardware falls back to CPU. macOS is CPU only |
| **Shapes** | Sphere, box, capsule, cylinder. Irregular meshes not done yet | Those primitives plus convex hulls, triangle meshes and SDF-based mesh contact. SDF collision requires CUDA |
| **Where collision runs** | Pair finding (broadphase) on CPU. Contacts between spheres, boxes and cylinders, in any combination, on GPU. Capsules still on CPU | Whole collision pipeline on GPU |
| **Conveyor belt** | Surface velocity on any static box, live speed slider | An Isaac Lab example sets a belt surface velocity with Newton's MuJoCo solver. Not confirmed for `SolverVBD` |
| **Vibrating pan** | Built in and covered by a check script | No ready-made feature found. A kinematic body driven from a script should work; not confirmed |
| **Friction** | Coulomb friction plus rolling resistance tuned so piles come to rest; adjustable live | Coulomb friction with per-shape coefficients and a smoothing threshold (`friction_epsilon`). Rolling resistance not checked |
| **Rigid contact model** | Hard contacts with adaptive penalty (AVBD) | Soft penalty contacts by default; a hard-contact option (`rigid_contact_hard`) was added in 1.2 |
| **Other physics** | Cloth and soft bodies | Cloth, soft bodies, joints and articulations, granular material (MPM) |
| **Maturity** | Small codebase with our own check scripts | 1.0 released at GTC 2026, about 1.2 at the time of writing. Backed by NVIDIA, Google DeepMind and Disney Research. Docs still warn that APIs change between releases |
| **Runtime** | Single native executable; no Python or CUDA stack | Python library on NVIDIA Warp |
| **Front end** | Headless server streaming to a three.js browser viewer | Its own desktop viewers. A browser front end would need a bridge |

## What this means for the roadmap

- **Any-GPU support is the differentiator.** Work that protects it has priority.
  We have only built and tested on Windows so far. Dawn has a Metal backend and
  the shaders are standard WGSL, but an Apple Silicon build has not been tried
  and should be verified before we call it supported.
- **Meshes are where we trail.** Sphere, box and cylinder contacts now run on the
  GPU in every combination; pair finding and capsules are still on the CPU. Newton's approach (convex hulls, SDF contact, a GPU
  collision pipeline) is a useful reference when we design mesh collision.
- **Belt, pan and pile settling are where we lead for our use case.** These are
  tuned and tested here. Newton's emphasis is robotics, not bulk material.
- **Very fine material may suit a different method.** Newton offers an MPM
  solver for granular material. If we ever need grain-scale product, simulating
  each grain as a rigid body may not be the right tool in either engine.

## Open questions

- How Newton's rigid AVBD behaves on dense resting piles (jitter, settling
  time) and how fast it is at our body counts. Answering this needs a machine
  with an NVIDIA GPU and about a day to rebuild the belt-pile scene.
- Whether `SolverVBD` supports surface velocity on static shapes.
- Whether Newton has rolling resistance.

## Sources

- Newton solver API: https://newton-physics.github.io/newton/api_solvers.html
- `SolverVBD` (1.2.0): https://newton-physics.github.io/newton/1.2.0/api/_generated/newton.solvers.SolverVBD.html
- Newton collisions: https://newton-physics.github.io/newton/1.2.0/concepts/collisions.html
- Newton installation: https://newton-physics.github.io/newton/1.2.0/guide/installation.html
- Newton compatibility: https://newton-physics.github.io/newton/stable/guide/compatibility.html
- Newton overview: https://newton-physics.github.io/newton/guide/overview.html
- Isaac Lab VBD tuning guide: https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_vbd.html
- Isaac Lab conveyors: https://isaac-sim.github.io/IsaacLab/main/source/how-to/conveyors.html
- NVIDIA Newton page: https://developer.nvidia.com/newton-physics
