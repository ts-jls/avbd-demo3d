# AVBD Three.js Viewer

This viewer renders AVBD snapshots in a browser using three.js. It can run with built-in sample scenes, or connect to the native C++ app over `ws://127.0.0.1:8765` when the viewer bridge is enabled.

## Run The Viewer

```powershell
cd C:\code\avbd-demo3d\viewer
npm install
npm run dev -- --port 5173
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173).

## Build The Native Bridge

From `C:\code\avbd-demo3d`, configure and build with:

```powershell
cmd.exe /c "call ""C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"" && ""C:\Program Files\CMake\bin\cmake.exe"" -S . -B build-viewer-bridge-nmake -G ""NMake Makefiles"" -DCMAKE_BUILD_TYPE=Release -DAVBD_ENABLE_VIEWER_BRIDGE=ON && ""C:\Program Files\CMake\bin\cmake.exe"" --build build-viewer-bridge-nmake --config Release"
```

Then run:

```powershell
C:\code\avbd-demo3d\build-viewer-bridge-nmake\avbd_demo3d.exe
```

To run the simulation without the OpenGL debug window, launch the headless server instead:

```powershell
C:\code\avbd-demo3d\build-viewer-bridge-nmake\avbd_headless_server.exe --scene "Pyramid" --port 8765 --tick-rate 60
```

The browser viewer uses the same bridge URL and can control the headless server with scene load, pause/play, step, and reset commands.

## Run The GPU Headless Path

For the current playable GPU checkpoint, use the Dawn/WebGPU headless server with the resident async contact backend and binary snapshots:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run server:gpu
```

The launcher checks `127.0.0.1:8765` before using it. If that port is busy, it scans for the next available port and prints the matching viewer URL, for example `http://127.0.0.1:5173/?ws=...`.

In a second terminal, run the viewer:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run dev -- --port 5173
```

Useful launcher options:

```powershell
npm run server:gpu -- --scene "Sphere Pour 5000 on Cylinders"
npm run server:gpu -- --port 9000 --strict-port
npm run server:gpu -- --check-only
```

The default GPU launcher uses:

- physics backend: `webgpu-contact-resident-async`
- snapshot mode: `binary`
- tick rate: `60`

## Smoke Checks

Validate bundled sample snapshots:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:samples
```

Validate browser-test hooks and diagnostics DOM ids:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:contracts
```

After `npm run build`, validate the built viewer in headless Edge or Chrome:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:browser
```

By default this writes a screenshot to `C:\tmp\avbd-three-viewer-smoke.png`.
The smoke test asks Windows for free localhost ports before using them.

With the C++ app running and the viewer bridge enabled, validate browser rendering of live native snapshots:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:browser:native
```

For native scene coverage, launch the C++ app with a startup scene override before running the smoke:

```powershell
$env:AVBD_START_SCENE = "Sphere Pour on Cylinders"
C:\code\avbd-demo3d\build-viewer-bridge-nmake\avbd_demo3d.exe
```

Then in another terminal:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:browser:native -- --expect-shapes sphere,cylinder
```

Validate the native bridge after launching the C++ app:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:bridge
```

Validate binary snapshots and bridge backpressure (a stalled client must not
slow delivery to a healthy one, and gets dropped after a few seconds):

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:bridge:backpressure
```

Binary snapshots use protocol version 2 (documented in
`source/viewer_bridge.cpp`): a keyframe with the full 64-byte body records is
sent when the body set or any static field changes, and every other frame is a
pose frame carrying only position + rotation (28 bytes per body). The bridge
sends from its own thread with one pending snapshot per client, so a slow
viewer misses frames instead of stalling the simulation.

Validate the bridge's Origin check, paused streaming and `setDt` validation:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:bridge:hardening
```

The bridge accepts WebSocket connections only from pages served by this
machine (`localhost`, `127.0.0.1`, `[::1]`) and from clients that send no
`Origin` header. Set `AVBD_VIEWER_ALLOW_ORIGIN` to one exact origin (or `*`) to
serve the viewer from somewhere else. While the simulation is paused, snapshots
are sent only when a command changes the world or a new client connects.

## Sphere friction

Contacts that involve a sphere use Coulomb friction with coefficient
`sqrt(frictionA * frictionB)`, the same as box contacts. Imported meshes are
lattices of spheres, so this is also what gives them grip. Check the model
against closed-form sliding and rolling answers on a 45 degree ramp:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run check:sphere-friction
npm run check:sphere-friction:cpu
```

Things to know:

- A sphere on a static body also gets rolling resistance, a torque of
  `sphereRollingResistance * weight * radius` (default 0.02), so rolling
  spheres slow down and stop. The "Sphere Friction Ramp" scene sets it to zero.
- A body turns at most 1.5 rad per step (90 rad/s at 60 Hz). A sphere of
  radius r therefore rolls without slipping only up to `90 * r` m/s; faster
  than that it slides and friction slows it down.
- `--frictionless-spheres` on the server restores the old model (frictionless
  sphere contacts plus a post-step rolling blend) for comparison.

## Friction tilt ramp

The "Friction Tilt Ramp" scene is a flat ramp hinged along its low edge with
five boxes on it. Their friction coefficients against the ramp are 0.2, 0.4,
0.6, 0.8 and 1.0 (lowest y to highest), so they should start to slide at 11.3,
21.8, 31.0, 38.7 and 45 degrees. Load it in the viewer and a "Ramp" slider
appears; the readout shows the angle and `tan(angle)`, the coefficient below
which a box must slide. The same control is the bridge command
`{"type":"command","command":"rampAngle","value":<degrees>}`, accepted from 0
to 60.

The lift speeds up and slows down gently (at most 8 degrees per second, 4
degrees per second squared). The far edge of the ramp is 24 m from the hinge,
and a ramp that stops abruptly throws the boxes off it.

The check raises the ramp to 8, 17, 27 and 35 degrees and compares each box
with theory: held boxes must not creep, sliding boxes must accelerate at
`g (sin - mu cos)`:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run check:tilt-ramp
npm run check:tilt-ramp:cpu
```

## Moving surfaces: conveyor belt and vibrating pan

Two things let a surface move under what rests on it.

- **Surface velocity** (`Rigid::surfaceVelocity`, body-local): the body stays
  put and its surface runs, which is a conveyor belt. Contacts treat it as
  tangential travel of the surface each step; the normal part is ignored.
- **Driven static bodies**: a body with zero mass and a non-zero velocity moves
  exactly as told, and its contacts see that motion. This is the vibrating pan.

The "Conveyor Belt" scene is a level belt with side rails and a pile of mixed
boxes, cylinders and spheres. The "Vibratory Pan" scene is a walled pan that
shakes along a line tilted 25 degrees up from the direction of travel, the way
a vibratory feeder does. Loading either in the viewer adds sliders, which are
these bridge commands:

| Slider | Command | Value |
| --- | --- | --- |
| Belt | `beltSpeed` | metres per second, -4 to 4 |
| Shake | `vibrationFrequency` | hertz, 0 to 8 |
| Stroke | `vibrationAmplitude` | metres, 0 to 0.05 (the slider is in millimetres) |
| Friction | `surfaceFriction` | coefficient between the surface and the objects, 0 and up |

A command a scene has no use for is rejected. `surfaceFriction` changes the
belt or the pan floor only; friction between the objects themselves, and
against the rails and walls, stays as the scene set it.

At 60 steps per second a stroke is sampled 60 / frequency times per cycle, so
the 8 Hz limit leaves 7.5 samples per cycle. Simulating a real feeder's 25 to
60 Hz needs a smaller timestep (`dt` command) in proportion.

The check uses "Moving Surface Check", a belt and a pan that each carry five
boxes with friction 0.2 to 1.0. It starts the belt and checks that every box
speeds up at `mu g` and then rides at belt speed; then it starts the pan and
checks the stroke and frequency, and that every box travels as far in six
seconds as a one-dimensional Coulomb model driven by the pan's recorded motion:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run check:moving-surface
npm run check:moving-surface:cpu
```

## Cylinders and piles at rest

A cylinder touches other bodies with its real surface: two flat ends, a curved
side and the two rims between them.

- Flat end on a box face, a floor or another flat end: up to four points,
  fixed on the cylinder for as long as the whole end stays in contact, and
  held by friction the way a box face is.
- Side on a face: the two ends of the line of contact. Rim on a face: the
  lowest rim point.
- Against a sphere: the nearest point of the cylinder, so a sphere rests on a
  flat end and rolls off a rim.
- Edges, rims and sides meeting each other: one point along the direction of
  least overlap, or two where two straight features lie side by side.

Side and rim contacts are rolling contacts. They take a new contact point each
step, and rolling resistance (`sphereRollingResistance`, shared with spheres)
slows a cylinder that rolls on its side or rocks on a rim, and a sphere
turning against a box or a cylinder. Two spheres touching each other have none.

`Pile Settle Check` drops a mixed pile of 196 boxes, cylinders and spheres into
a bin and stands a row of cylinders beside it in resting poses: standing,
lying, stacked on centre and off centre, carrying a sphere or a box on a flat
end, and standing or lying on a box. The check passes when, 40 seconds in, the
typical pile body moves less than 5 mm in 4 seconds, no more than 12 pile
bodies move more than 50 mm, and every fixture is still where it was placed:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run check:pile-settle
npm run check:pile-settle:cpu
```

A deep pile is not perfectly still: a few bodies that lean on a single point
keep shifting by about a centimetre a second for a minute or more.

Validate that the GPU headless launcher starts and emits binary snapshots:

```powershell
cd C:\code\avbd-demo3d\viewer
npm run smoke:server:gpu
```

The viewer retries the bridge connection automatically, so it is fine to open the browser before launching the native app.
