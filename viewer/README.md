# [Kestrel Live Lab](https://kestrel-lab.pages.dev/)

Drag to orbit, scroll to zoom, or choose Push or Ball and click a body part. Press `Space` to pause, `.` to advance 20 ms, `R` to reset, `F` to recenter and `B` to throw a ball at the torso.

A live, client-side experiment. The browser loads Kestrel's model, not a video or a stream of prerecorded poses. A dedicated browser worker runs MuJoCo in WebAssembly. A WebGPU compute shader runs the three attention passes, recurrent cell and motor readout. A JavaScript CPU implementation takes over if GPU inference is unavailable or fails its numerical check. Three.js draws the body transforms using geometry from the Blender scene.

```sh
cd viewer
npm ci
npm run dev
```

Open `http://127.0.0.1:4141`. Use `npm test` for the inference vectors and closed-loop checks. `npm run build` emits a static `dist/` suitable for Pages. Serve over HTTPS or loopback for WebGPU. No backend, sign-in, GPU server or telemetry service is required.

The ten checkpoints span 25M to 250M steps. The motion picker includes 32 practiced requests and eight labeled **Unseen** clips from held-out subjects. Each request uses up to the first 4.02 seconds. `node tests/sweep.mjs` runs all checkpoint and motion pairs in Node with the CPU actor.

## Try this

1. Run the slow walk with Sense250. Switch to 25M, then 225M, without changing the floor.
2. Watch the left and right foot loads. Slow to quarter speed before pushing the torso or launching a ball. The model may fall very quickly.
3. Change friction while a foot is in the air, or change gravity halfway through the trial. Reset to rerun with the current conditions.

Gravity is in m/s². Wind is a constant lateral force in newtons at the root, not a fluid simulation. The flat surface presets change the friction coefficient and appearance, not floor compliance. A shove applies the selected impulse over 60 ms. A ball is a 32 g sphere of radius 24 mm with the selected initial momentum; contact determines how much transfers to the robot. The collision model is simpler than the visible mesh. The side push acts on the torso. The loop restarts from rest on completion or fall. It does not synthesize continuous walking or steering.

Each 50 Hz decision reads fresh feedback from the previous 20 integration steps. The robot uses modeled IMU latency, sole cells, servo limits and torque-speed behavior. Different math kernels can produce different trajectories. The trajectories aren't hardware predictions.

## Assets

`tools/export.py` converts the public TorchScript policies and motion bank to bare float32 arrays. Optional `--checkpoints` points at the training export directory with `<step>/actor.pt` files. Earlier checkpoints are included as ready-to-use binary weights. `tools/mesh.py` runs in Blender with `animation/kestrel.blend` open at reset; follow with `node tools/pack.mjs` in `viewer/` to simplify and pack the rigid links. Copy `simulation/Inertial.xml` to `public/robot.xml` when changing physics. Render geometry never enters the solver.

Original work: [MIT](../LICENSE). Motion data: CMU Graphics Lab, [credits](../NOTICE.md). Distributed libraries: [MuJoCo](public/MUJOCO-LICENSE.txt), [third-party notices](public/MUJOCO-THIRD-PARTY.txt) and [Three.js](public/THREE-LICENSE.txt).
