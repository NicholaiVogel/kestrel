# [Kestrel Live Lab](https://kestrel-lab.pages.dev/)

[Fuse 09](https://kestrel-lab.pages.dev/?drive=1&model=09) is opt-in. Choose Walk, then Space. In Environment → Servo outage choose one joint for an immediate cut, or a seeded shuffle of one or two channels. Shuffle starts after 1.2 s of simulation and repeats every 1.7 s for finite cuts. Until restored holds the first set off. Select All powered to restore, or Defaults to clear environment settings. Reset rewinds the test, including the shuffle, without clearing the selection. Other drive policies have the same controls. [Results and limits](../training/COMMAND09.md).

[Omni 08](https://kestrel-lab.pages.dev/?drive=1&model=08) uses the same WASD and Q/E requests as 07, with a fully trainable recurrent core. Request ≠ achieved motion. Try W+Q and W+E, then release W to see how much a pivot drifts. **Hunt** requests forward motion and uses the current foot loads to time escalating pushes, with brief grip changes. A movement key takes over. **N** or the orange hazard icon queues a cartoon blast in any mode. Start or resume with Space. Physics, animation and the cooldown share simulation time. R clears the effect and resets the robot. The model has no breakable joints or blast damage model. [Results](../training/COMMAND08.md).

[Storm 07](https://kestrel-lab.pages.dev/?drive=1&model=07) is an opt-in experiment. W/S request forward/reverse, A/D lateral movement and Q/E yaw. The left stick requests translation and the right stick requests yaw, with discrete levels. Space pauses and R resets. Pick **Manual · gusts + changing grip** to control the robot during the disturbances. Key spam, ice patch and combined stress presets run repeatable 8 s programs. A movement key takes over from automatic playback. The force and friction overlay reports active overrides, not the base sliders. Reset restarts a program, never an automatic rescue. The network frequently walks forward on lateral and reverse requests and can fall. [Details and comparison](../training/COMMAND07.md).

[Drive Kestrel](https://kestrel-lab.pages.dev/?drive=1) uses a separate recurrent policy with no reference clip. Press Space, hold W and add A or D to steer. Release W to request idle. You can also use the drive preset selector, or press up and angle left or right on a standard gamepad's left stick or D-pad. Input is discrete, not proportional. The preset remains active after you release the controls, so leave it on Idle for keyboard or gamepad use. Switching between drive and motion modes loads a fresh simulation.

Command 06 waits for a learned transition to idle when you release W. It may keep requesting forward motion for up to 16 ticks (320 ms). This is not an emergency stop: pause physics with Space. The braking decision runs on CPU from current sensor inputs; the recurrent motor network runs on WebGPU or CPU. For comparison, [drive 05](https://kestrel-lab.pages.dev/?drive=1&model=05).

Both 05 and 06 accept a waypoint. In Orbit, zoom out and Shift-click the floor about 0.5 m ahead along the ruler. Press Space if paused. The orange ring marks the 80 mm stopping radius. Escape clears it; manual drive input takes over. A target behind the requested heading asks for idle, not a turn in place. Kestrel can overshoot or fall while braking. No automatic reset or get-up. [Results](../training/COMMAND06.md) · [Drive Command 04](https://kestrel-lab.pages.dev/?drive=1&model=04).

The lab opens at rest. Press `Space` to start, pause or resume. `S` stops in place. `.` advances 20 ms. Only `R` (Reset) returns the robot to the starting pose and clears elapsed time. Your environment settings stay in effect.

Drag to orbit, scroll to zoom, or use `F` to recenter. Choose Push or Ball and click a body part. `B` throws a ball at the torso. A disturbance applied while stopped or paused takes effect on the next step, without starting the clock.

The browser loads Kestrel's model, not a video or a stream of prerecorded poses. A dedicated browser worker runs MuJoCo in WebAssembly. WebGPU runs the selected controller. A JavaScript CPU implementation takes over if GPU inference is unavailable or fails its numerical check. Three.js draws the body transforms using geometry from the Blender scene.

```sh
cd viewer
npm ci
npm run dev
```

Open `http://127.0.0.1:4141`. Use `npm test` for the inference vectors and closed-loop checks. `npm run build` emits a static `dist/` suitable for Pages. Serve over HTTPS or loopback for WebGPU. No backend, sign-in, GPU server or telemetry service is required.

The ten checkpoints span 25M to 250M steps. The motion picker includes 32 practiced requests and eight labeled **Unseen** clips from held-out subjects. The clock shows elapsed simulation time. The thin bar below it shows progress through the selected reference. At the end of that recording, only the reference repeats. Physics, sensors, actuator heat and recurrent memory keep evolving, even after a fall. Repeating the input does not guarantee a seamless gait or teach the network to stand back up.

Switching clips starts the new reference at its first frame. Switching checkpoints gives the new network fresh recurrent memory. Neither changes the physical pose or rewinds time. Pause before switching for a precise handoff, or reset explicitly for a fresh comparison.

`node tests/sweep.mjs` is a separate finite benchmark that scores each pair up to the first fall or end of the reference. With Python Playwright and Chrome installed, run `python tests/continuous.py` against the running dev server to test continuous operation.

## Try this

1. Start the slow walk with Sense250. For a comparison, reset and try 25M, then 225M on the same floor.
2. Watch the left and right foot loads. Slow to quarter speed before pushing the torso or launching a ball. The model may fall very quickly.
3. Change friction while a foot is in the air, or change gravity after a fall and watch how the controller responds.

Gravity is in m/s². Wind is a constant lateral force in newtons at the root, not a fluid simulation. The flat surface presets change the friction coefficient and appearance, not floor compliance. A shove applies the selected impulse over 60 ms. A ball is a 32 g sphere of radius 24 mm with the selected initial momentum; contact determines how much transfers to the robot. The collision model is simpler than the visible mesh. The side push acts on the torso.

Each 50 Hz decision reads fresh feedback from the previous 20 integration steps. The robot uses modeled IMU latency, sole cells, servo limits and torque-speed behavior. Different math kernels can produce different trajectories. The trajectories aren't hardware predictions.

## Assets

`tools/export.py` converts the public TorchScript policies and motion bank to bare float32 arrays. Optional `--checkpoints` points at the training export directory with `<step>/actor.pt` files. Earlier checkpoints are included as ready-to-use binary weights. `tools/mesh.py` runs in Blender with `animation/kestrel.blend` open at reset; follow with `node tools/pack.mjs` in `viewer/` to simplify and pack the rigid links. Copy `simulation/Inertial.xml` to `public/robot.xml` when changing physics. Render geometry never enters the solver.

Original work: [MIT](../LICENSE). Motion data: CMU Graphics Lab, [credits](../NOTICE.md). Distributed libraries: [MuJoCo](public/MUJOCO-LICENSE.txt), [third-party notices](public/MUJOCO-THIRD-PARTY.txt) and [Three.js](public/THREE-LICENSE.txt).
