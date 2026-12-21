<h1 align="center">Kestrel</h1>

<p align="center">A 3D-printable humanoid learning to walk in simulation.</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/NicholaiVogel/kestrel/main/media/walk.mp4"><img src="media/walk.gif" width="412" alt="Kestrel taking six alternating steps on a test strip"></a>
</p>

<p align="center"><a href="https://kestrel-lab.pages.dev/?drive=1">Drive Kestrel</a> · <a href="https://kestrel-lab.pages.dev/">Motion lab</a> · <a href="https://raw.githubusercontent.com/NicholaiVogel/kestrel/main/media/walk.mp4">Watch at 50 fps</a> · <a href="simulation/">Run locally</a> · <a href="hardware/fit/Start-here.md">Print the fit kit</a></p>

[One 11](https://kestrel-lab.pages.dev/?drive=1&model=11) is a balance pilot, not a walker. It uses the same single recurrent transformer as [One 10](https://kestrel-lab.pages.dev/?drive=1&model=10). [Curriculum and measurements](training/COMMAND11.md).

[Fuse 09](https://kestrel-lab.pages.dev/?drive=1&model=09) trains with unannounced servo outages. Under Environment, disable a channel or cut power to two at a time. It beat the matched retraining control but not Omni 08 overall. [Paired results](training/COMMAND09.md).

[Omni 08](https://kestrel-lab.pages.dev/?drive=1&model=08) is an experimental recurrent controller with three independent command axes. Try **Hunt** for adaptive shoves, or **N** for an arcade shockwave. Not all directions work. [Methods and failures](training/COMMAND08.md).

[Storm 07](https://kestrel-lab.pages.dev/?drive=1&model=07) is the separate stress lab. Try rapid reversals, ice patches and changing gusts. It accepts independent movement requests but does not yet reliably execute them. [Training and results](training/COMMAND07.md).

In drive mode, press **Space** to start. Hold **W** to walk, add **A** or **D** to steer, and release **W** to request a stop. Or zoom out and **Shift-click** the floor ahead to set a waypoint. The network controls all 20 motors from live feedback and velocity commands, without a motion clip. The learned brake can finish a step for up to 320 ms after release. Space pauses physics immediately. [One-minute walks and stopping tests](training/COMMAND06.md).

Six steps, 406 mm, 4.02 seconds. A recurrent network drives 20 servos from motion capture, joint feedback, an IMU and foot pressure. MuJoCo simulates the mechanics at 1 kHz. Blender renders the resulting poses.

Kestrel is designed around MG90-class servos and a Raspberry Pi 3B+. The walk is simulated. The hardware is ready for unpowered fit tests, not powered use.

[Hardware](hardware/) · [Training](training/) · [Results](experiments/) · [Viewer](viewer/) · [Blender scene](animation/) · [MIT](LICENSE) · [Credits](NOTICE.md)
