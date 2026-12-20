# Walking shot

Open [kestrel.blend](kestrel.blend) in Blender 5.2. Frame 1 is the initial pose. Frames 2 through 202 are the 201 simulated states from [Sense250](../experiments/sense-250.npz), one per controller tick. The camera follows the pelvis. The robot has no animation cleanup or planted-foot constraints.

```sh
blender -b animation/kestrel.blend -o //renders/walk-#### -s 2 -e 202 -a
ffmpeg -framerate 50 -start_number 2 -i animation/renders/walk-%04d.png -pix_fmt yuv420p -c:v libx264 -crf 14 walk.mp4
```

The [README clip](../media/walk.mp4) uses the original Cycles frames at normal speed. The trim, cable dressing and head detailing are visual, not print specifications.
