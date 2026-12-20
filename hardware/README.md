# Mechanical design

Start with the [fit sequence](fit/Start-here.md) and [print list](fit/print-list.csv). The seven 3MF trays contain 33 parts. The [loose STLs](fit/solids/) also include two cut-stock references. Units are millimeters. The 3MFs contain placements, not printer profiles.

| Assembly | Drives | Mechanism |
| :--- | ---: | :--- |
| Legs | 12 | Three-axis hips, crank knees, paired ankle pushrods |
| Arms | 6 | Shoulder swing and raise, elbow flexion |
| Head | 2 | Pan and tilt |

[Actuator map](docs/actuators.csv) · [Assembly and mass ledger](docs/assembly.csv) · [Harness clearances](docs/Harness.md)

The model weighs 706 g including mass allowances. Stock solids represent space and inertia, not parts to print. The design reserves space for a Pi and a 59 × 31 × 17 mm battery gauge. The foot sensors, joint feedback, power rails and wiring are design assumptions. The controller expects measurements that ordinary hobby servos do not supply on their command leads.

## Rebuild

From this directory, in a Python 3.12 environment:

```sh
python -m pip install -r requirements.txt
python sim/rig.py
python cad/plate.py
```

`rig.py` rebuilds the assembly ledger and mechanical model from the saved geometry. `plate.py` exports the plates and checks the meshes. `cad/head.py` and `refs/` contain the procedural design and its earlier subassemblies. `sim/Atlas.xml` is the mechanical reference. The learned controller runs on [Inertial.xml](../simulation/Inertial.xml), which adds sensing and collision geometry.

Use these files for unpowered fit checks. Bearing retention, ankle interference, servo loads and the electrical system need physical validation before powered use.
