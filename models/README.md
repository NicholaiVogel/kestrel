# Sense

Two CPU-loadable TorchScript policies from the same training run. `sense-250.pt` drives the README walk. `sense-225.pt` finished more held-out trials. See the [scaling data](../experiments/).

```python
import torch

actor = torch.jit.load('models/sense-250.pt', map_location='cpu').eval()
memory = torch.zeros(1, 64)
# Each tick: float32 batches of 184 motion, 98 sensor and 13 phase features.
# targets, memory = actor(motion, feedback, phase, memory)
```

Start a new episode with zero memory. The [replay](../simulation/walk.py) builds the inputs and advances the body at 20 ms intervals. Outputs are simulated motor targets in radians. Do not connect them directly to a physical robot.
