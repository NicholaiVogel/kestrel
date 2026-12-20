# Walking in simulation

The [featured walk](../media/walk.mp4) is the complete standing start on CMU `08_04` at 250,085,376 training transitions. In 4.02 seconds the pelvis moved 406 mm forward and 47 mm sideways. No self-contact was detected. A separate [mesh check](clearance.csv) found no moving-part overlap above 0.002 mm³ at the 202 sampled poses. Other walks have shown ankle interference. This is not a continuous collision guarantee.

## Why six steps when the log says three?

The original detector required sustained load for 60 ms after touchdown. Rebounds and the end of the recording meant it counted only the right foot. [Millisecond telemetry](swings.csv) shows six alternating forward swings lasting 204 to 316 ms. The six are distinct from short rebounds under 80 ms. The sequence starts on the opposite foot from the reference and misses the strict timing test. The original scores remain in the logs.

## Scaling the same policy

| Checkpoint | Short balance trials | Practiced motions | Held-out motions | Additional walks |
| --- | ---: | ---: | ---: | ---: |
| 25M | 8/125 | 0/32 | 0/60 | 0/19 |
| 100M | 117/125 | 25/32 | 3/60 | 0/19 |
| 225M | 121/125 | 32/32 | 8/60 | 5/19 |
| 250M | 121/125 | 31/32 | 5/60 | 4/19 |

Counts mean the robot stayed upright through the test, not that it reproduced the walk. Motion trials stop at a fall, clip end or 4.02 s. Short trials use overlapping 1.44 s windows. These are checkpoints from one run, not independent seeds. The 225M checkpoint finished more held-out trials than 250M. Neither generalizes reliably.

[Scaling curve](scaling.csv) · [225M report](sense-225.json) · [250M report](sense-250.json)

The `q`, `cmd` and `z` arrays in the reference files store generalized positions, requested motor angles and diagnostics. `--check` uses the first two for regression testing after the simulation finishes.
