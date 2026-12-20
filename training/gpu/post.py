"""Fresh Direct RL from the frozen multi-clip supervised actor; never load old PPO state."""

from learn import (
    Loop,
    headroom,
    cpuopt,
    optimizer,
    torch,
    G,
    load,
    save,
    dump,
    S,
    P,
    D,
    Q,
    make,
    fingerprint,
    time,
    json,
    np,
    fcntl,
)
import math, sys

WORLDS = 3072
BATCH = WORLDS * 32
GOAL = 25000000
LIMIT = math.ceil(GOAL / BATCH)
NAME = "post25"
