from boot import *

CLIP = "08_04"
a = source(CLIP)
q = a["q"]
vel = a["v"]
N = len(q) - 1
J = np.array([m.joint(k).id for k in names])
V = m.jnt_dofadr[J]
axis = torch.Tensor(m.jnt_axis[J])
width = np.array(
    [0.32, 0.32, 0.92, 1.15, 0.69, 0.69] * 2 + [0.85, 0.50, 0.84] * 2 + [0.65, 0.46]
)
lib.selected.argtypes = [ptr] * 5 + [ct.c_int]
lib.selected.restype = None

# Existing reset bank is used only for starting simulated episodes. Never alter the clip.
with np.load(D / "initial-states.npz") as bank:
    start_q, start_v, valid = bank["start_q"], bank["start_v"], bank["valid"]
phase = deepmimic_env.compute_phase_obs(torch.arange(N + 1, dtype=torch.float32) / N, 6)
idx = np.array([2, 5, 7, 9, 10])
target_p = a["pt"][:, idx] + q[:, None, :3]
unit = 0.1659 / 0.9


def quat_hinge(x):
    h = x.unsqueeze(-1) * 0.5
    return torch.cat([axis * h.sin(), h.cos()], dim=-1)


def reward_inputs(x, v, p):
    quat = torch.Tensor(x[:, 3:7]).roll(-1, 1)
    omega = deepmimic_env.torch_util.quat_rotate(quat, torch.Tensor(v[:, 3:6]))
    return (
        torch.Tensor(x[:, :3] / unit),
        quat,
        torch.Tensor(v[:, :3] / unit),
        omega,
        quat_hinge(torch.Tensor(x[:, phys])),
        torch.Tensor(v[:, V]),
        torch.Tensor(p / unit),
    )


ref = reward_inputs(q, vel, target_p)
weights = torch.ones(20)
criteria = yaml.safe_load(
    (P.parent / "vendor/MimicKit/data/envs/deepmimic_g1_env.yaml").read_text()
)
terms = ["pose", "vel", "root_pose", "root_vel", "key_pos"]
params = [
    criteria["reward_" + k + "_" + part] for part in ["w", "scale"] for k in terms
]


class Solo(base_env.BaseEnv):
    def __init__(self, n=96, threads=12, seed=81238):
        super().__init__(False)
        self.n = n
        lib.init(str(P.parent / "simulation/Inertial.xml").encode(), n, threads)
        self.rng = np.random.default_rng(seed)
        self.ni = np.arange(n, dtype=np.int32)
        self.x = np.zeros((n, 369))
        self.h = np.zeros((n, 117))
        self.z = np.zeros((n, 98))
        self.cfg = np.tile(nom, (n, 1))
        self.cfg[:, 14] = 0.0
        self.i = np.zeros(n, dtype=np.int64)
        self.q = np.tile(q0, (n, 1))
        self.v = np.zeros((n, 46))
        self._action_space = spaces.Box(
            (base - width).astype("f"), (base + width).astype("f")
        )
        self.training_start = 0.85
        self.reset_bins = np.zeros(N + 2, dtype=np.int64)
        self.mode0 = "cold"
        self.dead = np.zeros(n, bool)
        self.count = 0
        self.cost = np.zeros(n)
        self.stats = np.zeros(5)

    def get_num_envs(self):
        return self.n

    def reset(self, env_ids=None):
        e = self.ni if env_ids is None else env_ids.numpy().astype(np.int32)
        n = len(e)
        if n:
            k = np.zeros(n, dtype=int)
            use = np.zeros(n, bool)
            if self._mode == base_env.EnvMode.TRAIN:
                use = self.rng.random(n) < self.training_start
                k[use] = self.rng.choice(valid, size=use.sum())
                np.add.at(self.reset_bins, np.where(use, k + 1, 0), 1)
            elif self.mode0 == "moving":
                use[:] = True
            self.i[e] = k
            self.q[e] = q0
            self.v[e] = 0
            self.q[e[use]] = start_q[k[use]]
            self.v[e[use]] = start_v[k[use]]
            self.z[e] = 0
            self.dead[e] = False
            lib.selected(
                e.ctypes.data,
                self.cfg.ctypes.data,
                self.q.ctypes.data,
                self.v.ctypes.data,
                self.h.ctypes.data,
                n,
            )
        return self.obs(), {}

    def obs(self):
        raw = observation(a["score"][self.i], self.h, self.cfg[:, 9])
        return torch.cat([raw, phase[self.i]], 1)

    def step(self, action):
        assert not self.dead.any()
        cmd = np.ascontiguousarray(
            np.clip(action.numpy(), self._action_space.low, self._action_space.high),
            dtype=np.float64,
        )
        assert np.isfinite(cmd).all()
        self.cmd = cmd
        lib.tick(
            cmd.ctypes.data,
            self.z.ctypes.data,
            self.h.ctypes.data,
            self.x.ctypes.data,
            self.n,
        )
        self.i += 1
        self.count += self.n
        x = self.x
        pos = x[:, 97:211].reshape(-1, 38, 3)[:, ids]
        rot = x[:, 211:363].reshape(-1, 38, 4)[:, ids]
        pt = points(pos, rot)[:, idx]
        state = reward_inputs(x[:, :51], x[:, 51:97], pt)
        goal = [v[self.i] for v in ref]
        r = deepmimic_env.compute_reward(
            *state, *goal, weights, weights, True, True, *params
        )
        failed = self.z[:, 22] > 0
        # Only a real contact costs reward. No proximity rule, stance guidance or pose cutoff.
        z = self.z
        collision = z[:, 77] > 0
        self.cost = 0.35 * collision.astype(np.float32)
        self.raw = r.clone()
        r = r - torch.from_numpy(self.cost)
        self.stats += np.array(
            [
                collision.sum(),
                z[:, 78].sum(),
                z[:, 79].sum(),
                self.cost.sum(),
                (collision & ~failed & (self.i < N)).sum(),
            ]
        )
        ended = self.i >= N
        self.dead = failed | ended
        done = torch.from_numpy(
            np.where(
                failed,
                base_env.DoneFlags.FAIL.value,
                np.where(ended, base_env.DoneFlags.TIME.value, 0),
            ).astype("int32")
        )
        return self.obs(), r, done, {}
