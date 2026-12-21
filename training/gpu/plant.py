"""Direct nominal robot in batched MuJoCo Warp. Full state stays on CUDA."""

from setup_gpu import *
from kernels import drives, taps, sensors


def ft(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def it(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.long)


class Plant:
    def __init__(self, n, factory=model, rows=192):
        self.n = n
        self.gravity = ft([0.0, 0.0, 9.81])
        cpu, self.m = factory()
        self.cpu = cpu
        assert self.m.opt.cone == 1
        # Keep the original channel numbering even when an entire subtree is absent.
        ports = np.array([m.actuator(cpu.actuator(i).name).id for i in range(cpu.nu)])
        self.present = ft(np.isin(np.arange(20), ports))
        self.ports = it(ports)
        qmap = np.zeros(20, dtype=int)
        vmap = qmap.copy()
        joint = cpu.actuator_trnid[:, 0]
        qmap[ports] = cpu.jnt_qposadr[joint]
        vmap[ports] = cpu.jnt_dofadr[joint]
        assert cpu.nu == 14 or (np.array_equal(qmap, qa) and np.array_equal(vmap, va))
        qidx = []
        vidx = []
        for i in range(cpu.njnt):
            original = m.joint(cpu.joint(i).name).id
            for src, dst in [(m.jnt_qposadr, qidx), (m.jnt_dofadr, vidx)]:
                end = (
                    src[original + 1]
                    if original + 1 < m.njnt
                    else (m.nq if dst is qidx else m.nv)
                )
                dst.extend(range(src[original], end))
        self.vidx = it(vidx)
        self.qidx = it(qidx)
        self.d = d0 = mw.make_data(cpu, nworld=n, nconmax=32, njmax=rows)
        self.pos, self.vel, self.xpos, self.xquat = [
            wp.to_torch(v) for v in (d0.qpos, d0.qvel, d0.xpos, d0.xquat)
        ]
        self.qid = it(qmap)
        self.vid = it(vmap)
        self.j = it(phys)
        self.vj = it(V)
        self.axis = axis.cuda()
        self.base = ft(base)
        self.low = ft((base - width).astype("f"))
        self.high = ft((base + width).astype("f"))
        joint = m.actuator_trnid[:, 0]
        limit = m.jnt_limited[joint].astype(bool)
        lo, hi = m.jnt_range[joint].T
        self.lo = torch.maximum(self.low, ft(np.where(limit, lo, -np.inf)))
        self.hi = torch.minimum(self.high, ft(np.where(limit, hi, np.inf)))
        self.key = it(np.array(ids)[idx])
        self.local = ft(anchors[idx])
        self.refs = [el.cuda() for el in ref]
        self.weights = weights.cuda()
        self.score = ft(a["score"])
        self.clock = phase.cuda()
        self.bankq = ft(np.vstack([q0, start_q])[:, qidx])
        self.bankv = ft(np.vstack([np.zeros(46), start_v])[:, vidx])
        self.valid = it(valid)
        self.i = torch.zeros(n, dtype=torch.long, device="cuda")
        self.zero = torch.zeros((n, 1), device="cuda")
        self.all = torch.ones(n, device="cuda", dtype=torch.bool)
        self.arr = []

        def alloc(key, shape, dtype=wp.float32):
            arr = wp.zeros(shape, dtype=dtype)
            setattr(self, key, wp.to_torch(arr))
            self.arr.append(arr)
            return arr

        cmd = alloc("cmd", (n, 20))
        f = alloc("filtered", (n, 20))
        temp = alloc("temp", (n, 20))
        availability = alloc("availability", (n, 20))
        self.availability.fill_(1.0)
        imu = alloc("imu", (n, 22))
        sole = alloc("sole", (n, 24))
        flags = alloc("contacts", (n, 8))
        self.flags = self.contacts[:, :6]
        counter = alloc("counter", n, wp.int32)
        over = alloc("over", n, wp.int32)
        pmap = np.full(cpu.ngeom, -1, dtype=np.int32)
        # World geometry inserted for terrain can shift every robot geom ID.
        for i, k in enumerate(pads):
            g = mj.mj_name2id(cpu, mj.mjtObj.mjOBJ_GEOM, m.geom(k).name)
            if g >= 0:
                pmap[g] = i
        for name in ["Rarm_lower-hull", "Larm_lower-hull"]:
            pmap[cpu.geom(name).id] = -2
        pmap[cpu.geom("root-hull").id] = -3
        qi, vi, b, pad, channels = [
            wp.array(np.asarray(t, dtype=np.int32), dtype=wp.int32)
            for t in (qmap, vmap, cpu.geom_bodyid, pmap, ports)
        ]
        self.arr.extend((qi, vi, b, pad, channels))
        c = d0.contact
        mask = alloc("mask", n, wp.bool)

        def sub():
            wp.launch(
                drives,
                n,
                inputs=[
                    d0.qpos,
                    d0.qvel,
                    qi,
                    vi,
                    channels,
                    cmd,
                    f,
                    temp,
                    availability,
                    d0.ctrl,
                ],
            )
            mw.step(self.m, d0)
            wp.launch(
                taps,
                d0.naconmax,
                inputs=[
                    d0.nacon,
                    c.worldid,
                    c.geom,
                    c.pos,
                    c.efc_address,
                    d0.efc.force,
                    b,
                    pad,
                    d0.xpos,
                    d0.xquat,
                    sole,
                    flags,
                ],
            )
            wp.launch(
                sensors,
                n,
                inputs=[
                    d0.sensordata,
                    imu,
                    sole,
                    counter,
                    d0.overflow,
                    d0.nefc,
                    d0.nacon,
                    d0.naconmax,
                    d0.njmax,
                    over,
                ],
            )

        self.pos.copy_(self.bankq[0])
        self.cmd.copy_(self.base)
        self.filtered.copy_(self.base)
        self.imu[:, 0] = 1.0
        sub()
        mw.kinematics(self.m, d0)
        self.mask.fill_(True)
        mw.reset_data(self.m, d0, mask)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            sub()
        self.step_graph = cap.graph
        with wp.ScopedCapture() as cap:
            mw.kinematics(self.m, d0)
        self.fk_graph = cap.graph
        with wp.ScopedCapture() as cap:
            mw.reset_data(self.m, d0, mask)
        self.reset_graph = cap.graph
        self.set(-torch.ones_like(self.i))
        self.over.zero_()

    def set(self, start, mask=None):
        # -1 = stationary. 0..N = frozen mocap reset bank, not a pose edit to the animation.
        if mask is None:
            mask = self.all
        self.mask.copy_(mask)
        wp.capture_launch(self.reset_graph)
        self.i.copy_(torch.where(mask, start.clamp_min(0), self.i))
        col = mask[:, None]
        self.pos.copy_(torch.where(col, self.bankq[start + 1], self.pos))
        self.vel.copy_(torch.where(col, self.bankv[start + 1], self.vel))
        self.cmd.copy_(torch.where(col, self.pos[:, self.qid], self.cmd))
        self.filtered.copy_(torch.where(col, self.cmd, self.filtered))
        self.counter.masked_fill_(mask, 0)
        self.availability.masked_fill_(col, 1.0)
        for val in (self.temp, self.imu, self.sole, self.contacts):
            val.masked_fill_(col, 0.0)
        self.imu[:, :4].copy_(torch.where(col, self.pos[:, 3:7], self.imu[:, :4]))
        self.imu[:, 9].masked_fill_(mask, 9.81)
        self.imu[:, 15].masked_fill_(mask, 9.81)

    def obs(self):
        s = torch.cat(
            (
                (self.pos[:, self.qid] - self.base) * 2,
                self.vel[:, self.vid] * 0.14,
                (self.cmd - self.base) * 2,
                self.temp * 2,
                self.imu[:, 1:4] * 8,
                self.imu[:, 4:7] * 0.35,
                (self.imu[:, 7:10] - self.gravity) * 0.07,
                self.sole[:, :8] * 0.45,
                self.zero,
            ),
            1,
        )
        return torch.cat(
            (self.score[self.i].clamp(-5, 5), s.clamp(-5, 5), self.clock[self.i]), 1
        )

    def tick(self, action):
        self.contacts.zero_()
        self.cmd.add_((action.clamp(self.lo, self.hi) - self.cmd).clamp(-0.142, 0.142))
        for _ in range(20):
            wp.capture_launch(self.step_graph)
        wp.capture_launch(self.fk_graph)
        self.i.add_(1)

    def reward(self):
        xyz = self.xpos[:, self.key]
        rot = self.xquat[:, self.key]
        v = rot[:, :, 1:]
        p = torch.linalg.cross(v, self.local.expand_as(v))
        pt = xyz + self.local + 2 * (rot[:, :, :1] * p + torch.linalg.cross(v, p))
        t = self.pos
        quat = t[:, 3:7].roll(-1, 1)
        ang = t[:, self.j].unsqueeze(-1) * 0.5
        joint = torch.cat((self.axis * ang.sin(), ang.cos()), -1)
        omega = deepmimic_env.torch_util.quat_rotate(quat, self.vel[:, 3:6])
        state = (
            t[:, :3] / unit,
            quat,
            self.vel[:, :3] / unit,
            omega,
            joint,
            self.vel[:, self.vj],
            pt / unit,
        )
        r = deepmimic_env.compute_reward(
            *state,
            *[u[self.i] for u in self.refs],
            self.weights,
            self.weights,
            True,
            True,
            *params,
        )
        w, x, y, z = t[:, 3:7].unbind(-1)
        fall = (
            (t[:, 2] < 0.143)
            | (1.0 - 2.0 * (x * x + y * y) < 0.77)
            | ((2.0 * (x * y + w * z)).abs() > 0.77)
            | (self.flags[:, 1] > 0)
            | (~t[:, 2].isfinite())
        )
        done = torch.where(
            fall,
            base_env.DoneFlags.FAIL.value,
            torch.where(self.i >= N, base_env.DoneFlags.TIME.value, 0),
        ).int()
        return r - 0.35 * (self.flags[:, 0] > 0).float(), done

    def check(self):
        assert not self.over.any(), (
            "contact/constraint capacity exceeded",
            int(self.over.sum()),
        )
        assert all(
            torch.isfinite(t).all()
            for t in (self.pos, self.vel, self.imu, self.temp, self.sole, self.flags)
        )
