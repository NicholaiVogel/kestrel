from source import *
import mujoco as mj
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.interpolate import CubicSpline
from math import sin, cos, acos, atan2, sqrt, radians, degrees

I = np.eye(3)
O = np.zeros(3)
sides = [(-1, "A"), (1, "B")]


def ry(a):
    return Rot.from_euler("y", a, degrees=True).as_matrix()


def rx(a):
    return Rot.from_euler("x", a, degrees=True).as_matrix()


def Rto(v):
    v = v / np.linalg.norm(v)
    a = np.cross(I[2], v)
    return Rot.from_rotvec(
        a * acos(np.clip(v[2], -1, 1)) / max(np.linalg.norm(a), 1.0e-12)
    ).as_matrix()


SX = 1.0
sy = -1.65
rad = 10
rootY = 19.0
footY = 13.1
footX = -9.7
footZ = -4.1
Z = {-1: 34.0, 1: 51.0}


def shaft(s):
    return np.array([SX, s * rootY, Z[s]])


def anchor(s):
    return np.array([footX, s * footY, footZ])


def length(s):
    return np.linalg.norm(shaft(s) - [rad, 0, 0] - anchor(s))


def solve(p, r):
    pitch = ry(p)
    foot = pitch @ rx(r)
    tr = {"shin": (I, O), "cross": (pitch, O), "shoe": (foot, O)}
    angles = []
    for s, n in sides:
        a = foot @ anchor(s)
        u = shaft(s) - a
        c = (length(s) ** 2 - u @ u - rad**2) / (2 * rad)
        z = c / np.hypot(u[0], u[2])
        if abs(z) > 1:
            raise ValueError((p, r, n, z))
        ang = degrees(atan2(u[0], u[2]) + np.arcsin(z))
        angles.append(ang)
        rot = ry(ang)
        top = shaft(s) - rot[:, 0] * rad
        assert abs(np.linalg.norm(top - a) - length(s)) < 1e-7
        tr["horn" + n] = (rot, shaft(s))
        tr["tie" + n] = (Rto(top - a), a)
    return tr, np.array(angles)


m = mj.MjModel.from_xml_path(str(D / "Cadence.xml"))
d = mj.MjData(m)
keys = [m.body(i).name for i in range(m.nbody)]
qa = m.jnt_qposadr[m.actuator_trnid[:, 0]]
va = m.jnt_dofadr[m.actuator_trnid[:, 0]]
pads = [m.geom(s + "_" + k).id for s in "RL" for k in ["heel", "toe"]]
h0 = solve(0, 0)[0]
mirror = np.diag([1, -1, 1])
q0 = np.load(D / "reset.npy")
phys = [7, 8, 9, 11, 15, 16, 25, 26, 27, 29, 33, 34, 43, 44, 45, 46, 47, 48, 49, 50]
names = [m.joint(np.where(m.jnt_qposadr == j)[0][0]).name for j in phys]


def close(q):
    for i, offset in enumerate((7, 25)):
        k = offset
        q[k + 3] = q[k + 4]
        q[k + 5] = -q[k + 4]
        p, r = np.degrees(q[k + 8 : k + 10])
        tr, ang = solve(p, r)
        q[k + 6 : k + 8] = np.radians(ang)
        M = mirror if i else I
        for j, n in enumerate(("tieA", "tieB")):
            q[k + 10 + j * 4 : k + 14 + j * 4] = np.roll(
                Rot.from_matrix(
                    M @ tr["shoe"][0].T @ tr[n][0] @ h0[n][0].T @ M
                ).as_quat(),
                1,
            )
    return q


def fk(q):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    return np.c_[d.xpos, d.xquat]


def gaps():
    return (
        np.array(
            [
                d.geom_xpos[k, 2]
                - abs(d.geom_xmat[k].reshape(3, 3)[2]) @ m.geom_size[k]
                for k in pads
            ]
        )
        .reshape(2, 2)
        .min(1)
    )


def apply(a, v):
    return np.einsum("nij,nj->ni", a, v)


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def inv(a):
    return a.swapaxes(1, 2)


def quat(a):
    return np.roll(Rot.from_matrix(a).as_quat(), 1, axis=1)


def retarget(c):
    p, R, par = parse(c)
    encode_pose(c, p, R, L / (c + ".npz"))


def encode_pose(c, p, R, output):
    """Encode 120 Hz landmarks and world orientations in the existing CMU convention."""
    N = len(p["root"])
    t = np.arange(N) / 120
    angle = lambda a: Rot.from_matrix(a).as_euler("ZYX")
    body = (
        R["root"]
        @ Rot.from_rotvec(
            Rot.from_matrix(inv(R["root"]) @ R["thorax"]).as_rotvec() * 0.57
        ).as_matrix()
    )
    a = np.unwrap(angle(body), axis=0)
    u = np.zeros((N, 20))
    hips = (p["rhipjoint"] + p["lhipjoint"]) / 2
    for i, s in enumerate("rl"):
        sign = 1 - 2 * i
        local = lambda v: apply(inv(body), unit(v))
        th = local(p[s + "femur"] - p[s + "hipjoint"])
        sh = local(p[s + "tibia"] - p[s + "femur"])
        K = np.arccos((th * sh).sum(1).clip(-1, 1))
        foot = (
            inv(body)
            @ R[s + "foot"]
            @ Rot.from_euler("x", -sign * 20.0, degrees=True).as_matrix()
        )
        yaw, pit, bank = angle(foot).T
        # The human ankle's axial rotation goes to the hip. Blend shank flexion-plane and foot headings near extension.
        plane = np.cross(th, sh)
        hy = np.arctan2(-plane[:, 0], plane[:, 1])
        weight = np.minimum(K / 0.65, 1) * 0.48
        turn = yaw + np.angle(np.exp(1j * (hy - yaw))) * weight
        V = apply(Rot.from_euler("z", -turn[:, None]).as_matrix(), th)
        H = np.arctan2(-V[:, 0], np.hypot(V[:, 1], V[:, 2]))
        side = np.arctan2(V[:, 1], -V[:, 2])
        # No stance-width or range shaping.

        shin = Rot.from_euler("ZXY", np.c_[turn, side, H + K]).as_matrix()
        ankle = angle(inv(shin) @ foot)
        arp = ankle[:, 2].copy()
        u[:, 6 * i : 6 * i + 6] = np.c_[
            turn * sign, side * sign, H, K, ankle[:, 1], arp * sign
        ]
        upper = local(p[s + "humerus"] - p[s + "clavicle"])
        fore = local(p[s + "wrist"] - p[s + "humerus"])
        elbow = np.arccos((upper * fore).sum(1).clip(-1, 1))
        swing = np.arctan2(upper[:, 0], -upper[:, 2])
        raise_ = np.arcsin((-sign * upper[:, 1]).clip(-1, 1))
        u[:, 12 + i * 3 : 15 + i * 3] = np.c_[swing, raise_, elbow]
    look = angle(inv(body) @ R["head"])
    u[:, 18:] = look[:, :2]
    scale = 0.1659 / np.mean(
        [
            np.linalg.norm(p[s + "femur"] - p[s + "hipjoint"], axis=1).mean()
            + np.linalg.norm(p[s + "tibia"] - p[s + "femur"], axis=1).mean()
            for s in "rl"
        ]
    )
    root = (hips - hips[0]) * scale
    grid = np.arange(0, t[-1] + 1e-9, 0.02)
    raw = np.c_[root, a, u]
    data = CubicSpline(t, raw, axis=0)(grid)
    q = np.tile(q0, (len(grid), 1))
    q[:, :3] = data[:, :3]
    q[:, 3:7] = quat(Rot.from_euler("ZYX", data[:, 3:6]).as_matrix())
    q[:, phys] = data[:, 6:]
    q[:, 10] = q[:, 11]
    q[:, 28] = q[:, 29]
    q[:, 12] = -q[:, 11]
    q[:, 30] = -q[:, 29]
    # This score is kinematic and may be unreachable. One vertical offset for the entire take, not one correction each frame.
    h = np.array([gaps() for v in q if fk(v) is not None])
    q[:, 2] -= np.median(h.min(1))
    f = []
    g = []
    vel = []
    mom = []
    for j, v in enumerate(q):
        a0 = max(0, j - 1)
        a1 = min(len(q) - 1, j + 1)
        w = np.zeros(m.nv)
        mj.mj_differentiatePos(m, w, grid[a1] - grid[a0], q[a0], q[a1])
        d.qvel[:] = w
        f.append(fk(v))
        g.append(gaps())
        vel.append(w)
        mj.mj_subtreeVel(m, d)
        mom.append(np.r_[d.subtree_angmom[1], d.subtree_linvel[1]])
    np.savez_compressed(
        output,
        q=q,
        t=grid,
        frames=f,
        gap=g,
        v=vel,
        momentum=mom,
        names=names,
        raw120=raw,
        scale=scale,
    )
    print(
        c,
        len(grid),
        round(grid[-1], 2),
        round(q[-1, 0], 3),
        round(q[0, 2], 3),
        np.round(np.max(abs(q[:, phys]), axis=0)[:6], 2),
    )


if __name__ == "__main__":
    retarget("08_04")
