"""Read-only robot model and forward kinematics. No motion authoring."""

from source import *
import mujoco as mj

m = mj.MjModel.from_xml_path(str(D / "Cadence.xml"))
d = mj.MjData(m)
keys = [m.body(i).name for i in range(m.nbody)]
qa = m.jnt_qposadr[m.actuator_trnid[:, 0]]
va = m.jnt_dofadr[m.actuator_trnid[:, 0]]
pads = [m.geom(s + "_" + k).id for s in "RL" for k in ["heel", "toe"]]
q0 = np.load(D / "reset.npy")
phys = [7, 8, 9, 11, 15, 16, 25, 26, 27, 29, 33, 34, 43, 44, 45, 46, 47, 48, 49, 50]
names = [m.joint(np.where(m.jnt_qposadr == j)[0][0]).name for j in phys]


def fk(q):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    return np.c_[d.xpos, d.xquat]
