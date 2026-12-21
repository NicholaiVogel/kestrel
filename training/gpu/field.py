"""Command-only worlds. The actor sees no motion, global pose or terrain ID."""

import math
from pathlib import Path

import numpy as np
import torch
from command_net import local_motion, observe, score, up_vector
from plant import Plant, ft, mj, mw, q0, wp

XML = Path(__file__).resolve().parents[2] / "simulation/Inertial.xml"


def ground_model(n, missing=None):
    blocks = "".join(
        f'<geom name="ridge{i}" type="box" size=".016 .065 .005" pos="0 0 -1" contype="1" conaffinity="2" friction=".83 .004 .0001" solref=".005 1" solimp=".96 .995 .001"/>'
        for i in range(3)
    )
    xml = XML.read_text().replace("</worldbody>", blocks + "</worldbody>")
    if missing:
        import xml.etree.ElementTree as ET

        assert missing in ("R", "L")
        tree = ET.fromstring(xml)
        root = tree.find("worldbody/body")
        prefix = missing + "leg_"
        root.remove(root.find(f"body[@name='{prefix}bridge']"))
        for section in ["actuator", "equality"]:
            parent = tree.find(section)
            for e in list(parent):
                if any(prefix in v for v in e.attrib.values()):
                    parent.remove(e)
        xml = ET.tostring(tree, encoding="unicode")
    cpu = mj.MjModel.from_xml_string(xml)
    assert cpu.geom("floor").id == 0 and cpu.geom("ridge2").id == 3
    model = mw.put_model(cpu)
    model.geom_friction = wp.array(
        np.repeat(model.geom_friction.numpy(), n, axis=0), dtype=wp.vec3
    )
    return cpu, model


def starts(cpu, rest=q0):
    # Rotate the same closed-linkage rest pose, place each collision hull just above ground.
    data = mj.MjData(cpu)
    rows = [rest.copy()]
    for axis, sign in [(2, 1), (2, -1), (1, 1), (1, -1)]:
        q = rest.copy()
        q[3:7] = 0
        q[3] = math.sqrt(0.5)
        q[3 + axis] = sign * math.sqrt(0.5)
        data.qpos[:] = q
        mj.mj_forward(cpu, data)
        bottom = min(
            data.geom_xpos[g, 2] - np.abs(data.geom_xmat[g, 6:]) @ cpu.geom_size[g]
            for g in range(cpu.ngeom)
            if cpu.geom_bodyid[g] and cpu.geom_conaffinity[g] & 1
        )
        q[2] += 0.001 - bottom
        rows.append(q)
    return np.stack(rows)


class Field:
    def __init__(self, n, missing=None, rows=192):
        self.n = n
        w = self.w = Plant(n, lambda: ground_model(n, missing), rows)
        w.bankq = ft(starts(w.cpu, w.bankq[0].cpu().numpy()))
        w.bankv = ft(np.zeros((5, w.cpu.nv)))
        self.scale = (w.high - w.low) * 0.5
        self.cmd = ft(np.zeros((n, 3)))
        self.orientation = wp.to_torch(w.d.geom_xquat)
        self.pos = wp.to_torch(w.d.geom_xpos)
        self.friction = wp.to_torch(w.m.geom_friction)
        self.pads = [
            w.cpu.geom(side + "_" + part).id
            for side in "RL"
            if side != missing
            for part in ["heel", "toe"]
        ]
        self.external = wp.to_torch(w.d.xfrc_applied)
        self.change = torch.zeros_like(w.cmd)
        self.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))

    def reset(self, pose, terrain, level=1.0):
        w = self.w
        w.set(pose - 1)
        self.change.zero_()
        self.external.zero_()
        # Slope and ridge lanes are separate. Recovery starts always have a flat floor.
        r = torch.rand(self.n, 9, device="cuda")
        terrain = torch.where(pose == 0, terrain, 0)
        self.slope = (terrain == 1) * (r[:, 0] * 2 - 1) * math.radians(4) * level
        self.rough = terrain == 2
        self.mu = torch.where(terrain == 3, 0.83 + (r[:, 1] - 0.5) * 0.94 * level, 0.83)
        self.friction[:, [0, 1, 2, 3] + self.pads, 0] = self.mu[:, None]
        # Static geom transforms are cached on Data, not recomputed by Warp's kinematics.
        a = self.slope * 0.5
        theta = r[:, 2] * math.tau
        self.orientation[:, 0] = torch.stack(
            (
                a.cos(),
                a.sin() * theta.cos(),
                a.sin() * theta.sin(),
                torch.zeros_like(a),
            ),
            1,
        )
        self.pos[:, 0, 2] = 0
        w.pos[:, 2] += 0.060 * self.slope.abs()
        for k in range(3):
            self.pos[:, k + 1, 0] = 0.078 + k * 0.105 + 0.04 * r[:, 3 + k]
            self.pos[:, k + 1, 1] = (r[:, 6 + k] - 0.5) * 0.08
            self.pos[:, k + 1, 2] = torch.where(
                self.rough, (0.001 + 0.004 * r[:, 6 + k]) * level - 0.005, -1.0
            )
        self.normal = up_vector(self.orientation[:, 0] * ft([1.0, -1.0, -1.0, -1.0]))
        self.pose = pose
        self.terrain = terrain
        self.vel = torch.zeros_like(self.cmd)

    def obs(self):
        w = self.w
        j = torch.cat(
            (
                (w.pos[:, w.qid] - w.base) * 2,
                w.vel[:, w.vid] * 0.14,
                (w.cmd - w.base) * 2,
                w.temp * 2,
            ),
            1,
        )
        if len(self.pads) != 4:
            j *= w.present.repeat(4)
        return observe(j, w.imu[:, :4], w.imu[:, 4:10], w.sole[:, :8], self.cmd)

    def state(self, obs):
        w = self.w
        return torch.cat(
            [
                obs,
                self.vel * 3,
                w.pos[:, 2:3] * 6,
                up_vector(w.pos[:, 3:7]),
                w.vel[:, 2:6] * 0.3,
            ],
            1,
        ).clamp(-5, 5)

    def advance(self, action):
        w = self.w
        before = w.cmd.clone()
        w.tick(action)
        change = w.cmd - before
        self.vel.lerp_(local_motion(w.pos[:, 3:7], w.vel), 0.2)
        up = up_vector(w.pos[:, 3:7])[:, 2]
        height = (self.normal * w.pos[:, :3]).sum(1)
        reward = score(
            self.vel, self.cmd, height, up, w.flags, change, change - self.change
        )
        self.change = change
        upright = (height > 0.143) & (up > 0.77) & (w.flags[:, 1] == 0)
        return reward, upright
