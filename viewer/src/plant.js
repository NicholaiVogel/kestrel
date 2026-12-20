// Single-world port of simulation/batch.cpp. No recorded poses are used for stepping.
const clamp = (x, a, b) => Math.max(a, Math.min(x, b));
const buf = (n) => new Float64Array(n);
const projectile = `<body name="ball" pos="0 0 2"><freejoint/><inertial pos="0 0 0" mass=".032" diaginertia=".0000073728 .0000073728 .0000073728"/><geom name="projectile" type="sphere" size=".024" contype="128" conaffinity="31" friction=".52 .002 .0001" solref=".005 1"/></body>`;
export class Plant {
  constructor(mj, xml, meta) {
    this.mj = mj;
    this.meta = meta;
    // Add the free projectile only on demand. Even unrelated inertias can perturb contact solves.
    this.worlds = [
      xml,
      xml.replace("</worldbody>", projectile + "</worldbody>"),
    ]
      .map((text) => {
        const model = mj.MjModel.from_xml_string(text);
        const data = new mj.MjData(model);
        return { model, data };
      })
      .map(({ model, data }) => {
        // Creating the second world may grow the WASM heap and detach earlier views.
        const {
          qpos,
          qvel,
          ctrl,
          xpos,
          xquat,
          xmat,
          xfrc_applied,
          sensordata,
        } = data;
        const { geom_friction, geom_bodyid, opt } = model;
        return {
          model,
          data,
          qpos,
          qvel,
          ctrl,
          xpos,
          xquat,
          xmat,
          xfrc_applied,
          sensordata,
          geom_friction,
          geom_bodyid,
          opt,
        };
      });
    const m = this.worlds[0].model;
    this.pads = meta.pads;
    this.feet = [m.geom_bodyid[this.pads[0]], m.geom_bodyid[this.pads[2]]];
    this.joints = Array.from({ length: 20 }, (_, i) => {
      const j = m.actuator_trnid[2 * i];
      return [
        m.jnt_qposadr[j],
        m.jnt_dofadr[j],
        m.jnt_limited[j] ? m.jnt_range[j * 2] : -Infinity,
        m.jnt_limited[j] ? m.jnt_range[j * 2 + 1] : Infinity,
      ];
    });
    this.reset();
  }
  reset() {
    this.w = this.worlds[0];
    const { model: m, data: d, qpos } = this.w;
    this.mj.mj_resetData(m, d);
    qpos.set(this.meta.pose);
    this.mj.mj_forward(m, d);
    this.tick = 0;
    this.contacts = 0;
    this.hits = 0;
    this.pushes = [];
    this.blast = null;
    this.ball = false;
    this.fallen = false;
    this.power = 0;
    this.target = Float64Array.from(this.meta.neutral);
    this.filtered = this.target.slice();
    this.heat = buf(20);
    this.att = qpos.slice(3, 7);
    this.rates = buf(3);
    this.acc = Float64Array.of(0, 0, 9.81);
    this.prev = Float64Array.of(0, 0, 0, 0, 0, 9.81);
    this.sum = buf(6);
    this.cells = buf(8);
    this.lag = buf(8);
    this.pressure = buf(8);
    this.loads = buf(2);
  }
  dispose() {
    for (const { model, data, opt } of this.worlds) {
      opt.delete();
      data.delete();
      model.delete();
    }
  }
  disturbance({ kind, body = 1, direction, point, impulse }, gravity) {
    if (kind === "blast") {
      if (this.blast) return;
      const norm = Math.hypot(direction[0], direction[1]) || 1;
      const dx = direction[0] / norm,
        dy = direction[1] / norm;
      this.blast = {
        age: 0,
        x: this.w.qpos[0] - 0.19 * dx,
        y: this.w.qpos[1] - 0.19 * dy,
        dx,
        dy,
      };
      return;
    }
    if (kind === "ball") {
      if (!this.ball) {
        const old = this.w;
        this.w = this.worlds[1];
        const w = this.w;
        this.mj.mj_resetData(w.model, w.data);
        w.qpos.set(old.qpos);
        w.qvel.set(old.qvel);
        w.data.qacc_warmstart.set(old.data.qacc_warmstart);
        w.data.time = old.data.time;
        this.ball = true;
      }
      const w = this.w;
      const speed = impulse / 0.032;
      const flight = Math.min(0.13, 0.43 / speed);
      const dist = Math.max(0.102, speed * flight);
      const t = dist / speed;
      w.qpos.set(
        point.map(
          (x, i) =>
            x - dist * direction[i] + (i === 2 ? (gravity * t * t) / 2 : 0),
        ),
        51,
      );
      w.qpos.set([1, 0, 0, 0], 54);
      w.qvel.fill(0, 46);
      w.qvel.set(
        direction.map((v) => speed * v),
        46,
      );
      this.mj.mj_forward(w.model, w.data);
    } else
      this.pushes.push({
        body,
        force: direction.map((v) => (v * impulse) / 0.06),
        point,
        remaining: 3,
      });
  }
  observation(clip, startTick = 0) {
    // The reference is periodic. Never rewind the solver, sensors or recurrent state.
    const s = new Float32Array(295),
      k = ((this.tick - startTick) % (clip.length / 197)) * 197;
    s.set(clip.subarray(k, k + 184));
    s.set(clip.subarray(k + 184, k + 197), 282);
    const { qpos, qvel } = this.w;
    for (let i = 0; i < 20; i++) {
      const [q, v] = this.joints[i],
        base = this.meta.neutral[i];
      s[184 + i] = (qpos[q] - base) * 2;
      s[204 + i] = qvel[v] * 0.14;
      s[224 + i] = (this.target[i] - base) * 2;
      s[244 + i] = this.heat[i] * 2;
    }
    for (let i = 0; i < 3; i++) {
      s[264 + i] = this.att[i + 1] * 8;
      s[267 + i] = this.rates[i] * 0.35;
      s[270 + i] = (this.acc[i] - (i === 2 ? 9.81 : 0)) * 0.07;
    }
    for (let i = 0; i < 8; i++) s[273 + i] = this.pressure[i] * 0.45;
    for (let i = 184; i < 282; i++) s[i] = clamp(s[i], -5, 5);
    return s;
  }
  sense() {
    const q = this.att,
      [w, x, y, z] = q,
      up = [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
      p = this.prev;
    let residual = 0;
    for (let i = 0; i < 3; i++) {
      this.rates[i] += 0.6 * (p[i] - this.rates[i]);
      this.acc[i] += 0.15 * (p[i + 3] - this.acc[i]);
      residual += (p[i + 3] - 9.81 * up[i]) ** 2;
    }
    const g = Math.hypot(...this.acc),
      trust =
        g > 1
          ? (clamp(1 - Math.abs(g - 9.81) / 1.8, 0, 1) * 1.65) /
            ((1 + residual / 1.44) * g)
          : 0;
    const omega = up.map((_, i) => {
      const j = (i + 1) % 3,
        k = (i + 2) % 3;
      return p[i] + trust * (this.acc[j] * up[k] - this.acc[k] * up[j]);
    });
    const n = Math.hypot(...omega),
      f = n ? Math.sin(n * 0.0025) / n : 0,
      c = Math.cos(n * 0.0025),
      [a, b, d] = omega.map((v) => v * f);
    q[0] = w * c - x * a - y * b - z * d;
    q[1] = w * a + x * c + y * d - z * b;
    q[2] = w * b + y * c + z * a - x * d;
    q[3] = w * d + z * c + x * b - y * a;
    const l = Math.hypot(...q);
    for (let i = 0; i < 4; i++) q[i] /= l;
    for (let i = 0; i < 6; i++) {
      const max = i < 3 ? 34.9 : 156.96;
      p[i] = clamp(this.sum[i] / 5, -max, max);
      this.sum[i] = 0;
    }
    for (let i = 0; i < 8; i++) {
      this.pressure[i] += 0.45 * (this.lag[i] - this.pressure[i]);
      this.lag[i] = Math.round(clamp(this.cells[i] / 5, 0, 16) * 100) * 0.01;
      this.cells[i] = 0;
    }
  }
  advance(action, { gravity, friction, wind, fx = 0, disabled }) {
    const {
      model: m,
      data: d,
      opt,
      qpos,
      qvel,
      xpos,
      xmat,
      ctrl,
      sensordata,
      xfrc_applied: external,
      geom_bodyid: body,
      geom_friction: mu,
    } = this.w;
    opt.gravity[2] = -gravity;
    mu[0] = friction;
    for (const pad of this.pads) mu[pad * 3] = friction;
    external.fill(0);
    external[6] = fx;
    external[7] = wind;
    if (this.blast) {
      const b = this.blast;
      // One cartoon knockback pulse, never a velocity or pose override.
      if (b.age === 18) {
        this.pushes.push({
          body: 1,
          point: [qpos[0], qpos[1], qpos[2] + 0.051],
          force: [16 * b.dx, 16 * b.dy, 24],
          remaining: 3,
        });
      }
      if (++b.age >= 98) this.blast = null;
    }
    for (const p of this.pushes) {
      const k = p.body * 6;
      for (let i = 0; i < 3; i++) external[k + i] += p.force[i];
      if (p.point) {
        const com = d.xipos;
        const r = p.point.map((x, i) => x - com[3 * p.body + i]);
        for (let i = 0; i < 3; i++) {
          let a = (i + 1) % 3,
            b = (i + 2) % 3;
          external[k + 3 + i] += r[a] * p.force[b] - r[b] * p.force[a];
        }
      }
      p.remaining--;
    }
    this.pushes = this.pushes.filter((p) => p.remaining > 0);
    this.loads.fill(0);
    let self = false,
      other = false,
      impact = false;
    for (let i = 0; i < 20; i++) {
      const [, , lo, hi] = this.joints[i];
      this.target[i] += clamp(
        clamp(action[i], lo, hi) - this.target[i],
        -0.142,
        0.142,
      );
    }
    for (let step = 0; step < 20; step++) {
      let demand = 0;
      for (let i = 0; i < 20; i++) {
        const [q, v] = this.joints[i];
        this.filtered[i] += 0.095 * (this.target[i] - this.filtered[i]);
        const speed = qvel[v],
          err = this.filtered[i] - qpos[q];
        const tau = 3.6 * (err - clamp(err, -0.0015, 0.0015)) - 0.037 * speed;
        const cap =
          0.14 *
          clamp(1 - ((tau < 0 ? -1 : 1) * speed) / 9.8, 0, 1) *
          (1 - 0.25 * clamp((this.heat[i] - 0.3) / 0.5, 0, 1));
        const u = (ctrl[i] = disabled?.includes(i) ? 0 : clamp(tau, -cap, cap));
        demand += Math.abs(u * speed) + (2.5 * u * u) / 0.0196;
      }
      const scale = Math.min(1, 16 / Math.max(demand, 1e-9));
      for (let i = 0; i < 20; i++) {
        const u = (ctrl[i] *= scale);
        this.heat[i] += (((u * u) / 0.0196 - this.heat[i]) * 0.001) / 35;
      }
      this.mj.mj_step(m, d);
      for (let i = 0; i < 6; i++) this.sum[i] += sensordata[i];
      if (d.ncon) {
        const cs = d.contact,
          efc = d.efc_force;
        for (let j = 0; j < d.ncon; j++) {
          const ct = cs.get(j),
            ids = ct.geom,
            a = ids[0],
            b = ids[1],
            g = a === 0 ? b : a;
          if (body[a] === 38 || body[b] === 38) {
            if (a && b) impact = true;
          } else if (a && b) self = true;
          else {
            const k = this.pads.indexOf(g);
            if (k === -1) other = true;
            else if (ct.efc_address >= 0) {
              const normal = Math.max(0, efc[ct.efc_address]),
                side = k >> 1,
                foot = this.feet[side],
                pos = ct.pos,
                r = foot * 9,
                t = foot * 3;
              this.loads[side] += normal * 0.05;
              const dx = pos[0] - xpos[t],
                dy = pos[1] - xpos[t + 1],
                dz = pos[2] - xpos[t + 2];
              const x = clamp(
                  (dx * xmat[r] +
                    dy * xmat[r + 3] +
                    dz * xmat[r + 6] +
                    0.0165) /
                    0.05415,
                  0,
                  1,
                ),
                y = clamp(
                  (dx * xmat[r + 1] +
                    dy * xmat[r + 4] +
                    dz * xmat[r + 7] +
                    0.0101) /
                    0.0202,
                  0,
                  1,
                ),
                h = 4 * side;
              this.cells[h] += normal * (1 - x) * (1 - y);
              this.cells[h + 1] += normal * (1 - x) * y;
              this.cells[h + 2] += normal * x * (1 - y);
              this.cells[h + 3] += normal * x * y;
            }
          }
          ct.delete();
        }
        cs.delete();
      }
      if ((step + 1) % 5 === 0) this.sense();
    }
    this.mj.mj_forward(m, d);
    this.tick++;
    if (self) this.contacts++;
    if (impact) this.hits++;
    if (
      !Number.isFinite(qpos[2]) ||
      Math.abs(d.time - this.tick * 0.02) > 1e-5 ||
      qvel.some((v) => !Number.isFinite(v) || Math.abs(v) > 1000)
    )
      throw Error("Unstable physics. Reset the trial.");
    this.fallen = qpos[2] < 0.143 || xmat[17] < 0.77 || other;
  }
  frame() {
    const { qpos, xmat, xpos, xquat } = this.w;
    return {
      tick: this.tick,
      time: this.tick * 0.02,
      distance: qpos[0] * 1000,
      lateral: qpos[1] * 1000,
      tilt: (Math.atan2(xmat[16], xmat[17]) * 180) / Math.PI,
      left: this.loads[1],
      right: this.loads[0],
      contacts: this.contacts,
      hits: this.hits,
      fallen: this.fallen,
      xyz: xpos.slice(),
      rot: xquat.slice(),
      ball: this.ball,
      blast: this.blast ? { ...this.blast } : null,
    };
  }
}
