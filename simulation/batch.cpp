#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mujoco/mujoco.h>
#include <omp.h>
#include <vector>
using namespace std;
using A = array<double, 20>;
constexpr int NO = 117, NA = 20, NM = 98;
static const double rad = M_PI / 180;
static double clamp1(double v, double x) { return clamp(v, -x, x); }
#include <random>
// Sensor-only attitude observer. No plant pose or velocity pointers.
struct IMU {
  double q[4], bias[6], acc[3], rate[3], buf[6], lag[6], sum[6], raw[6];
  double noise;
  int mode;
  std::mt19937 rng;
  std::normal_distribution<double> norm{0., 1.};
  void reset(const double *prior, int seed, double strength, int ablation) {
    rng.seed(seed);
    norm.reset();
    noise = strength;
    mode = ablation;
    copy_n(prior, 4, q);
    for (int k = 0; k < 6; k++) {
      bias[k] = norm(rng) * noise * (k < 3 ? .012 : .09);
      sum[k] = lag[k] = raw[k] = 0;
    }
    for (int k = 0; k < 3; k++) {
      acc[k] = rate[k] = 0.;
    }
    lag[5] = acc[2] = 9.81;
    double mis[3] = {norm(rng) * noise * .012, norm(rng) * noise * .012,
                     norm(rng) * noise * .015};
    mju_quatIntegrate(q, mis, 1.);
  }
  void sample(const double *s, int count, bool end) {
    for (int k = 0; k < 6; k++)
      sum[k] += s[k];
    if (!end)
      return;
    for (int k = 0; k < 6; k++) {
      raw[k] = sum[k] / count;
      sum[k] = 0;
      double limit = k < 3 ? 34.9 : 156.96;
      buf[k] = lag[k];
      lag[k] = std::clamp(raw[k] + bias[k] +
                              noise * norm(rng) * (k < 3 ? .007 : .12),
                          -limit, limit);
      if (k < 3 && (mode == 1 || mode == 3))
        buf[k] = 0;
      if (k >= 3 && (mode == 2 || mode == 3))
        buf[k] = 0;
    }
    double R[9], unit[3], error[3] = {}, omega[3];
    mju_quat2Mat(R, q);
    for (int k = 0; k < 3; k++) {
      rate[k] += .60 * (buf[k] - rate[k]);
      acc[k] += .15 * (buf[3 + k] - acc[k]);
      unit[k] = acc[k];
    }
    double g = mju_normalize3(unit);
    double trust = std::clamp(1. - fabs(g - 9.81) / 1.8, 0., 1.);
    if (mode != 2 && mode != 3 && g > 1.)
      mju_cross(error, unit, R + 6);
    // New variant: transient acceleration can have a plausible norm but a false
    // direction.
    if (mode == 4) {
      double residual = 0.;
      for (int k = 0; k < 3; k++) {
        double x = buf[3 + k] - 9.81 * R[6 + k];
        residual += x * x;
      }
      trust *= 1. / (1. + residual / 1.44);
    }
    for (int k = 0; k < 3; k++)
      omega[k] = buf[k] + trust * 1.65 * error[k];
    mju_quatIntegrate(q, omega, .005);
    mju_normalize4(q);
  }
  void read(double *out) {
    copy_n(q, 4, out);
    copy_n(rate, 3, out + 4);
    copy_n(acc, 3, out + 7);
    copy_n(raw, 6, out + 10);
  }
};
struct Sole {
  double acc[8], lag[8], value[8], gain[8], bias[8], scale;
  std::mt19937 gen;
  std::normal_distribution<double> norm{0., 1.};
  void reset(unsigned seed, double noise) {
    gen.seed(seed ^ 0x58c01u);
    norm.reset();
    scale = noise;
    for (int i = 0; i < 8; i++) {
      acc[i] = lag[i] = value[i] = 0.;
      gain[i] = 1. + scale * .025 * norm(gen);
      bias[i] = scale * .018 * norm(gen);
    }
  }
  // Four virtual corner load cells on each foot. Preserve total normal force
  // and its first moment.
  void add(int side, const double *pos, const double *R, const double *contact,
           double force) {
    double delta[3], local[3];
    mju_sub3(delta, contact, pos);
    mju_mulMatTVec3(local, R, delta);
    double x = clamp((local[0] + .0165) / .05415, 0., 1.),
           y = clamp((local[1] + .0101) / .0202, 0., 1.);
    double *u = acc + 4 * side;
    u[0] += force * (1 - x) * (1 - y);
    u[1] += force * (1 - x) * y;
    u[2] += force * x * (1 - y);
    u[3] += force * x * y;
  }
  void sample(int count) {
    for (int i = 0; i < 8; i++) {
      value[i] += .45 * (lag[i] - value[i]);
      double v = gain[i] * acc[i] / count + bias[i] + scale * .028 * norm(gen);
      lag[i] = round(clamp(v, 0., 16.) * 100.) * .01;
      acc[i] = 0;
    }
  }
};
struct Env {
  Sole sole;
  IMU imu;
  mjModel *m;
  mjData *d;
  int qi[20], vi[20], pads[4], feet[2], inner[6];
  double baseM[38], baseI[114], ipos[3], arm[46];
  double cfg[20];
  A f, cmd, T, load, peak, err;
  int j;
  double beforex, beforey, stopAt, halt, filter;
  bool done;
  void init(const char *path) {
    char e[500];
    m = mj_loadXML(path, nullptr, e, 500);
    if (!m) {
      fprintf(stderr, "%s", e);
      abort();
    }
    d = mj_makeData(m);
    copy_n(m->body_mass, 38, baseM);
    copy_n(m->body_inertia, 114, baseI);
    copy_n(m->body_ipos + 3, 3, ipos);
    copy_n(m->dof_armature, 46, arm);
    for (int i = 0; i < 20; i++) {
      int k = m->actuator_trnid[i * 2];
      qi[i] = m->jnt_qposadr[k];
      vi[i] = m->jnt_dofadr[k];
    }
    const char *links[] = {"R_Bcup", "R_Bheel", "R_Bbar",
                           "L_Bcup", "L_Bheel", "L_Bbar"};
    for (int i = 0; i < 6; i++) {
      inner[i] = mj_name2id(m, mjOBJ_GEOM, links[i]);
      if (inner[i] < 0)
        abort();
    }
    const char *names[] = {"R_heel", "R_toe", "L_heel", "L_toe"};
    for (int i = 0; i < 4; i++)
      pads[i] = mj_name2id(m, mjOBJ_GEOM, names[i]);
    for (int i = 0; i < 2; i++)
      feet[i] = m->geom_bodyid[pads[i * 2]];
  }
  void reset(double *params, double *q0, double *vel, double *prior) {
    sole.reset(int(params[12]), params[14]);
    imu.reset(prior, int(params[12]), params[14], int(params[19]));
    copy_n(params, 20, cfg);
    done = false;
    j = 0;
    for (int i = 0; i < 38; i++) {
      double a = i == 1 ? cfg[6] : 1.;
      m->body_mass[i] = baseM[i] * a;
      for (int l = 0; l < 3; l++)
        m->body_inertia[3 * i + l] = baseI[3 * i + l] * a;
    }
    for (int i = 0; i < 3; i++)
      m->body_ipos[3 + i] = ipos[i] + (i < 2 ? cfg[7 + i] : 0.);
    for (int k = 0; k < 4; k++)
      m->geom_friction[3 * pads[k]] = cfg[2];
    m->geom_friction[0] = cfg[2];
    m->opt.timestep = .02 / int(cfg[13]);
    filter = 1 - pow(.905, 20 / cfg[13]);

    mj_setConst(m, d);
    mj_resetData(m, d);
    copy_n(q0, 51, d->qpos);
    copy_n(vel, 46, d->qvel);
    mj_forward(m, d);
    for (int i = 0; i < 20; i++) {
      f[i] = cmd[i] = q0[qi[i]];
      T[i] = cfg[15];
      peak[i] = load[i] = err[i] = 0;
    }
  }
  void obs(double *out) {
    imu.read(out + 93);
    copy_n(sole.value, 8, out + 109);
    copy_n(d->qpos, 7, out);
    copy_n(d->qvel, 6, out + 7);
    for (int i = 0; i < 20; i++) {
      out[13 + i] = d->qpos[qi[i]];
      out[33 + i] = d->qvel[vi[i]];
      out[53 + i] = cmd[i];
      out[73 + i] = T[i];
    }
  }
  void step(double *action, double *metric, double *out, double *state,
            bool straight_benchmark = true, const double *weather = nullptr,
            const double *availability = nullptr) {
    double t = j * .02, curx = d->qpos[0], halt = 0;
    A z{};
    double low[2] = {1, 1}, high[2] = {}, maxload[2] = {},
           minload[2] = {1e6, 1e6};
    double peakBus = 0, totalBus = 0, pLimit = 0;
    for (int i = 0; i < 20; i++) {
      z[i] = action[i];
      auto joint = m->actuator_trnid[2 * i];
      if (m->jnt_limited[joint])
        z[i] =
            clamp(z[i], m->jnt_range[2 * joint], m->jnt_range[2 * joint + 1]);
    }
    for (int i = 0; i < 20; i++)
      cmd[i] += clamp1(z[i] - cmd[i], .142 * cfg[1]);
    int sub = int(cfg[13]);
    double dt = m->opt.timestep;
    double high_use = 0, extreme = 0, shock[2] = {}, near_ground[2] = {},
           approach[2] = {}, cap_max = 0;
    int clips = 0, other = 0, self_count = 0, touch_ticks = 0, first = -1,
        second = -1;
    double impact = 0, depth = 0, peak_contact = 0;
    double force[4] = {};
    double slip = 0, work = 0, heat = 0;
    double maxF = 0;
    double before[46];
    double aa[3] = {};
    // Optional [grip, Fx, Fy] set once per control tick. Ground and both sole
    // patches change together. Never reset contacts, pose, filters or heat.
    if (weather) {
      m->geom_friction[0] = weather[0];
      for (int pad : pads) m->geom_friction[3 * pad] = weather[0];
      aa[0] = weather[1];
      aa[1] = weather[2];
    } else if (t >= cfg[10] && t < cfg[10] + .06) {
      aa[1] = cfg[11];
      aa[0] = cfg[17];
    }
    copy_n(aa, 3, d->xfrc_applied + 6);
    for (int l = 0; l < sub; l++) {
      double bus = 0;
      for (int i = 0; i < 20; i++) {
        f[i] += filter * (cmd[i] - f[i]);
        double vel = d->qvel[vi[i]], e = f[i] - d->qpos[qi[i]], ratio = 1.;
        double offset = cfg[3];
        double tau = 3.6 * (e > offset    ? e - offset
                            : e < -offset ? e + offset
                                          : 0) -
                     .037 * vel;
        double cap =
            .14 * cfg[0] * ratio *
            clamp(1. - copysign(1., tau) * vel * ratio / (9.8 * cfg[1]), 0.,
                  1.) *
            (1. - cfg[16] * clamp((T[i] - .30) / .5, 0., 1.));
        // A power-stage outage cannot hold position. Keep the joint, gearing,
        // feedback, passive drag and the queued command. No extra bus draw.
        if (availability) cap *= availability[i];
        // Demand is relative to the direction-, speed- and heat-dependent
        // torque ceiling.
        const double ratio_used =
            std::min(1., std::abs(tau) / std::max(cap, 1.e-6));
        const double excess = std::max(0., (ratio_used - .80) / .20);
        high_use += excess * excess;
        extreme += ratio_used > .90;
        cap_max = max(cap_max, ratio_used);
        clips += abs(tau) > cap;
        double u = clamp1(tau, cap);
        d->ctrl[i] = u;
        bus += abs(u * vel) + cfg[5] * u * u / .0196;
      }
      double scale = min(1., cfg[9] / max(bus, 1.e-9));
      pLimit += scale < 1;
      double actual = 0;
      for (int i = 0; i < 20; i++) {
        double a = d->ctrl[i] *= scale;
        double vel = d->qvel[vi[i]], sq = a * a;
        actual += abs(a * vel) + cfg[5] * sq / .0196;
        load[i] += sq * dt;
        double H = sq / .0196;
        heat += H;
        T[i] += dt * (H - T[i]) / cfg[18];
        peak[i] = max(peak[i], abs(a));
        work += abs(a * vel) * dt;
      }
      peakBus = max(peakBus, actual);
      totalBus += actual / sub;
      copy_n(d->qvel, 46, before);
      mj_step(m, d);
      imu.sample(d->sensordata, sub / 4, (l + 1) % (sub / 4) == 0);
      double ftotal = 0, loadNow[2] = {};
      for (int leg = 0; leg < 2; leg++) {
        double clearance = 1;
        for (int pad = 0; pad < 2; pad++) {
          int id = pads[2 * leg + pad];
          const double *u = d->geom_xpos + 3 * id, *R = d->geom_xmat + 9 * id,
                       *r = m->geom_size + 3 * id;
          // Project both velocities through the same sole-point Jacobian; no
          // extra physics step.
          double Jpad[3 * 46];
          mj_jac(m, d, Jpad, nullptr, u, feet[leg]);
          double pre = 0, post = 0;
          for (int b = 0; b < 46; b++) {
            pre += Jpad[92 + b] * before[b];
            post += Jpad[92 + b] * d->qvel[b];
          }
          const double delta = abs(post - pre);
          shock[leg] = max(shock[leg], delta);
          const double height =
              u[2] - abs(R[6]) * r[0] - abs(R[7]) * r[1] - abs(R[8]) * r[2];
          if (height < .0015) {
            near_ground[leg] = max(near_ground[leg], delta);
            approach[leg] = max(approach[leg], -pre);
          }
          clearance = min(clearance, u[2] - abs(R[6]) * r[0] -
                                         abs(R[7]) * r[1] - abs(R[8]) * r[2]);
        }
        low[leg] = min(low[leg], clearance);
        high[leg] = max(high[leg], clearance);
      }
      bool hit = false;
      for (int c = 0; c < d->ncon; c++) {
        auto &ct = d->contact[c];
        int u = ct.geom[0], v = ct.geom[1];
        if (m->geom_bodyid[u] != 0 && m->geom_bodyid[v] != 0) {
          // Keep contact constraints and measured impulse. Never write ctrl or
          // done here.
          if (self_count == 0) {
            first = u;
            second = v;
          }
          hit = true;
          self_count++;
          double force6[6] = {};
          mj_contactForce(m, d, c, force6);
          impact += max(0., force6[0]) * dt;
          peak_contact = max(peak_contact, force6[0]);
          depth = max(depth, -ct.dist);
          continue;
        }
        int id = m->geom_bodyid[u] == 0 ? v : u;
        int k = 0;
        while (k < 4 && pads[k] != id)
          k++;
        if (k == 4) {
          other++;
          continue;
        }
        double F[6];
        mj_contactForce(m, d, c, F);
        sole.add(k / 2, d->xpos + 3 * feet[k / 2], d->xmat + 9 * feet[k / 2],
                 ct.pos, F[0]);
        force[k] += F[0] / sub;
        ftotal += F[0];
        loadNow[k / 2] += F[0];
        double J[138];
        mj_jac(m, d, J, nullptr, ct.pos, feet[k / 2]);
        double vv[3];
        mju_mulMatVec(vv, J, before, 3, 46);
        slip += F[0] * hypot(vv[0], vv[1]);
      }
      touch_ticks += hit;
      for (int leg = 0; leg < 2; leg++) {
        maxload[leg] = max(maxload[leg], loadNow[leg]);
        minload[leg] = min(minload[leg], loadNow[leg]);
      }
      if ((l + 1) % (sub / 4) == 0)
        sole.sample(sub / 4);
      maxF = max(maxF, ftotal);
    }
    j++;
    mj_forward(m, d);
    mj_subtreeVel(m, d);
    double *a = d->xmat + 9;
    // a[3] is the lateral component of the forward axis, not a tilt.
    // Preserve the original heading limit only for fixed reference trials.
    done = d->qpos[2] < .143 || a[8] < .77 || other > 0 ||
           !isfinite(d->qpos[2]) || (straight_benchmark && abs(a[3]) > .77);
    double tot = 0;
    for (double f : force)
      tot += f;
    double dx = d->qpos[0] - curx;
    double zmin[2] = {1, 1};
    for (int i = 0; i < 4; i++) {
      int k = pads[i];
      double *p = d->geom_xpos + 3 * k, *R = d->geom_xmat + 9 * k,
             *s = m->geom_size + 3 * k;
      zmin[i / 2] = min(zmin[i / 2], p[2] - abs(R[6]) * s[0] -
                                         abs(R[7]) * s[1] - abs(R[8]) * s[2]);
    }
    double xp[2];
    for (int i = 0; i < 2; i++) {
      int k = feet[i];
      double *R = d->xmat + 9 * k;
      xp[i] = d->xpos[3 * k] + .011 * R[0] - .1848 * R[2];
    }
    double y = d->qpos[1], tx = d->qpos[0];
    double info[] = {d->time,
                     tx,
                     y,
                     d->qpos[2],
                     a[7],
                     -a[6],
                     a[3],
                     xp[0],
                     xp[1],
                     zmin[0],
                     zmin[1],
                     force[0],
                     force[1],
                     force[2],
                     force[3],
                     slip / max(1.e-9, tot * sub),
                     double(clips) / (20 * sub),
                     double(other),
                     maxF,
                     heat / (20 * sub),
                     work,
                     halt,
                     double(done),
                     dx,
                     d->qpos[qi[12]],
                     d->qpos[qi[15]]};
    copy_n(info, 26, metric);
    for (int i = 0; i < 20; i++) {
      metric[26 + i] = load[i];
      metric[46 + i] = T[i];
    }
    metric[66] = peakBus;
    metric[67] = totalBus;
    metric[68] = pLimit / sub;
    for (int leg = 0; leg < 2; leg++) {
      metric[69 + leg] = low[leg];
      metric[71 + leg] = maxload[leg];
      metric[73 + leg] = minload[leg];
      metric[75 + leg] = high[leg];
    }
    double clearance = .065;
    for (int u = 0; u < 3; u++)
      for (int v = 3; v < 6; v++)
        clearance = min(clearance, mj_geomDistance(m, d, inner[u], inner[v],
                                                   clearance, nullptr));
    metric[77] = self_count;
    metric[78] = touch_ticks * dt;
    metric[79] = impact;
    metric[80] = depth;
    metric[81] = first;
    metric[82] = second;
    metric[83] = clearance;
    metric[84] = peak_contact;
    const double *pR = d->xanchor + 3 * 9, *pL = d->xanchor + 3 * 21;
    metric[85] = (pL[0] - pR[0]) * a[1] + (pL[1] - pR[1]) * a[4] +
                 (pL[2] - pR[2]) * a[7];
    metric[86] = pL[1] - pR[1];
    for (int side = 0; side < 2; side++) {
      metric[87 + side] = shock[side];
      metric[89 + side] = near_ground[side];
      metric[91 + side] = approach[side];
      metric[95 + side] = maxload[side];
    }
    metric[93] = high_use / (20 * sub);
    metric[94] = extreme / (20 * sub);
    metric[97] = cap_max;
    obs(out);
    copy_n(d->qpos, 51, state);
    copy_n(d->qvel, 46, state + 51);
    copy_n(d->xpos, 114, state + 97);
    copy_n(d->xquat, 152, state + 211);
    copy_n(d->subtree_angmom + 3, 3, state + 363);
    copy_n(d->subtree_linvel + 3, 3, state + 366);
  }
};
static vector<Env> E;
static int simulation_threads = 1;
extern "C" void init(const char *path, int n, int nt) {
  simulation_threads = nt;
  E.resize(n);
  for (auto &e : E)
    e.init(path);
}
extern "C" void reset(double *params, double *q0, double *vel, double *prior,
                      double *out, int n) {
#pragma omp parallel for num_threads(min(simulation_threads, n))               \
    schedule(dynamic, 2) if (n > 2)
  for (int i = 0; i < n; i++) {
    E[i].reset(params + 20 * i, q0 + i * 51, vel + i * 46, prior + 4 * i);
    E[i].obs(out + NO * i);
  }
}
extern "C" void tick(double *action, double *metric, double *out, double *state,
                     int n) {
#pragma omp parallel for num_threads(min(simulation_threads, n))               \
    schedule(dynamic, 2) if (n > 2)
  for (int i = 0; i < n; i++)
    if (!E[i].done)
      E[i].step(action + i * 20, metric + i * NM, out + i * NO,
                state + 369 * i);
}
// Free-running probes keep reporting the instantaneous fall flag without
// freezing a lane. Existing benchmark callers still use tick().
extern "C" void tick_continuous(double *action, double *metric, double *out,
                                double *state, int n) {
#pragma omp parallel for num_threads(min(simulation_threads, n))               \
    schedule(dynamic, 2) if (n > 2)
  for (int i = 0; i < n; i++)
    E[i].step(action + i * 20, metric + i * NM, out + i * NO,
              state + 369 * i, false);
}
extern "C" void tick_weather(double *action, double *metric, double *out,
                             double *state, double *weather, int n) {
#pragma omp parallel for num_threads(min(simulation_threads, n)) schedule(dynamic, 2) if (n > 2)
  for (int i = 0; i < n; i++)
    E[i].step(action + i * 20, metric + i * NM, out + i * NO,
              state + 369 * i, false, weather + 3 * i);
}
extern "C" void tick_failure(double *action, double *metric, double *out,
                             double *state, double *weather, double *availability, int n) {
#pragma omp parallel for num_threads(min(simulation_threads, n)) schedule(dynamic, 2) if (n > 2)
  for (int i = 0; i < n; i++)
    E[i].step(action + i * 20, metric + i * NM, out + i * NO,
              state + 369 * i, false, weather ? weather + 3 * i : nullptr,
              availability + 20 * i);
}
extern "C" void selected(int *ids, double *params, double *q, double *v,
                         double *out, int n) {
#pragma omp parallel for num_threads(min(simulation_threads, n))               \
    schedule(dynamic, 2) if (n > 3)
  for (int k = 0; k < n; k++) {
    int i = ids[k];
    E[i].reset(params + 20 * i, q + 51 * i, v + 46 * i, q + 51 * i + 3);
    E[i].obs(out + NO * i);
  }
}