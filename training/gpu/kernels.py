"""Direct's nominal 1 kHz motor model, contact taps and 200 Hz sensors on GPU."""

import warp as wp
from mujoco_warp._src import math as qm

wp.set_module_options({"enable_backward": False})


@wp.kernel
def drives(
    q: wp.array2d[float],
    v: wp.array2d[float],
    qi: wp.array[int],
    vi: wp.array[int],
    channels: wp.array[int],
    command: wp.array2d[float],
    filtered: wp.array2d[float],
    temp: wp.array2d[float],
    availability: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    w = wp.tid()
    bus = float(0.0)
    for slot in range(ctrl.shape[1]):
        j = channels[slot]
        f = filtered[w, j] + 0.095 * (command[w, j] - filtered[w, j])
        filtered[w, j] = f
        rate = v[w, vi[j]]
        err = f - q[w, qi[j]]
        demand = 3.6 * (err - wp.clamp(err, -0.0015, 0.0015)) - 0.037 * rate
        direction = wp.where(demand < 0.0, -1.0, 1.0)
        cap = (
            0.14
            * wp.clamp(1.0 - direction * rate / 9.8, 0.0, 1.0)
            * (1.0 - 0.25 * wp.clamp((temp[w, j] - 0.30) / 0.5, 0.0, 1.0))
        )
        cap *= availability[w, j]
        tau = wp.clamp(demand, -cap, cap)
        ctrl[w, slot] = tau
        bus += wp.abs(tau * rate) + 2.5 * tau * tau / 0.0196
    scale = wp.min(1.0, 16.0 / wp.max(bus, 1.0e-9))
    for slot in range(ctrl.shape[1]):
        j = channels[slot]
        actual = ctrl[w, slot] * scale
        ctrl[w, slot] = actual
        temp[w, j] += 0.001 * (actual * actual / 0.0196 - temp[w, j]) / 35.0


@wp.kernel
def taps(
    n: wp.array[int],
    world: wp.array[int],
    geom: wp.array[wp.vec2i],
    pos: wp.array[wp.vec3],
    adr: wp.array2d[int],
    force: wp.array2d[float],
    body: wp.array[int],
    pads: wp.array[int],
    xyz: wp.array2d[wp.vec3],
    rot: wp.array2d[wp.quat],
    sole: wp.array2d[float],
    flags: wp.array2d[float],
):
    j = wp.tid()
    if j >= n[0]:
        return
    w = world[j]
    u = geom[j][0]
    v = geom[j][1]
    if u < 0 or v < 0 or w < 0:
        return
    if body[u] != 0 and body[v] != 0:
        wp.atomic_add(flags, w, 0, 1.0)
        return
    g = wp.where(body[u] == 0, v, u)
    p = pads[g]
    if p < 0:
        wp.atomic_add(flags, w, 1, 1.0)
        if p == -2:
            wp.atomic_add(flags, w, 6, 1.0)
        if p == -3:
            wp.atomic_add(flags, w, 7, 1.0)
        return
    k = adr[j, 0]
    if k < 0 or k >= force.shape[1]:
        return
    # For elliptic cones the first constraint multiplier is the normal force.
    normal = force[w, k]
    b = body[g]
    delta = pos[j] - xyz[w, b]
    point = qm.rot_vec_quat(delta, qm.quat_inv(rot[w, b]))
    x = wp.clamp((point[0] + 0.0165) / 0.05415, 0.0, 1.0)
    y = wp.clamp((point[1] + 0.0101) / 0.0202, 0.0, 1.0)
    a = 16 + 4 * (p // 2)
    wp.atomic_add(sole, w, a, normal * (1.0 - x) * (1.0 - y))
    wp.atomic_add(sole, w, a + 1, normal * (1.0 - x) * y)
    wp.atomic_add(sole, w, a + 2, normal * x * (1.0 - y))
    wp.atomic_add(sole, w, a + 3, normal * x * y)
    wp.atomic_add(flags, w, 2 + p, normal / 20.0)


@wp.kernel
def sensors(
    s: wp.array2d[float],
    imu: wp.array2d[float],
    sole: wp.array2d[float],
    counter: wp.array[int],
    of: wp.array[int],
    nefc: wp.array[int],
    contacts: wp.array[int],
    capacity: int,
    rows: int,
    over: wp.array[int],
):
    w = wp.tid()
    if of[w] != 0 or nefc[w] >= rows or contacts[0] >= capacity:
        over[w] = 1
    for k in range(6):
        imu[w, 16 + k] += s[w, k]
    counter[w] = (counter[w] + 1) % 5
    if counter[w] != 0:
        return
    for k in range(8):
        sole[w, k] += 0.45 * (sole[w, 8 + k] - sole[w, k])
        sole[w, k + 8] = (
            wp.floor(wp.clamp(sole[w, 16 + k] / 5.0, 0.0, 16.0) * 100.0 + 0.5) * 0.01
        )
        sole[w, k + 16] = 0.0
    gyro = wp.vec3(imu[w, 10], imu[w, 11], imu[w, 12])
    acc = wp.vec3(imu[w, 13], imu[w, 14], imu[w, 15])
    for k in range(6):
        lim = wp.where(k < 3, 34.9, 156.96)
        imu[w, 10 + k] = wp.clamp(imu[w, 16 + k] / 5.0, -lim, lim)
        imu[w, 16 + k] = 0.0
    for k in range(3):
        imu[w, 4 + k] += 0.60 * (gyro[k] - imu[w, 4 + k])
        imu[w, 7 + k] += 0.15 * (acc[k] - imu[w, 7 + k])
    filtered = wp.vec3(imu[w, 7], imu[w, 8], imu[w, 9])
    g = wp.length(filtered)
    q = wp.quat(imu[w, 0], imu[w, 1], imu[w, 2], imu[w, 3])
    up = qm.rot_vec_quat(wp.vec3(0.0, 0.0, 1.0), qm.quat_inv(q))
    res = acc - 9.81 * up
    trust = wp.clamp(1.0 - wp.abs(g - 9.81) / 1.8, 0.0, 1.0) / (
        1.0 + wp.dot(res, res) / 1.44
    )
    omega = gyro + trust * 1.65 * wp.cross(wp.normalize(filtered), up)
    q = qm.quat_integrate(q, omega, 0.005)
    for k in range(4):
        imu[w, k] = q[k]
