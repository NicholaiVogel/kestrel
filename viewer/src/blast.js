// Stylized arcade effect. Every position is a function of physics age, not wall time.
import * as T from "three";
export function blastEffect(scene) {
  const root = new T.Group();
  scene.add(root);
  root.visible = false;
  const solid = (geo, color, parent = root) => {
    const m = new T.Mesh(
      geo,
      new T.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.25 }),
    );
    parent.add(m);
    return m;
  };
  const glow = (geo, color) => {
    const m = new T.Mesh(
      geo,
      new T.MeshBasicMaterial({
        color,
        transparent: true,
        depthWrite: false,
        side: T.DoubleSide,
      }),
    );
    root.add(m);
    return m;
  };
  const pod = new T.Group();
  root.add(pod);
  const body = solid(new T.CapsuleGeometry(0.029, 0.078, 8, 20), 0x212632, pod);
  body.rotation.x = Math.PI / 2;
  for (const z of [-0.026, 0.026]) {
    const band = solid(
      new T.CylinderGeometry(0.0295, 0.0295, 0.009, 24),
      0xffb52d,
      pod,
    );
    band.rotation.x = Math.PI / 2;
    band.position.z = z;
  }
  for (let i = 0; i < 4; i++) {
    const fin = solid(new T.BoxGeometry(0.004, 0.034, 0.037), 0xd44d24, pod);
    const a = (i * Math.PI) / 2;
    fin.position.set(-Math.sin(a) * 0.035, Math.cos(a) * 0.035, 0.053);
    fin.rotation.z = a;
  }
  const rings = [
    glow(new T.RingGeometry(0.96, 1, 100), 0xff6324),
    glow(new T.RingGeometry(0.989, 1, 100), 0xffce76),
  ];
  const target = glow(new T.RingGeometry(0.94, 1, 64), 0xff3810);
  target.position.z = 0.001;
  const core = glow(new T.SphereGeometry(1, 24, 12), 0xffb02a);
  core.position.z = 0.03;
  const light = new T.PointLight(0xff6220, 0, 1.35);
  root.add(light);
  light.position.z = 0.14;
  let seed = 7806;
  const random = () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const sparks = new T.InstancedMesh(
    new T.BoxGeometry(0.003, 0.003, 0.015),
    new T.MeshBasicMaterial({
      color: 0xff8f33,
      transparent: true,
      depthWrite: false,
    }),
    96,
  );
  const smoke = new T.InstancedMesh(
    new T.IcosahedronGeometry(1, 1),
    new T.MeshStandardMaterial({
      roughness: 1,
      transparent: true,
      depthWrite: false,
    }),
    56,
  );
  root.add(sparks, smoke);
  sparks.frustumCulled = smoke.frustumCulled = false;
  const temp = new T.Object3D(),
    col = new T.Color();
  const parts = Array.from({ length: 96 }, () => [
    random() * Math.PI * 2,
    0.28 + 0.95 * random(),
    0.24 + 0.99 * random(),
    random(),
  ]);
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  return (state) => {
    root.visible = !!state;
    if (!state) return;
    const { x, y, age } = state;
    root.position.set(x, y, 0);
    pod.visible = target.visible = age <= 18;
    pod.position.z = 0.076 + 0.56 * (1 - Math.min(18, age) ** 2 / 324);
    pod.rotation.z = age * 0.28;
    target.scale.setScalar(0.055 + 0.1 * (1 - age / 18));
    const t = Math.max(0, (age - 18) * 0.02),
      q = Math.sqrt(t);
    light.intensity = reduced
      ? 0
      : 2.2 * Math.exp(-8 * t) * Math.min(1, t * 28);
    core.visible = t > 0 && t < 0.32 && !reduced;
    core.scale.setScalar(0.38 * q);
    core.material.opacity = 0.88 * Math.exp(-9 * t);
    rings.forEach((r, i) => {
      r.position.z = 0.002 + i * 0.001;
      r.scale.setScalar((1.09 - i * 0.24) * q);
      r.material.opacity = t > 0 ? Math.max(0, 1 - 1.7 * t) : 0;
    });
    sparks.visible = t > 0 && t < 0.85 && !reduced;
    smoke.visible = t > 0 && !reduced;
    if (!smoke.visible) return;
    sparks.material.opacity = Math.max(0, 1 - t / 0.85);
    smoke.material.opacity =
      Math.min(1, t * 9) * Math.min(0.84, Math.max(0, 1.58 - t) * 1.1);
    for (let i = 0; i < parts.length; i++) {
      const [a, v, u, b] = parts[i],
        c = Math.cos(a),
        s = Math.sin(a),
        z = 1.64 * u * t - 2.9 * t * t;
      temp.position.set(c * v * t, s * v * t, z + 0.01);
      temp.rotation.set(5 * t + a, 6 * t + u, a);
      temp.scale.setScalar(z > 0 ? 1 : 0);
      temp.updateMatrix();
      sparks.setMatrixAt(i, temp.matrix);
      if (i >= smoke.count) continue;
      const cap = i < 34,
        r = cap ? q * (0.065 + 0.12 * b) : 0.03 * q * v;
      temp.position.set(
        c * r,
        s * r,
        cap ? 0.26 * q + 0.07 * q * (u - 0.6) : 0.23 * q * b,
      );
      temp.scale.setScalar(
        (cap ? 0.045 + 0.045 * b : 0.028 + 0.034 * u) * Math.min(q * 2, 1.45),
      );
      temp.updateMatrix();
      smoke.setMatrixAt(i, temp.matrix);
      col.setRGB(0.09 + b * 0.12, 0.072 + b * 0.09, 0.066 + b * 0.085);
      col.r += 3 * Math.exp(-t * 6) * u;
      col.g += 0.47 * Math.exp(-t * 6) * u;
      smoke.setColorAt(i, col);
    }
    sparks.instanceMatrix.needsUpdate =
      smoke.instanceMatrix.needsUpdate =
      smoke.instanceColor.needsUpdate =
        true;
  };
}
