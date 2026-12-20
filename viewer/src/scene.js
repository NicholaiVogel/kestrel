import * as T from "three";
import { blastEffect } from "./blast.js";
import { radius } from "./aim.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const palette = {
  Lab: ["#c3c9cd", "#747f86"],
  Ice: ["#aecfdc", "#5389a5"],
  Wood: ["#d0ac85", "#8d6646"],
  Rubber: ["#8a9093", "#525960"],
  Sandpaper: ["#beaa94", "#786958"],
};
const finishes = [
  "#181920",
  "#272a2f",
  "#c7904c",
  "#aba8a3",
  "#de4022",
  "#236153",
  "#292d31",
  "#1e2429",
  "#bdc4c8",
  "#606976",
  "#153849",
  "#ec3318",
  "#ff5b1e",
  "#ef451f",
  "#171a20",
  "#d18938",
  "#a72c1a",
  "#deddd0",
  "#b0b4b5",
  "#1e232a",
  "#b4bdc4",
  "#626d76",
  "#ec391d",
  "#171a20",
  "#a0351f",
];
export function surfaceTexture(name) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 1024;
  const ctx = canvas.getContext("2d");
  const [ground, line] = palette[name];
  ctx.fillStyle = ground;
  ctx.fillRect(0, 0, 1024, 1024);
  const img = ctx.getImageData(0, 0, 1024, 1024);
  let seed = 48977;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  for (let i = 0; i < 1024 * 1024; i++) {
    const x = i % 1024,
      y = i >> 10;
    const noise =
      (rand() - 0.5) *
        (name === "Sandpaper" ? 55 : name === "Rubber" ? 17 : 6) +
      (name === "Wood"
        ? Math.sin(
            y * 0.36 +
              Math.sin(x * 0.025) * 0.6 +
              Math.sin(y * 0.11 + x * 0.007),
          ) *
            5 +
          Math.sin(y * 0.024 + Math.sin(x * 0.006)) * 7
        : 0);
    for (let k = 0; k < 3; k++) img.data[4 * i + k] += noise;
  }
  ctx.putImageData(img, 0, 0);
  ctx.fillStyle = line;
  for (let i = 0; i < 20; i++) {
    const p = Math.round((i * 1024) / 20);
    ctx.globalAlpha = i % 2 ? 0.17 : 0.37;
    ctx.fillRect(p, 0, 1, 1024);
    ctx.fillRect(0, p, 1024, 1);
    if (i % 2 === 0)
      for (let j = 0; j < 10; j++) {
        const y = Math.round((j * 1024) / 10);
        ctx.globalAlpha = 0.58;
        ctx.fillRect(p - 4, y, 9, 1);
        ctx.fillRect(p, y - 4, 1, 9);
      }
  }
  const t = new T.CanvasTexture(canvas);
  t.wrapS = t.wrapT = T.RepeatWrapping;
  t.repeat.set(20, 20);
  t.colorSpace = T.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
function ruler() {
  const c = document.createElement("canvas");
  c.width = 4096;
  c.height = 128;
  const d = c.getContext("2d");
  d.fillStyle = "#27343e";
  d.font = "bold 25px monospace";
  d.textAlign = "center";
  d.fillRect(0, 0, 4096, 2);
  for (let i = -100; i <= 100; i++) {
    let x = 2048 + i * 20.48;
    d.fillRect(x, 0, 2, i % 10 ? (i % 5 ? 10 : 17) : 30);
    if (i % 10 === 0) d.fillText(String(i * 10), x, 60);
  }
  const map = new T.CanvasTexture(c);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  const mesh = new T.Mesh(
    new T.PlaneGeometry(2, 0.0625),
    new T.MeshBasicMaterial({
      map,
      transparent: true,
      opacity: 0.74,
      depthWrite: false,
    }),
  );
  mesh.position.set(0, -0.18125, 0.00015);
  return mesh;
}
function contactShadow() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d"),
    g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "#000000ae");
  g.addColorStop(0.6, "#00000052");
  g.addColorStop(1, "#00000000");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  return new T.Mesh(
    new T.PlaneGeometry(0.108, 0.052),
    new T.MeshBasicMaterial({
      map: new T.CanvasTexture(c),
      transparent: true,
      depthWrite: false,
    }),
  );
}
async function robot(base, meta) {
  const [desc, res] = await Promise.all([
    fetch(base + "links.json").then((v) => v.json()),
    fetch(base + "links.gz"),
  ]);
  if (!res.ok) throw Error("Could not load the robot geometry");
  const raw = await res.arrayBuffer();
  const buffer =
    new Uint8Array(raw)[0] === 31
      ? await new Response(
          new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip")),
        ).arrayBuffer()
      : raw;
  const dv = new DataView(buffer),
    colors = finishes.map((c) => new T.Color(c)),
    material = new T.MeshStandardMaterial({
      vertexColors: true,
      metalness: 0.33,
      roughness: 0.36,
    });
  return desc.links.map(([name, offset, n, count, wide]) => {
    const geom = new T.BufferGeometry(),
      points = new Float32Array(3 * n),
      normals = new Float32Array(n * 3),
      rgb = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const p = offset + i * 10;
      for (let j = 0; j < 3; j++) {
        points[i * 3 + j] = dv.getInt16(p + 2 * j, true) / 50000;
        normals[i * 3 + j] = dv.getInt8(p + 6 + j) / 127;
      }
      colors[dv.getUint8(p + 9)].toArray(rgb, 3 * i);
    }
    const start = offset + n * 10;
    const indices = wide
      ? new Uint32Array(buffer.slice(start, start + count * 4))
      : new Uint16Array(buffer, start, count);
    geom.setAttribute("position", new T.BufferAttribute(points, 3));
    geom.setAttribute("normal", new T.BufferAttribute(normals, 3));
    geom.setAttribute("color", new T.BufferAttribute(rgb, 3));
    geom.setIndex(new T.BufferAttribute(indices, 1));
    geom.computeBoundingSphere();
    const mesh = new T.Mesh(geom, material);
    mesh.name = name;
    mesh.userData.id = meta.bodies.indexOf(name);
    if (mesh.userData.id < 1) throw Error("Unknown rigid link " + name);
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  });
}
const delta = new T.Vector3();
export async function scene(canvas, base, meta, interact, hover) {
  const renderer = new T.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.65));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.03;
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(32, 1, 0.006, 25);
  camera.up.set(0, 0, 1);
  const pm = new T.PMREMGenerator(renderer),
    room = new RoomEnvironment();
  scene.environment = pm.fromScene(room, 0.04).texture;
  scene.environmentIntensity = 0.66;
  room.dispose();
  pm.dispose();
  scene.background = new T.Color("#c0cbd2");
  scene.fog = new T.FogExp2("#c0cbd2", 0.38);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.14;
  controls.minDistance = 0.095;
  controls.maxDistance = 2.8;
  controls.maxPolarAngle = Math.PI * 0.497;
  controls.zoomToCursor = false;
  controls.screenSpacePanning = true;
  const light = new T.DirectionalLight("#fff6df", 2.1);
  light.castShadow = true;
  light.shadow.mapSize.set(1536, 1536);
  Object.assign(light.shadow.camera, {
    left: -0.52,
    right: 0.52,
    bottom: -0.52,
    top: 0.52,
    near: 0.15,
    far: 3.5,
  });
  light.shadow.normalBias = 0.00048;
  light.shadow.bias = -0.00012;
  light.shadow.radius = 3;
  scene.add(light, light.target);
  const rim = new T.DirectionalLight("#d1e5ff", 1.5);
  rim.position.set(-0.8, 1, 1.4);
  scene.add(rim);
  const ground = new T.Mesh(
    new T.PlaneGeometry(20, 20),
    new T.MeshStandardMaterial({ roughness: 0.9 }),
  );
  ground.receiveShadow = true;
  scene.add(ground, ruler());
  const line = new T.Mesh(
    new T.PlaneGeometry(0.002, 0.3),
    new T.MeshBasicMaterial({ color: "#e55533" }),
  );
  line.position.z = 0.0001;
  scene.add(line);
  const shadows = [contactShadow(), contactShadow()];
  scene.add(...shadows);
  const ball = new T.Mesh(
    new T.SphereGeometry(0.024, 32, 20),
    new T.MeshStandardMaterial({ color: "#f55520", roughness: 0.48 }),
  );
  ball.castShadow = true;
  ball.visible = false;
  scene.add(ball);
  const meshes = await robot(base, meta);
  scene.add(...meshes);
  const ray = new T.Raycaster(),
    uv = new T.Vector2(),
    origin = new T.Vector3(),
    anchor = new T.Vector3(),
    target = new T.Vector3(),
    root = new T.Vector3(0, 0, 0.16),
    fx = new T.ArrowHelper(
      new T.Vector3(0, 0, 1),
      new T.Vector3(),
      0.1,
      0xf55721,
      0.022,
      0.014,
    );
  fx.visible = false;
  scene.add(fx);
  let expiry = 0,
    tool = "orbit",
    surface,
    frame = null,
    drag = null,
    follow = true,
    needs = true;
  const colors = new Map();
  const framing = (aspect) => Math.max(0.78, 0.55 / aspect);
  function resize() {
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    const ratio = framing(width / height) / framing(camera.aspect);
    if (ratio !== 1) {
      camera.position
        .sub(controls.target)
        .multiplyScalar(ratio)
        .add(controls.target);
      controls.update();
    }
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    needs = true;
  }
  new ResizeObserver(resize).observe(canvas);
  resize();
  function view() {
    anchor.copy(root);
    target.copy(root);
    controls.target.copy(root);
    camera.position
      .copy(controls.target)
      .add(
        new T.Vector3(0.63, -0.77, 0.27)
          .normalize()
          .multiplyScalar(framing(camera.aspect)),
      );
    controls.update();
    needs = true;
  }
  function setSurface(name) {
    if (name === surface) return;
    surface = name;
    if (!colors.has(name)) colors.set(name, surfaceTexture(name));
    ground.material.map = colors.get(name);
    ground.material.roughness = name === "Ice" ? 0.25 : 0.93;
    ground.material.needsUpdate = true;
    needs = true;
  }
  const blast = blastEffect(scene);
  function update(f) {
    blast(f.blast);
    // Widen only the follow camera, on simulation time, without changing orbit distance.
    const age = f.blast?.age ?? 0;
    const wide =
      follow && !window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? Math.min(1, age / 14, (98 - age) / 31)
        : 0;
    camera.fov = 32 + wide * 25;
    camera.updateProjectionMatrix();
    frame = f;
    needs = true;
    const { xyz, rot } = f;
    for (const mesh of meshes) {
      const i = mesh.userData.id;
      mesh.position.fromArray(xyz, 3 * i);
      mesh.quaternion.set(
        rot[4 * i + 1],
        rot[4 * i + 2],
        rot[4 * i + 3],
        rot[4 * i],
      );
      mesh.updateMatrixWorld();
    }
    for (let i = 0; i < 2; i++) {
      const foot = meshes.find((m) => m.userData.id === (i ? 25 : 12)),
        shadow = shadows[i];
      shadow.position
        .set(0.011, 0, -0.1848)
        .applyQuaternion(foot.quaternion)
        .add(foot.position);
      shadow.material.opacity = T.MathUtils.clamp(
        1 - shadow.position.z / 0.045,
        0.08,
        0.95,
      );
      shadow.position.z = 0.00025;
      shadow.rotation.z = new T.Euler().setFromQuaternion(
        foot.quaternion,
        "ZYX",
      ).z;
    }
    // Track large height changes without making the camera bob with each step.
    const height = xyz[5];
    root.set(
      xyz[3],
      xyz[4],
      Math.max(0.08, Math.min(0.16, height)) + Math.max(0, height - 0.21),
    );
    // The physics floor is infinite. Shift by whole texture repeats to keep the grid fixed.
    ground.position.set(Math.round(root.x), Math.round(root.y), 0);
    if (follow) {
      if (!f.tick) {
        delta.subVectors(root, anchor);
        camera.position.add(delta);
        controls.target.add(delta);
        anchor.copy(root);
      }
      target.copy(root);
    }
    light.position.copy(root).add(new T.Vector3(0.55, -0.5, 1.45));
    light.target.position.copy(root);
    ball.visible = f.ball;
    if (f.ball) ball.position.fromArray(xyz, 38 * 3);
  }
  function pick(e) {
    const rect = canvas.getBoundingClientRect();
    uv.set(
      (2 * (e.clientX - rect.left)) / rect.width - 1,
      1 - (2 * (e.clientY - rect.top)) / rect.height,
    );
    ray.setFromCamera(uv, camera);
    return ray.intersectObjects(meshes, false)[0];
  }
  // A ground marker is visual only: no additional collision geometry.
  const goal = new T.Group();
  const ink = new T.MeshBasicMaterial({ color: 0xe44a20, side: T.DoubleSide });
  goal.add(
    new T.Mesh(new T.RingGeometry(radius - 0.005, radius, 80), ink),
    new T.Mesh(new T.CircleGeometry(0.008, 24), ink),
  );
  goal.visible = false;
  scene.add(goal);
  if (meta.course)
    canvas.addEventListener(
      "pointerdown",
      (e) => {
        if (!e.shiftKey || e.button !== 0 || tool !== "orbit") return;
        e.stopImmediatePropagation();
        e.preventDefault();
        canvas.focus();
        if (pick(e)) return;
        const hit = ray.intersectObject(ground, false)[0];
        if (hit) interact({ kind: "goal", point: [hit.point.x, hit.point.y] });
      },
      true,
    );
  function strike(kind, hit) {
    if (!frame) return;
    const point =
      hit?.point || origin.set(root.x, root.y, frame.xyz[5] + 0.047);
    const direction = point.clone().sub(camera.position).normalize();
    const body = hit?.object.userData.id || 1;
    interact({
      kind,
      body,
      point: point.toArray(),
      direction: direction.toArray(),
    });
    fx.position.copy(point).addScaledVector(direction, -0.115);
    fx.setDirection(direction);
    fx.visible = true;
    expiry = performance.now() + 360;
    needs = true;
  }
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || tool === "orbit") return;
    const hit = pick(e);
    if (hit) {
      drag = { hit, x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId);
    }
  });
  canvas.addEventListener("pointerup", (e) => {
    if (drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 8)
      strike(tool, pick(e) || drag.hit);
    drag = null;
  });
  canvas.addEventListener("pointercancel", () => (drag = null));
  canvas.addEventListener("pointermove", (e) => {
    if (!e.buttons && frame) {
      const hit = pick(e);
      hover(
        hit
          ? hit.object.name.replace(
              /^([LR])(leg|arm)_/,
              (_, s, l) => `${s === "R" ? "Right" : "Left"} ${l} · `,
            )
          : "",
      );
    }
  });
  canvas.addEventListener("pointerleave", () => hover(""));
  controls.addEventListener("change", () => (needs = true));
  function render(now) {
    if (follow && target.distanceToSquared(anchor) > 1e-10) {
      delta.subVectors(target, anchor).multiplyScalar(0.23);
      anchor.add(delta);
      camera.position.add(delta);
      controls.target.add(delta);
      needs = true;
    }
    if (fx.visible && now > expiry) {
      fx.visible = false;
      needs = true;
    }
    controls.update();
    if (needs) {
      renderer.render(scene, camera);
      needs = false;
    }
    requestAnimationFrame(render);
  }
  setSurface("Lab");
  view();
  requestAnimationFrame(render);
  return {
    update,
    view,
    marker(point) {
      goal.visible = !!point;
      if (point) goal.position.set(...point, 0.00065);
      needs = true;
    },
    throwBall: () => strike("ball"),
    blast: () => {
      const d = root.clone().sub(camera.position);
      d.z = 0;
      if (d.length() < 0.0001) d.set(0, 1, 0);
      interact({
        kind: "blast",
        direction: new T.Vector3(d.y, -d.x, 0).normalize().toArray(),
      });
    },
    settings(s) {
      tool = s.tool;
      controls.enabled = tool === "orbit";
      canvas.style.cursor = controls.enabled ? "grab" : "crosshair";
      if (follow !== s.follow) {
        follow = s.follow;
        if (follow) view();
      }
      setSurface(s.surface);
    },
  };
}
