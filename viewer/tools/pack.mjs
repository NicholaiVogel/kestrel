// Simplify render geometry per link. The MuJoCo collision model is unaffected.
import { MeshoptSimplifier as opt } from "meshoptimizer";
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
await opt.ready;
const source = readFileSync("public/robot.bin"),
  meta = JSON.parse(readFileSync("public/robot.json"));
const parts = [];
let length = 0,
  total = 0;
meta.links = meta.links.map(([name, start, n, count, wide]) => {
  const xyz = new Float32Array(n * 3),
    attr = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < 3; j++) {
      xyz[3 * i + j] = source.readInt16LE(start + 10 * i + j * 2) / 50000;
      attr[4 * i + j] = source.readInt8(start + 10 * i + j + 6) / 127;
    }
    attr[4 * i + 3] = source[start + 10 * i + 9];
  }
  const original = Uint32Array.from({ length: count }, (_, i) =>
    wide
      ? source.readUInt32LE(start + 10 * n + 4 * i)
      : source.readUInt16LE(start + 10 * n + 2 * i),
  );
  const [ix] = opt.simplifyWithAttributes(
    original,
    xyz,
    3,
    attr,
    4,
    [0.12, 0.12, 0.12, 8],
    null,
    Math.floor((count * 0.23) / 3) * 3,
    0.00023,
    ["ErrorAbsolute", "Permissive"],
  );
  const [map, size] = opt.compactMesh(ix);
  const out = Buffer.alloc(10 * size);
  for (let i = 0; i < n; i++)
    if (map[i] < size)
      source.copy(out, map[i] * 10, start + i * 10, start + i * 10 + 10);
  const index = Buffer.from((size >= 65535 ? ix : new Uint16Array(ix)).buffer);
  parts.push(out, index);
  total += ix.length / 3;
  const offset = length;
  length += out.length + index.length;
  return [name, offset, size, ix.length, size >= 65535];
});
writeFileSync("public/links.gz", gzipSync(Buffer.concat(parts), { level: 9 }));
writeFileSync("public/links.json", JSON.stringify(meta));
console.log("triangles", total, "size", length);
