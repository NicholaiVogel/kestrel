import shader from "./infer.wgsl?raw";
import commandShader from "./drive.wgsl?raw";
export async function createGpu(meta) {
  const obsSize = meta.drive ? (meta.course ? 101 : 100) : 295,
    outSize = meta.drive && !meta.one ? 116 : 84,
    inputSize = obsSize + outSize - 20;
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw Error("No WebGPU adapter");
  const device = await adapter.requestDevice();
  let lost = false;
  device.lost.then(() => (lost = true));
  device.onuncapturederror = (e) => {
    lost = true;
    console.error(e.error);
  };
  const map = Object.fromEntries(
    Object.entries(meta.offsets).map(([key, [offset]]) => [
      key.replaceAll(".", "_"),
      offset,
    ]),
  );
  if (meta.drive && !meta.yawRate)
    Object.assign(map, { turn_weight: 0, center: 0, basis: 0 });
  if (meta.drive) {
    for (const k of [0, 2, 4])
      for (const field of ["weight", "bias"]) map[`storm_${k}_${field}`] ??= 0;
    map.intent_weight ??= 0;
    map.mix_weight ??= 0;
    if (meta.one) {
      map.mean = 0;
      map.std = 0;
    }
    map.adapter ??= 0;
    map.sense ??= 0;
    map.head_weight ??= 0;
    map.turn_weight ??= 0;
  }
  const code = (
    meta.drive && !meta.one
      ? commandShader
          .replace("OMNI_ENABLED", String(!!meta.omni))
          .replace("FUSE_ENABLED", String(!!meta.offsets.sense))
          .replace("STORM_ENABLED", String(!!meta.storm))
          .replace("COURSE_ENABLED", String(!!meta.course))
          .replaceAll("OBS_LEN", obsSize + "u")
          .replaceAll("YAW_RATE", String(meta.yawRate || 1.0) + "f")
      : shader
          .replace("IS_COMMAND", String(!!meta.one))
          .replaceAll("INPUT_SIZE", obsSize + "u")
  ).replace(/\$(\w+)/g, (_, name) => {
    if (!(name in map)) throw Error(name);
    return map[name] + "u";
  });
  const module = device.createShaderModule({ code });
  const errors = (await module.getCompilationInfo()).messages.filter(
    (m) => m.type === "error",
  );
  if (errors.length)
    throw Error(errors.map((m) => `${m.lineNum}: ${m.message}`).join("\n"));
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: { module, entryPoint: "main" },
  });
  const U = GPUBufferUsage,
    alloc = (size, usage) => device.createBuffer({ size, usage });
  const weights = alloc(meta.weights * 4, U.STORAGE | U.COPY_DST),
    input = alloc(inputSize * 4, U.STORAGE | U.COPY_DST),
    result = alloc(outSize * 4, U.STORAGE | U.COPY_SRC),
    staging = alloc(outSize * 4, U.COPY_DST | U.MAP_READ);
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [weights, input, result].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    })),
  });
  const data = new Float32Array(inputSize);
  return {
    info: adapter.info?.vendor,
    backend: adapter.info?.isFallbackAdapter ? "WebGPU (software)" : "WebGPU",
    load(values) {
      if (values.length !== meta.weights) throw Error("Weight mismatch");
      device.queue.writeBuffer(weights, 0, values);
    },
    async run(obs, memory) {
      if (lost) throw Error("GPU device lost");
      data.set(obs);
      data.set(memory, obsSize);
      device.queue.writeBuffer(input, 0, data);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(1);
      pass.end();
      enc.copyBufferToBuffer(result, 0, staging, 0, outSize * 4);
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(staging.getMappedRange()).slice();
      staging.unmap();
      if (lost || !out.every(Number.isFinite))
        throw Error("WebGPU computation failed");
      return out;
    },
    destroy() {
      device.destroy();
    },
  };
}
