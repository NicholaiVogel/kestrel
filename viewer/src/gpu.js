import shader from "./infer.wgsl?raw";
export async function createGpu(meta) {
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
  const code = shader.replace(/\$(\w+)/g, (_, name) => {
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
    input = alloc(359 * 4, U.STORAGE | U.COPY_DST),
    result = alloc(84 * 4, U.STORAGE | U.COPY_SRC),
    staging = alloc(84 * 4, U.COPY_DST | U.MAP_READ);
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [weights, input, result].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    })),
  });
  const data = new Float32Array(359);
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
      data.set(memory, 295);
      device.queue.writeBuffer(input, 0, data);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(1);
      pass.end();
      enc.copyBufferToBuffer(result, 0, staging, 0, 84 * 4);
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
