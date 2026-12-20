import os, sys, time, json
from pathlib import Path

G = Path(__file__).resolve().parent
os.environ["WARP_CACHE_PATH"] = str(G / "cache")
sys.path[:0] = [str(G.parent / "sim")]
from cuda_ppo import *
import warp as wp, mujoco_warp as mw

wp.config.quiet = True
wp.config.kernel_cache_dir = str(G / "cache")
wp.init()
wp.set_device("cuda:0")
stream = wp.get_stream()
tstream = wp.stream_to_torch(stream)
torch.cuda.set_stream(tstream)
assert torch.cuda.current_stream().cuda_stream == stream.cuda_stream != 0


def model():
    cpu = mj.MjModel.from_xml_path(str(P.parent / "simulation/Inertial.xml"))
    cpu.geom_friction[np.r_[0, pads], 0] = nom[2]
    assert cpu.opt.timestep == 0.001 and cpu.nv == 46 and cpu.nq == 51 and cpu.neq == 6
    return cpu, mw.put_model(cpu)


if __name__ == "__main__":
    cpu, modelgpu = model()
    print(
        "model",
        cpu.nv,
        cpu.nq,
        cpu.neq,
        cpu.ngeom,
        wp.get_device(),
        modelgpu.opt.cone,
        modelgpu.opt.iterations,
    )
    d = mw.make_data(cpu, nworld=96, nconmax=32, njmax=192)
    for obj, ls in [
        (
            d,
            "qpos qvel ctrl sensordata xpos xquat xmat nacon nefc qacc_warmstart solver_niter time",
        ),
        (d.contact, "geom dim dist pos efc_address worldid"),
        (d.efc, "force"),
    ]:
        for k in ls.split():
            t = getattr(obj, k, None)
            print(k, (t.dtype, t.shape) if hasattr(t, "shape") else t)
    wp.to_torch(d.qpos).copy_(torch.as_tensor(q0, device="cuda"))
    t = time.monotonic()
    mw.step(modelgpu, d)
    wp.synchronize()
    print("warm", time.monotonic() - t, d.time.numpy()[:3], d.nacon.numpy())
    with wp.ScopedCapture() as graph:
        mw.step(modelgpu, d)
    wp.capture_launch(graph.graph)
    wp.synchronize()
    print("graph", d.time.numpy()[:3], d.qpos.numpy()[0, :7])
