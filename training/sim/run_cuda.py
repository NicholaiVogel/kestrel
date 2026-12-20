"""One GPU work slice. Only a completed source run can seed the separate CUDA branch."""

from cuda_ppo import *


def cpuopt(gpu, key):
    state = copy.deepcopy(optimizer(gpu, key).state_dict())
    for row in state["state"].values():
        for k, v in row.items():
            if torch.is_tensor(v):
                row[k] = v.detach().cpu()
    for group in state["param_groups"]:
        group.update(capturable=False, foreach=None, fused=None)
    return state
