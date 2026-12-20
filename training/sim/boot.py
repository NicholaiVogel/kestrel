import os

os.environ["TORCH_COMPILE_DISABLE"] = "1"
from world import *

sys.path[:0] = [str(P.parent / "vendor/MimicKit/mimickit")]
os.environ["WANDB_MODE"] = "disabled"
import yaml, gymnasium.spaces as spaces
from envs import base_env, deepmimic_env
from learning import base_agent, ppo_agent
from util import mp_util

mp_util.init(0, 1, "cpu", 0)
