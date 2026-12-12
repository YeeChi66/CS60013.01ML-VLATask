"""Calibrate how a commanded xyz delta moves the TCP and the object in SimplerEnv.

Runs one WidowX episode, pokes each axis with a fixed delta, and prints the observed
world-frame displacement. Needed before the scripted reach primitive can servo on
privileged poses.
"""
import numpy as np

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict  # noqa: F401

TASK = "widowx_put_eggplant_in_basket"


def pose(env):
    u = env.unwrapped
    tcp = np.asarray(u.tcp.pose.p, dtype=float)
    src = np.asarray(u.source_obj_pose.p, dtype=float)
    tgt = np.asarray(u.target_obj_pose.p, dtype=float)
    return tcp, src, tgt


def step(env, xyz):
    action = np.array([xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0, -1.0])
    obs, reward, success, truncated, info = env.step(action)
    return obs, success, truncated, info


env = simpler_env.make(TASK, max_episode_steps=60, control_freq=5)
obs, info = env.reset(seed=2220)
for _ in range(5):
    step(env, (0, 0, 0))
tcp0, src0, tgt0 = pose(env)
print("tcp0", np.round(tcp0, 4), "src0", np.round(src0, 4), "tgt0", np.round(tgt0, 4))
print("src-tgt xy", np.round(src0[:2] - tgt0[:2], 4), "src-tgt z", round(float(src0[2] - tgt0[2]), 4))

for axis, vec in (("+x", (0.02, 0, 0)), ("+y", (0, 0.02, 0)), ("+z", (0, 0, 0.02))):
    before_tcp, before_src, _ = pose(env)
    step(env, vec)
    after_tcp, after_src, _ = pose(env)
    print(f"{axis} cmd 0.02 -> d_tcp {np.round(after_tcp - before_tcp, 4)} d_src {np.round(after_src - before_src, 4)}")

for axis, vec in (("-x", (-0.02, 0, 0)), ("-y", (0, -0.02, 0)), ("-z", (0, 0, -0.02))):
    before_tcp, before_src, _ = pose(env)
    step(env, vec)
    after_tcp, after_src, _ = pose(env)
    print(f"{axis} cmd 0.02 -> d_tcp {np.round(after_tcp - before_tcp, 4)} d_src {np.round(after_src - before_src, 4)}")

print("contact:", env.unwrapped.tcp.pose.p)
env.close()
