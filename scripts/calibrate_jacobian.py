"""Least-squares calibration of the WidowX delta-action frame.

Sends small xyz commands, records the world-frame TCP displacement, and fits the 3x3
matrix J with d_world ~= J @ c. The reach primitive inverts J to servo on poses.
"""
import json

import numpy as np

import simpler_env

TASK = "widowx_put_eggplant_in_basket"
CMDS = [(0.02, 0, 0), (-0.02, 0, 0), (0, 0.02, 0), (0, -0.02, 0), (0, 0, 0.02), (0, 0, -0.02)]
REPEATS = 4


def tcp_p(env):
    return np.asarray(env.unwrapped.tcp.pose.p, dtype=float)


env = simpler_env.make(TASK, max_episode_steps=60, control_freq=5)
env.reset(seed=2220)
for _ in range(5):
    env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))

C, D = [], []
for _ in range(REPEATS):
    for cmd in CMDS:
        before = tcp_p(env)
        env.step(np.array([cmd[0], cmd[1], cmd[2], 0, 0, 0, -1.0]))
        after = tcp_p(env)
        C.append(cmd)
        D.append(after - before)

C = np.asarray(C)
D = np.asarray(D)
J, res, rank, _ = np.linalg.lstsq(C, D, rcond=None)
print("J (rows: command xyz, cols: world xyz)")
print(np.round(J.T, 3))
print("rank", rank, "residual", np.round(res, 6))
print("det", round(float(np.linalg.det(J.T)), 4))
# Check how well the fitted model reproduces the observations
pred = C @ J
err = np.abs(pred - D).max()
print("max abs fit error (m):", round(float(err), 4))
json.dump({"J_T": np.round(J.T, 5).tolist()}, open("/tmp/reach_jacobian.json", "w"))
env.close()
