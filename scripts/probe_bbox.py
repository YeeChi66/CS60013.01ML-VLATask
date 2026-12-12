"""Print the target/source bounding boxes so lift and tolerance can be derived from geometry."""
import numpy as np

import simpler_env

for task, seed in (("widowx_spoon_on_towel", 1120), ("widowx_put_eggplant_in_basket", 2220)):
    env = simpler_env.make(task, max_episode_steps=20, control_freq=5)
    env.reset(seed=seed)
    u = env.unwrapped
    print("==", task)
    for name in ("episode_target_obj_bbox_world", "episode_source_obj_bbox_world",
                 "episode_model_bbox_sizes", "episode_obj_heights_after_settle",
                 "episode_target_obj_xyz_after_settle", "episode_source_obj_xyz_after_settle"):
        try:
            value = getattr(u, name)
            arr = np.asarray(value, dtype=object)
            print(f"  {name}: shape={arr.shape} value={np.round(np.asarray(value, dtype=float), 3) if arr.size < 20 else 'big'}")
            if arr.size < 20:
                pass
        except Exception as exc:
            print(f"  {name}: <{type(exc).__name__}: {exc}>")
    print("  target pose:", np.round(np.asarray(u.target_obj_pose.p), 4))
    print("  source pose:", np.round(np.asarray(u.source_obj_pose.p), 4))
    env.close()
