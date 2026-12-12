"""List scene actors near the target to find the container walls."""
import numpy as np

import simpler_env

for task, seed in (("widowx_put_eggplant_in_basket", 2220), ("widowx_spoon_on_towel", 1120)):
    env = simpler_env.make(task, max_episode_steps=20, control_freq=5)
    env.reset(seed=seed)
    u = env.unwrapped
    tgt = np.asarray(u.target_obj_pose.p, dtype=float)
    print("==", task, "target", np.round(tgt, 3))
    scene = getattr(u, "_scene", None)
    actors = []
    for getter in ("get_actors", "actors"):
        if scene is not None and hasattr(scene, getter):
            value = getattr(scene, getter)
            actors = value() if callable(value) else value
            break
    print("  n actors:", len(actors))
    for actor in actors:
        try:
            name = getattr(actor, "name", type(actor).__name__)
            pose = np.asarray(actor.pose.p, dtype=float)
            if np.linalg.norm(pose[:2] - tgt[:2]) > 0.4:
                continue
            size = None
            for attr in ("get_bbox", "bbox"):
                if hasattr(actor, attr):
                    val = getattr(actor, attr)
                    val = val() if callable(val) else val
                    size = np.asarray(val, dtype=float).ravel()
                    break
            print(f"  {name:34s} p={np.round(pose, 3)} bbox={None if size is None else np.round(size, 3)}")
        except Exception as exc:
            print(f"  <{type(exc).__name__}: {exc}>")
    env.close()