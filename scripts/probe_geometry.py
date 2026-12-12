"""What target geometry does SimplerEnv expose? Needed to derive lift/tolerance."""
import numpy as np

import simpler_env

for task in ("widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"):
    env = simpler_env.make(task, max_episode_steps=20, control_freq=5)
    env.reset(seed=1120 if "spoon" in task else 2220)
    u = env.unwrapped
    print("==", task)
    names = [n for n in dir(u) if any(k in n.lower() for k in ("target", "source", "bbox", "size", "obj"))]
    print("  attrs:", names[:40])
    for name in ("target_obj", "source_obj"):
        obj = getattr(u, name, None)
        if obj is None:
            print(f"  {name}: None")
            continue
        info = {"type": type(obj).__name__}
        for attr in ("pose", "get_pose", "bbox", "size", "half_size", "scale", "initial_pose"):
            try:
                value = getattr(obj, attr)
                info[attr] = value if not callable(value) else value()
            except Exception as exc:
                info[attr] = f"<{type(exc).__name__}>"
        print(f"  {name}: {info}")
    print("  target pose p:", np.round(np.asarray(u.target_obj_pose.p), 4))
    env.close()
