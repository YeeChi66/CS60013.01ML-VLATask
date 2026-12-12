"""Can we measure the target's true top surface (including thin walls)?

Tries the SAPIEN entity components of the target actor and reports each component's
world-space bounding box, then the top z over all of them.
"""
import numpy as np

import simpler_env

for task, seed in (("widowx_put_eggplant_in_basket", 2220), ("widowx_spoon_on_towel", 1120)):
    env = simpler_env.make(task, max_episode_steps=20, control_freq=5)
    env.reset(seed=seed)
    u = env.unwrapped
    tgt = np.asarray(u.target_obj_pose.p, dtype=float)
    print("==", task)
    print("  target name:", getattr(u, "episode_target_obj", None), "| objs:", getattr(u, "episode_objs", None))
    scene = getattr(u, "_scene", None)
    print("  scene attrs:", [a for a in dir(scene) if not a.startswith("__")][:25])
    actors = {}
    for attr in ("actors", "_actors"):
        value = getattr(scene, attr, None)
        if isinstance(value, dict):
            actors = value
            print(f"  scene.{attr} dict keys:", list(actors.keys())[:20])
            break
    if not actors:
        for getter in ("get_all_actors", "get_actors"):
            fn = getattr(scene, getter, None)
            if callable(fn):
                try:
                    got = fn()
                    print(f"  scene.{getter}() -> {len(got)}")
                    actors = {getattr(a, "name", str(i)): a for i, a in enumerate(got)}
                except Exception as exc:
                    print(f"  scene.{getter}() failed: {exc}")
    name = getattr(u, "episode_target_obj", None)
    actor = actors.get(name) if isinstance(name, str) else None
    if actor is None:
        near = sorted(actors.values(), key=lambda a: np.linalg.norm(np.asarray(a.pose.p, dtype=float)[:2] - tgt[:2]))[:3]
        actor = near[0] if near else None
        print("  fallback actor:", getattr(actor, "name", None))
    if actor is None:
        print("  no actor found")
        env.close()
        continue
    print("  actor:", getattr(actor, "name", "?"), "pose", np.round(np.asarray(actor.pose.p, dtype=float), 3))
    tops = []
    for comp in actor.entity.get_components():
        try:
            box = comp.get_bounding_box()
            lo = np.asarray(box.min, dtype=float)
            hi = np.asarray(box.max, dtype=float)
            pose = np.asarray(comp.get_pose(), dtype=float)
            # world transform of the component: pose matrix (SAPIEN Pose ram)
            mat = np.eye(4)
            mat[:3, :3] = pose[:3, :3] if pose.ndim == 2 else np.eye(3)
            mat[:3, 3] = pose[:3, 3] if pose.ndim == 2 else np.zeros(3)
            corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            world = (mat @ corners.T).T[:, :3]
            tops.append(world[:, 2].max())
            print(f"    {type(comp).__name__:12s} type={comp.type} local=({np.round(lo,3)}..{np.round(hi,3)}) "
                  f"world_top={world[:, 2].max():.3f}")
        except Exception as exc:
            print(f"    <{type(exc).__name__}: {exc}>")
    if tops:
        print(f"  TRUE TOP z={max(tops):.3f}  (target pose z={tgt[2]:.3f}, bbox-derived top={tgt[2]:.3f})")
    env.close()
