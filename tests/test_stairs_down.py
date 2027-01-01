"""Where the robots of the up-and-down stair task start, and how they count steps (CPU).

In a file of its own because its simulation needs about as much memory as the one in
test_stairs.py, and both at once are too much for GitHub's standard machine.
"""

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import mjlab.tasks  # noqa: F401  Discovers the task plugins.

from mjlab_microduck.wonderduck.tasks import stair_terms as terms
from mjlab_microduck.wonderduck.tasks.stair_terrain import FIRST_RISER_X, NUM_STEPS


def test_descending_robots_start_high_face_downhill_and_count_treads_downward():
    cfg = load_env_cfg("Mjlab-StairsUpDown-Wonderduck")
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 16
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        stairs, robot = terms.stair_map(env), env.scene["robot"]
        down = stairs.descending
        assert down.any() and (~down).any()
        assert robot.data.heading_w[down].abs().min() > 2.5
        assert robot.data.heading_w[~down].abs().max() < .6
        # A climbing robot never starts past the top; a descending one never starts on the approach.
        local = stairs.local(robot.data.root_link_pos_w)
        assert local[down, 0].min() > FIRST_RISER_X
        index = torch.tensor([0., 3., NUM_STEPS]).repeat(env.num_envs, 1)
        progress = stairs.progress(index)
        assert progress[~down].tolist() == [[0., 3., NUM_STEPS]] * int((~down).sum())
        assert progress[down].tolist() == [[NUM_STEPS, NUM_STEPS - 3., 0.]] * int(down.sum())
        # Past the far end the command stops, whatever was sampled.
        top = FIRST_RISER_X + (NUM_STEPS - 1) * stairs.tread_depth
        x = torch.where(down, torch.full_like(top, .1), top + .4)
        assert stairs.finished(x).all()
        assert not stairs.finished(torch.where(down, top + .4, torch.full_like(top, .1))).any()
        critic = env.observation_manager.compute()["critic"]
        assert critic.shape[1] == 87
    finally:
        env.close()
