"""Our own task modifications, registered in ManiSkill (imported by evaluate.py)."""
import numpy as np, torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.envs.tasks.tabletop.pull_cube_tool import PullCubeToolEnv

@register_env("PullCubeToolRot-v1", max_episode_steps=100)
class PullCubeToolRotEnv(PullCubeToolEnv):
    """PullCubeTool, but the L-shaped tool lies at a random rotation about the vertical axis (within +-60 degrees)."""
    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        b = len(env_idx)
        yaw = (torch.rand(b, device=self.device) * 2 - 1) * (np.pi / 3)
        zeros = torch.zeros_like(yaw)
        q = torch.stack([torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)], -1)
        self.l_shape_tool.set_pose(Pose.create_from_pq(p=self.l_shape_tool.pose.p, q=q))
