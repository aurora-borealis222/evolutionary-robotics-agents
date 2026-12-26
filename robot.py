"""RobotAPI: the ONLY object an evolved program sees. Sensors and planner, no ground truth."""
import numpy as np, cv2, sapien
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver

class RobotAPI:
    def __init__(self, env):
        self._env = env
        self._planner = PandaArmMotionPlanningSolver(
            env, vis=False, print_env_info=False,
            base_pose=env.unwrapped.agent.robot.pose)

    def find_color(self, color):
        """color: 'red' | 'green' | 'blue'. Returns (xyz of object centre, yaw) from RGB-D, or None."""
        obs = self._env.unwrapped.get_obs()
        data = obs["sensor_data"]["base_camera"]
        par = obs["sensor_param"]["base_camera"]
        rgb = data["rgb"][0].cpu().numpy().astype(float)
        depth = data["depth"][0, ..., 0].cpu().numpy() / 1000.0   # mm -> m
        K = par["intrinsic_cv"][0].cpu().numpy()
        E = par["extrinsic_cv"][0].cpu().numpy()                  # world -> camera, 3x4
        i = {"red": 0, "green": 1, "blue": 2}[color]
        others = [c for c in range(3) if c != i]
        mask = (rgb[..., i] > 60) & (rgb[..., i] > 1.8 * rgb[..., others].max(-1)) & (depth > 0)
        v, u = np.nonzero(mask)
        if len(u) < 20:
            return None
        z = depth[v, u]
        cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
        pts = (cam - E[:, 3]) @ E[:, :3]                          # camera -> world
        pts = pts[(pts[:, 2] > 0.005) & (pts[:, 2] < 0.2)]
        if len(pts) < 20:
            return None
        top_z = np.percentile(pts[:, 2], 95)
        top = pts[pts[:, 2] > top_z - 0.004]
        (cx, cy), _, angle = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
        yaw = np.deg2rad(angle % 90)
        if yaw > np.pi / 4:
            yaw -= np.pi / 2
        return np.array([cx / 1000, cy / 1000, top_z / 2]), float(yaw)

    def color_points(self, color):
        """All 3D points (world frame, array Nx3) seen by the depth camera on pixels of this colour.
        Use it for objects whose shape matters (not only the centre). Empty array if nothing is seen."""
        obs = self._env.unwrapped.get_obs()
        data = obs["sensor_data"]["base_camera"]
        par = obs["sensor_param"]["base_camera"]
        rgb = data["rgb"][0].cpu().numpy().astype(float)
        depth = data["depth"][0, ..., 0].cpu().numpy() / 1000.0
        K = par["intrinsic_cv"][0].cpu().numpy()
        E = par["extrinsic_cv"][0].cpu().numpy()
        i = {"red": 0, "green": 1, "blue": 2}[color]
        others = [c for c in range(3) if c != i]
        mask = (rgb[..., i] > 60) & (rgb[..., i] > 1.8 * rgb[..., others].max(-1)) & (depth > 0)
        v, u = np.nonzero(mask)
        if len(u) == 0:
            return np.zeros((0, 3))
        z = depth[v, u]
        cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
        pts = (cam - E[:, 3]) @ E[:, :3]
        return pts[(pts[:, 2] > 0.005) & (pts[:, 2] < 0.3)]

    def move(self, xyz, yaw=0.0):
        """Top-down TCP move in world frame. Returns False if planning fails."""
        pose = sapien.Pose(np.asarray(xyz, float), [0, np.cos(yaw / 2), np.sin(yaw / 2), 0])
        return self._planner.move_to_pose_with_screw(pose) != -1

    def open(self):
        self._planner.open_gripper()

    def close(self):
        self._planner.close_gripper()
