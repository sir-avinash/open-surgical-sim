"""Experimental Peg Board runtime with measured three-seed oracle outcomes.

Default physical contact mode only. Newton geometry, CPU Warp coupled rows,
and force-capped attachments; source loaded equivalence is not established.
"""
import xml.etree.ElementTree as ET
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from .peg_board_scene import PegBoardScene
from surgical_sim.assets import asset_path
from surgical_sim.robots.rotations import bullet_euler
from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.tasks.peg_board_attachment import PegBoardAttachment
from surgical_sim.tasks import peg_board_bimanual_rl as contracts


class BiPegBoard(PegBoardScene):
    CONTACT_PROFILE = replace(PegBoardScene.CONTACT_PROFILE, jaw_box_margin=.001)
    MOTOR_CONTROLLER = WarpCoupledContactMotor
    SOURCE_ACTION_IK = True
    ACTION_SIZE = 10
    action_size = 10
    distance_threshold = .025
    max_episode_steps = 100
    block_gripper = False
    has_object = True

    def __init__(self, seed=None):
        from gymnasium import spaces
        self.action_space = spaces.Box(-1., 1., shape=(10,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, shape=(35,), dtype=np.float64),
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64)})
        self.attachment = None
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self, seed=None):
        if self.attachment is not None:
            self.attachment.close()
        rng = self.rng if seed is None else np.random.RandomState(seed)
        super().__init__(controller_factory=self.MOTOR_CONTROLLER, rng=rng)
        self.link_names = {}
        for source_id, path in ((6, 'peg_board_bimanual/ring_peg.urdf'),
                                (8, 'ring_peg_board_bimanual/ring.urdf')):
            self.link_names[source_id] = [j.find('child').get('link') for j in ET.parse(asset_path(path, 'dev')).findall('joint')]
        for _ in range(60):
            self.robot.step()
        self.goal = contracts.goal(self.source_pose(6, 1)[:3])
        points = [self.source_pose(8, i) for i in (1, 2)]
        eefs = [self.robot.link_pose(p + '_tool_yaw_link') for p in ('psm', 'psm2')]
        self._waypoints, self.subgoals = contracts.waypoints(
            [p[:3] for p in points], [bullet_euler(p[3:])[2] for p in points],
            [bullet_euler(p[3:])[2] for p in eefs],
            [self.source_pose(6, i)[:3] for i in (4, 5)], self.goal, self.rng)
        self._waypoints_done = [False] * len(self._waypoints)
        self.attachment_history = []
        self.attachment = PegBoardAttachment(self._attach, self._collision_filter, [7, 8, 9], 8)
        self.elapsed_steps = 0
        return self._get_obs()

    def _marker_position(self, fk, joints):
        name = joints[1].find('child').get('link')
        position = fk[name][:3, 3].astype(np.float32).astype(float)
        return contracts.goal(position)

    def source_pose(self, source_id, link=-1):
        name = 'baseLink' if link == -1 else self.link_names[source_id][link]
        body = self.source_bodies[source_id][name]
        pose = self.robot.state.body_q.numpy()[body].astype(float)
        if link == -1:
            pose[:3] += Rotation.from_quat(pose[3:]).apply(self.robot.model.body_com.numpy()[body])
        return pose

    def _get_obs(self):
        q = self.robot.measured_joints()
        robot = []
        for prefix in ('psm', 'psm2'):
            pose = self.robot.link_pose(prefix + '_tool_yaw_link')
            robot.extend(np.r_[pose[:3], bullet_euler(pose[3:]),
                               -q[prefix + '_tool_gripper1_joint'] + q[prefix + '_tool_gripper2_joint']])
        points = [self.source_pose(8, i) for i in (1, 2)]
        return contracts.observation(robot, self.source_pose(8)[:3],
                                     [p[:3] for p in points], [bullet_euler(p[3:]) for p in points], self.goal)

    def object_contacts(self, arm):
        prefix = ('psm', 'psm2')[arm]
        jaws = [self.robot.bodies[prefix + f'_tool_gripper{i}_link'] for i in (1, 2)]
        result = [[], []]
        for source_id in (7, 8, 9):
            touching = self._touching_bodies(jaws, self.source_bodies[source_id].values())
            for jaw, contact in enumerate(touching):
                if contact:
                    result[jaw].append(source_id)
        return result

    def _touching_bodies(self, jaws, objects):
        # Source getContactPoints uses reported membership, including positive
        # separation distances; it does not filter for penetrating contacts.
        return self.robot.motor_controller.touching_bodies(jaws, objects, max_distance=None)

    def _collision_filter(self, arm, enabled):
        raise NotImplementedError('Peg Board approximate contact mode is not implemented')

    def _attach(self, arm, frame_object, child_object, force):
        parent = self.robot.bodies[('psm', 'psm2')[arm] + '_tool_yaw_link']
        child = self.source_bodies[child_object]['baseLink']
        weld = WarpBoundedWeld(self.robot, parent, child, max_force=force)
        if frame_object != child_object:
            # Original source computes the parent anchor from the contacted
            # body, but sets the constraint child to the selected task ring.
            frame_body = self.source_bodies[frame_object]['baseLink']
            mapping = self.robot.solver.mjc_body_to_newton.numpy()[0]
            native = int(np.flatnonzero(mapping == frame_body)[0])
            parent_rotation = Rotation.from_matrix(weld.data.xmat[weld.native_parent].reshape(3, 3))
            weld.offset = parent_rotation.inv().apply(weld.data.xipos[native] - weld.data.xipos[weld.native_parent])
            weld.relative_rotation = parent_rotation.inv() * Rotation.from_matrix(weld.data.xmat[native].reshape(3, 3))
        self.attachment_history.append(weld)
        return weld

    def get_oracle_action(self, observation):
        return contracts.oracle_action(observation, self._waypoints, self._waypoints_done)

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        return contracts.reward(achieved_goal, desired_goal)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (10,) or not np.isfinite(action).all():
            raise ValueError('Expected finite action (10,)')
        action = np.clip(action, -1, 1)
        self.command_action(action, block_gripper=self.block_gripper)
        for arm in (0, 1):
            self.attachment.command(arm, action[arm * 5 + 4], self.object_contacts(arm), blocked=self.block_gripper)
        for _ in range(48):
            self.robot.step()
        arm = self.attachment.activated
        contacts = self.object_contacts(arm) if arm >= 0 else [[], []]
        self.attachment.update(self.source_pose(8)[2], self.goal[2], contacts,
                               blocked=self.block_gripper, has_object=self.has_object)
        self.elapsed_steps += 1
        obs = self._get_obs()
        success = contracts.is_success(obs['achieved_goal'], self.goal)
        truncated = self.elapsed_steps >= self.max_episode_steps
        return obs, self.compute_reward(obs['achieved_goal'], self.goal), truncated, {
            'is_success': success, 'TimeLimit.truncated': truncated, 'backend': 'newton'}

    def close(self):
        if self.attachment is not None:
            self.attachment.close()
        super().close()


# Retain the diagnostic constructor name used before factory registration.
PegBoard = BiPegBoard
