"""NeedlePick with measured tool-vs-support contact and a no-press grasp (new variant).

The source-fidelity port (surgical_sim.envs.needle_pick.NeedlePick) is untouched. Measurement of
that port showed tool-vs-pad/table/tray collision is ENABLED
(MuJoCo contype/conaffinity pass, no body-pair exclusion) and nothing tunnels, but the source oracle
commands the jaw tips 0.5 mm-sim (0.1 mm SI) BELOW the pad top, so the jaws are driven into the pad
and held up by pad contact for 70-111 physics ticks per episode (contact depth ~5.4e-5 sim, 0.011 mm SI).

What this variant changes (physics, assets, and success predicate are the stock ones):
  * grasp height: the closed-loop oracle commands the jaw tips TIP_CLEARANCE above the support
    surface (pad top, read from the scene), instead of the needle-centreline-derived height that lands
    below the surface. The 1.4 mm-thick jaw plates then straddle the 1.24 mm wire from the sides, at a
    height where the plates overlap the upper two thirds of the wire; they never touch the pad.
  * the oracle is re-planned from the observation every step (needle pose, jaw state), with a
    state machine: above -> descend -> close -> lift/carry, and falls back to 'above' with open jaws
    if the needle is no longer between the jaws during the lift.
  * a ContactMeter records, at every physics tick, the tool-vs-support contact depth and the lowest
    tool vertex clearance; info carries the running maxima.
Units: simulator units, SCALING=5 (SI = sim/5).
"""
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.envs.needle_pick import NeedlePick, wrap
from surgical_sim.backends.coupled_motor import CoupledContactMotor
from vantage.validation.contact_meter import ContactMeter

JAW_LEN = .051            # eef (tool_yaw) origin to jaw tip along the tool axis: box centre .0255 + half-length .0255
TIP_CLEARANCE = .0008     # sim units (0.16 mm SI) of air between jaw tips and pad; 0.0015 (0.3 mm SI) drops the needle on lift
APPROACH_LIFT = .025      # sim units (5 mm SI) above grasp height for the pre-grasp pose


class NeedlePickContact(NeedlePick):
    def __init__(self, seed=None, attachment='bounded', controller_factory=CoupledContactMotor,
                 tip_clearance=TIP_CLEARANCE, max_episode_steps=None):
        self.tip_clearance = tip_clearance
        self.meter = None
        if max_episode_steps is not None:
            self.max_episode_steps = max_episode_steps
        super().__init__(seed=seed, attachment=attachment, controller_factory=controller_factory)

    def reset(self, seed=None):
        obs = super().reset(seed)
        self.meter = ContactMeter(self.robot)
        self.meter.hook(lambda: self.elapsed_steps)
        self.pad_top, _ = self.meter._surface_top(self._waypoint_pose()[:2])
        self.phase = 'above'; self.phase_steps = 0
        return obs

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        self._waypoints = [None] * 4   # source open-loop plan is not used by this variant

    def step(self, action):
        obs, r, done, info = super().step(action)
        info.update(tool_support_max_depth_sim=self.meter.max_contact_depth,
                    tool_support_contact_ticks=self.meter.tool_support_contacts)
        return obs, r, done, info

    # ---- closed-loop oracle (observation only) ----
    def get_oracle_action(self, obs):
        o = obs['observation']
        eef, jaw = o[:3], o[6]
        needle, wp, wp_euler = o[7:10], o[13:16], o[16:19]
        goal = obs['desired_goal']
        s = self.SCALING
        grasp_z = self.pad_top + self.tip_clearance + JAW_LEN
        yaw_obj = wp_euler[2]
        yaw = yaw_obj if abs(wrap(yaw_obj - o[5])) < abs(wrap(yaw_obj + np.pi - o[5])) else wrap(yaw_obj + np.pi)
        above = np.r_[wp[:2], grasp_z + APPROACH_LIFT]
        low = np.r_[wp[:2], grasp_z]
        near = lambda t, tol: np.linalg.norm(eef - t) < tol
        ph = self.phase
        if ph == 'above':
            tgt, g = above, .5
            if near(tgt, .004) and abs(wrap(yaw - o[5])) < .02: ph = 'descend'
        if ph == 'descend':
            tgt, g = low, .5
            if near(tgt, .003): ph = 'close'; self.phase_steps = 0
            elif np.linalg.norm(eef[:2] - wp[:2]) > .012: ph = 'above'
        if ph == 'close':
            tgt, g = low, -.5
            self.phase_steps += 1
            if self._activated >= 0 and self.phase_steps >= 2: ph = 'lift'
            elif self.phase_steps > 6: ph = 'above'   # missed: re-approach with fresh needle pose
        if ph == 'lift':   # same lift-and-carry motion as the source: straight toward the goal, jaws closed
            tgt, g = np.r_[goal[:2], goal[2] + .0102 * s], -.5
            if self._activated < 0 and np.linalg.norm(needle - eef) > .06: ph = 'above'   # needle lost
        if ph != self.phase: self.phase = ph
        if ph == 'above': tgt, g = above, .5
        elif ph == 'descend': tgt, g = low, .5
        elif ph == 'close': tgt, g = low, -.5
        delta = (tgt - eef) / .01 / s
        if np.abs(delta).max() > 1: delta /= np.abs(delta).max()
        delta *= .4
        return np.r_[delta, np.clip(wrap(yaw - o[5]), -.4, .4), g]
