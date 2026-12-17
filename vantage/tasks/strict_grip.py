"""Strict-contact grips for the rigid vantage tasks (Peg, BiPeg far, PickAndPlace).

The stock envs create a force-capped BoundedWeld once the jaws have touched and the object has risen, and keep it
until NO jaw touches (any contact entry, tested once per 48-tick action). That lets a weld, not the jaws, hold or
move the object. Here the weld is gated per physics tick on the jaws themselves:

  * created only when BOTH jaws of the gripping arm are in strict contact with the object (contact dist <= GEO_TOL)
    and the jaw command is closing;
  * dropped (cap set to 0) when EITHER jaw has had no strict contact for GRACE ticks in a row;
  * cap <= 0 creates no weld object at all (jaw friction only).

The stock classes are not modified; the variants below subclass them. Defaults reproduce nothing of the stock weld
rules except the lift/height requirement (kept so the approved carry is unchanged).
"""
import numpy as np
from surgical_sim.backends.bounded_weld import BoundedWeld

GEO_TOL = .001      # sim units (0.2 mm real): engine collision margin of the block meshes, the audit's strict contact distance
GRACE = 3           # ticks without strict contact on either jaw before a weld drops (measured longest dropout in good holds: 1 tick)


def jaw_strict(model, data, obj_native, jaw_natives, tol=GEO_TOL):
    """[bool, bool]: per jaw, a contact with the object body at dist <= tol in the current MuJoCo contact set."""
    touched = set()
    for c in data.contact:
        if c.dist > tol:
            continue
        a, b = int(model.geom_bodyid[int(c.geom[0])]), int(model.geom_bodyid[int(c.geom[1])])
        if obj_native == a and b in jaw_natives:
            touched.add(b)
        elif obj_native == b and a in jaw_natives:
            touched.add(a)
    return [j in touched for j in jaw_natives]


def may_form(weld_cap, grip_cmd, requirement_met, strict_flags):
    """Peg: a weld may be created when welds are enabled, the jaw command is closing, the lift requirement is met and both jaws are in strict contact."""
    return bool(weld_cap > 0 and grip_cmd < 0 and requirement_met and all(strict_flags))


def bipeg_ready(grip, requirement_met, strict_flags):
    """BiPeg: one arm is ready to form a weld this action (closing, lift requirement met, both jaws strict)."""
    return bool(grip < 0 and requirement_met and all(strict_flags))


def next_dwell(dwell, ready):
    """Consecutive-action counter of ready actions (formation dwell); any non-ready action resets it."""
    return dwell + 1 if ready else 0


def bipeg_forms(has_weld, weld_cap, ready, dwell, form_dwell):
    """BiPeg: create the weld of an arm that has none, once it was ready for `form_dwell` consecutive actions (welds enabled)."""
    return bool((not has_weld) and weld_cap > 0 and ready and dwell >= form_dwell)


def gate_height(height, attached, strict_flags):
    """PickAndPlace: an object that is not attached yet counts as lifted (eligible to attach) only with both jaws in strict contact."""
    return height if attached or all(strict_flags) else -np.inf


class StrictGripWeld(BoundedWeld):
    """BoundedWeld that checks strict two-jaw contact on every solve (tick) and drops itself when it is lost."""

    def __init__(self, robot, parent, child, obj_native, jaw_natives, max_force=20., grace=GRACE, contact_fn=None):
        super().__init__(robot, parent, child, max_force=max_force)
        self.obj_native = obj_native
        self.jaw_natives = list(jaw_natives)
        self.grace = grace
        self.contact_fn = contact_fn or (lambda: jaw_strict(self.model, self.data, self.obj_native, self.jaw_natives))
        self.miss = 0
        self.ticks = 0
        self.ticks_both = 0
        self.max_miss_run = 0
        self.dropped = False
        self.drop_tick = None

    def constraint_rows(self, dt):
        self.ticks += 1
        both = all(self.contact_fn())
        if both:
            self.ticks_both += 1
            self.miss = 0
        else:
            self.miss += 1
            self.max_miss_run = max(self.max_miss_run, self.miss)
            if self.miss >= self.grace and not self.dropped:
                self.dropped = True
                self.drop_tick = self.ticks
                self.release()          # inactive + removed from force_controllers
                self.max_force = 0.     # the rows of this solve carry no force
        return super().constraint_rows(dt)

    def summary(self):
        return dict(ticks=self.ticks, ticks_both=self.ticks_both, max_miss_run=self.max_miss_run, dropped=self.dropped,
                    drop_tick=self.drop_tick, cap=None)


# ----------------------------------------------------------------------------------------------------------------
def make_peg(seed, weld_cap=20., grace=GRACE):
    from surgical_sim.envs.peg_transfer import PegTransfer
    from surgical_sim.backends.coupled_motor import CoupledContactMotor  # noqa: F401 (documented dependency)

    class StrictPeg(PegTransfer):
        """PegTransfer with the strict, per-tick gated weld (cap 0: none)."""
        def __init__(self, seed=None):
            self.weld_cap = float(weld_cap)
            self.grace = grace
            self._grip_cmd = -.5
            self.weld_log = []
            super().__init__(seed=seed, attachment='bounded')

        def _sample_goal_callback(self):
            super()._sample_goal_callback()
            self.weld_log = []

        def _before_step(self, action):
            self._grip_cmd = float(action[4])
            super()._before_step(action)

        def _strict(self):
            return jaw_strict(self.robot.solver.mj_model, self.robot.solver.mj_data, self._needle_native, self._jaw_native)

        def _step_callback(self):
            if self._activated < 0:
                return
            c = self._contact_constraint
            if c is not None and not c.active:      # dropped by the per-tick gate (or released)
                self.weld_log.append(c.summary())
                self._contact_constraint = None
                c = None
            if c is None:
                if may_form(self.weld_cap, self._grip_cmd, self._meet_contact_constraint_requirement(), self._strict()):
                    w = StrictGripWeld(self.robot, self.robot.bodies['psm_tool_yaw_link'], self.needle_bodies['baseLink'],
                                       self._needle_native, self._jaw_native, max_force=self.weld_cap, grace=self.grace)
                    self._contact_constraint = w
                    self.attachments.append(w)
                    self.grasp_events.append({'event': 'stabilize_after_lift', 'height': float(self._waypoint_pose()[2])})
            elif not any(self.jaw_contacts()):
                self._release()

        def _release(self):
            c = self._contact_constraint
            if isinstance(c, StrictGripWeld):
                self.weld_log.append(c.summary())
            super()._release()

    return StrictPeg(seed=seed)


def make_bipeg(seed, weld_cap=20., grace=GRACE, form_dwell=1):
    from vantage.tasks.bipeg_transfer_far import BiPegTransferFar
    from surgical_sim.backends.bounded_weld import BoundedWeld as _BW  # noqa: F401

    class StrictBiPeg(BiPegTransferFar):
        """BiPegTransferFar with one strict, per-tick gated weld slot per arm (cap 0: none)."""
        def __init__(self, seed=None):
            self.weld_cap = float(weld_cap)
            self.grace = grace
            self.welds = {}
            self.weld_log = []
            self._grip = [-.5, -.5]
            self.form_dwell = int(form_dwell)
            self._dwell = [0, 0]
            super().__init__(seed=seed)

        def reset(self, seed=None):
            self.welds = {}
            self.weld_log = []
            self._grip = [-.5, -.5]
            self._dwell = [0, 0]
            return super().reset(seed=seed)

        def _strict(self, arm):
            return jaw_strict(self.robot.solver.mj_model, self.robot.solver.mj_data, self._needle_native, self._jaws[arm])

        def _release_arm(self, arm):
            w = self.welds.pop(arm, None)
            if w is not None:
                self.weld_log.append(dict(arm=arm, **w.summary(), why='open_command', created_step=getattr(w, 'created_step', None), ended_step=self.elapsed_steps))
                w.release()
                self.grasp_events.append({'event': 'release', 'arm': arm, 'step': self.elapsed_steps})
            if self._activated == arm:
                self._activated = -1
                self._contact_constraint = None

        def _set_action(self, action):
            info = self.pair.apply_action(action)
            for arm in range(2):
                self._grip[arm] = float(action[arm * 5 + 4])
                if action[arm * 5 + 4] >= 0:
                    self._release_arm(arm)
            return info

        def _step_callback(self):
            for arm in range(2):
                w = self.welds.get(arm)
                if w is not None and not w.active:     # dropped by the per-tick gate
                    self.weld_log.append(dict(arm=arm, **w.summary(), why='contact_lost', created_step=getattr(w, 'created_step', None), ended_step=self.elapsed_steps))
                    self.welds.pop(arm)
                    w = None
                ready = bipeg_ready(self._grip[arm], self._meet_contact_constraint_requirement(), self._strict(arm))
                self._dwell[arm] = next_dwell(self._dwell[arm], ready)     # consecutive actions with both jaws strict (formation dwell)
                if bipeg_forms(w is not None, self.weld_cap, ready, self._dwell[arm], self.form_dwell):
                    parent = self.robot.bodies[self.pair.prefixes[arm] + '_tool_yaw_link']
                    w = StrictGripWeld(self.robot, parent, self.needle_bodies['baseLink'], self._needle_native, self._jaws[arm],
                                       max_force=self.weld_cap, grace=self.grace)
                    w.created_step = self.elapsed_steps
                    self.welds[arm] = w
                    self.attachments.append(w)
                    self.grasp_events.append({'event': 'stabilize', 'arm': arm, 'step': self.elapsed_steps})
                    self._activated = arm
                    self._contact_constraint = w

    return StrictBiPeg(seed=seed)


def make_pickplace(seed, weld_cap=20., grace=GRACE):
    from surgical_sim.envs.pick_and_place import PickAndPlace
    from surgical_sim.tasks.pick_place_attachments import PickPlaceAttachments

    class StrictPickPlace(PickAndPlace):
        """PickAndPlace whose attach needs both jaws in strict contact with that object, gated per tick (cap 0: none)."""
        def __init__(self, seed=None):
            self.weld_cap = float(weld_cap)
            self.grace = grace
            self.weld_log = []
            super().__init__(seed=seed)

        def _strict(self, index):
            return jaw_strict(self.robot.solver.mj_model, self.robot.solver.mj_data, self._object_native[index], self._jaw_native)

        def _sample_goal_callback(self):
            super()._sample_goal_callback()
            self.weld_log = []
            robot = self.robot
            _, points, _ = self._object_state()

            def factory(index):
                w = StrictGripWeld(robot, robot.bodies['psm_tool_yaw_link'], self.object_bodies[index]['baseLink'],
                                   self._object_native[index], self._jaw_native, max_force=self.weld_cap, grace=self.grace)
                w._index = index
                return w
            self.attachments = PickPlaceAttachments(factory, points[:, 2])

        def _step_callback(self):
            if self.weld_cap <= 0:
                return
            _, points, _ = self._object_state()
            att = self.attachments
            heights = points[:, 2].copy()
            live = [False, False]
            for i in range(2):
                if att.slots[i] is not None:
                    w = att.live.get(att.slots[i])
                    live[i] = w is not None and w.active
                    if w is not None and not w.active:
                        self.weld_log.append(dict(object=i, **w.summary(), why='contact_lost'))
                else:
                    heights[i] = gate_height(heights[i], False, self._strict(i))      # not eligible to attach without both jaws in strict contact
            grip = None if self._current_action is None else self._current_action[4]
            att.update(heights, live, grip, blocked=self.block_gripper)

        def _before_step(self, action):
            for i in range(2):
                if self.attachments.slots[i] is not None and action[4] >= 0:
                    w = self.attachments.live.get(self.attachments.slots[i])
                    if isinstance(w, StrictGripWeld):
                        self.weld_log.append(dict(object=i, **w.summary(), why='open_command'))
            super()._before_step(action)

    return StrictPickPlace(seed=seed)
