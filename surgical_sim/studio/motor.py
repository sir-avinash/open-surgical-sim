"""Source-response arm motor that leaves other scene actuators (the scope arm) alone."""
import mujoco
import numpy as np

from surgical_sim.backends.source_motor import SourceResponseMotor


class StudioMotor(SourceResponseMotor):
    """Inverse-dynamics motor for the instrument joints only.

    The parent zeroes every actuator in the MuJoCo model, which would leave the ECM
    limp. Here only the instrument joints lose their PD actuators; the scope keeps
    its position drives. Deformable-contact wrenches (`set_external`) are both applied to the bodies
    and added to the reaction the motor compensates, up to its force limit.
    """
    def __init__(self, robot, arm_force_limit=100000., jaw_torque_limit=2.):
        self.external = {}
        super().__init__(robot, arm_force_limit=arm_force_limit)
        self.arm_limit, self.jaw_limit = float(arm_force_limit), 2.
        self.set_force_limit(jaw=jaw_torque_limit)

    def configure_actuators(self):
        robot, model = self.robot, self.model
        joints = {model.joint(robot.native_joint_names[name]).id for name in robot.coordinates}
        self.disabled_actuators = np.flatnonzero(np.isin(model.actuator_trnid[:, 0], list(joints)))
        model.actuator_gainprm[self.disabled_actuators] = 0.
        model.actuator_biasprm[self.disabled_actuators] = 0.

    def set_external(self, wrenches):
        """Per-body (force, torque about COM) from deformable contact, keyed by Newton body index."""
        self.external = {int(b): (np.asarray(f, float), np.asarray(t, float)) for b, (f, t) in wrenches.items()}

    def _mj_body(self, newton_body):
        if not hasattr(self, '_to_mj'):
            mapping = self.robot.solver.mjc_body_to_newton.numpy()[0]
            self._to_mj = {int(n): int(m) for m, n in enumerate(mapping) if n >= 0}
        return self._to_mj[newton_body]

    def contact_reaction(self):
        reaction = self.data.qfrc_constraint.copy()
        if self.external:
            tissue = np.zeros(self.model.nv)
            for body, (force, torque) in self.external.items():
                mj = self._mj_body(body)
                mujoco.mj_applyFT(self.model, self.data, force, torque, self.data.xipos[mj], mj, tissue)
            reaction = reaction + tissue
        return reaction

    def apply(self, dt):
        super().apply(dt)
        if self.external:
            forces = self.robot.state.body_f.numpy()
            for body, (force, torque) in self.external.items():
                forces[body, :3] += force
                forces[body, 3:] += torque
            self.robot.state.body_f.assign(forces)

    def set_force_limit(self, limit=None, jaw=None):
        """Arm force/torque cap and jaw grip-torque cap, in sim units (N*m for the jaw).

        The source caps jaws at 2 N*m, about 40 N at the 5 cm blade tips, which no soft tissue can resist;
        the studio lets the user lower it so the jaws stop on tissue instead of closing through it.
        """
        for value in (limit, jaw):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError('Expected a positive finite force limit')
        self.arm_limit = self.arm_limit if limit is None else float(limit)
        self.jaw_limit = self.jaw_limit if jaw is None else float(jaw)
        self.mapping = [(q, d, nq, nd, self.jaw_limit if 'gripper' in name else self.arm_limit)
                        for (q, d, nq, nd, _), name in zip(self.mapping, self.robot.coordinates)]
