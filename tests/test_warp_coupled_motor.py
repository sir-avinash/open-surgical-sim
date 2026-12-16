import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import mujoco
import newton
import numpy as np
import warp as wp
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.warp_coupled_motor import WarpCoupledContactMotor
from surgical_sim.backends.newton_robot import NewtonRobot
from surgical_sim.envs.match_board_scene import MatchBoardScene


class WarpCoupledMotorTests(unittest.TestCase):

    def test_newton_surface_contacts_are_copied_without_native_collision(self):
        b=newton.ModelBuilder(gravity=0.)
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        a=b.add_link(label='fixed');j=b.add_joint_fixed(parent=-1,child=a);b.add_articulation([j])
        b.add_shape_sphere(body=a,radius=.01)
        c=b.add_link(label='moving',xform=wp.transform((.0195,0,0),wp.quat_identity()))
        j=b.add_joint_free(child=c);b.add_articulation([j]);b.add_shape_sphere(body=c,radius=.01)
        profile=MatchBoardContactProfile();profile.apply(b)
        model=b.finalize(device='cpu');state=model.state();newton.eval_fk(model,model.joint_q,model.joint_qd,state)
        solver=newton.solvers.SolverMuJoCo(model,**profile.solver_options())
        motor=WarpCoupledContactMotor.__new__(WarpCoupledContactMotor)
        motor.robot=SimpleNamespace(model=model,state=state,solver=solver,contact_profile=profile)
        motor.model=solver.mj_model;motor.data=solver.mj_data
        motor.contact_flag=int(mujoco.mjtDisableBit.mjDSBL_CONTACT);motor.peak_generated_contacts=0
        motor.body_map=solver.mjc_body_to_newton.numpy()[0]
        motor._forward_with_contacts()
        self.assertEqual(motor.data.ncon,1)
        contact=motor.data.contact[0]
        self.assertAlmostEqual(contact.dist,-.0005,places=7)
        np.testing.assert_allclose(contact.pos,[.00975,0,0],atol=1e-8)
        self.assertEqual(motor.touching_bodies([a],[c]),[True])
        self.assertTrue(motor.model.opt.disableflags & motor.contact_flag)
        contact.dist=.0004
        self.assertEqual(motor.touching_bodies([a],[c]),[False])
        self.assertEqual(motor.touching_bodies([a],[c],max_distance=.001),[True])
        with self.assertRaises(ValueError):motor.touching_bodies([a],[c],max_distance=float('nan'))
        contacts=model.collide(state);contacts.rigid_contact_normal.zero_()
        with patch.object(model,'collide',return_value=contacts):motor._forward_with_contacts()
        self.assertEqual(motor.data.ncon,0)
        self.assertEqual(motor.zero_normal_rows_seen,1)


if __name__=='__main__':unittest.main()
