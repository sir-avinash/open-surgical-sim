import unittest
import numpy as np
import newton
from tests.test_bounded_weld import scene
from surgical_sim.backends.warp_bounded_weld import WarpBoundedWeld
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.newton_robot import NewtonRobot


def warp_scene(**kwargs):
    r,p,c=scene(**kwargs)
    r.contact_profile=MatchBoardContactProfile();r.motor_controller=None
    r.contact_diagnostics={'peak_contacts':0,'peak_constraints':0}
    r.solver=newton.solvers.SolverMuJoCo(r.model,use_mujoco_cpu=False,use_mujoco_contacts=False,nconmax=16,njmax=64)
    return r,p,c


class Load:
    supports_newton_contacts=True
    def __init__(self,robot,child,force):self.robot=robot;self.child=child;self.force=force
    def apply(self,dt):
        f=self.robot.state.body_f.numpy();f[self.child,:3]+=self.force;self.robot.state.body_f.assign(f)


class WarpBoundedWeldTests(unittest.TestCase):
    def test_overload_slips_at_cap_without_pose_edits(self):
        r,p,c=warp_scene();r.force_controllers.append(Load(r,c,np.full(3,100.)))
        weld=WarpBoundedWeld(r,p,c)
        before=r.state.body_q.numpy().copy();weld.apply(1/960)
        np.testing.assert_array_equal(r.state.body_q.numpy(),before)
        NewtonRobot.step(r)
        np.testing.assert_allclose(weld.peak_force[:3],20.,atol=1e-8)
        np.testing.assert_allclose(r.state.body_qd.numpy()[c,:3],80/240,atol=3e-6)
        weld.release();self.assertFalse(weld.active);self.assertNotIn(weld,r.force_controllers)

    def test_dynamic_parent_preserves_net_momentum_and_moment(self):
        r,p,c=warp_scene(parent_mass=2.,offset=(.2,0,0))
        r.force_controllers.append(Load(r,c,np.array([0.,10.,0.])))
        weld=WarpBoundedWeld(r,p,c)
        # Moment balance is exact when the two attachment anchors coincide.
        # Check that state before integration; finite constraint error later
        # separates the force application points.
        r.force_controllers[0].apply(1/960);weld.apply(1/960)
        np.testing.assert_allclose(weld.last_wrenches[:,:3].sum(0),0.,atol=1e-12)
        moment=sum(w[3:]+np.cross(com,w[:3]) for w,com in zip(weld.last_wrenches,weld.last_coms))
        np.testing.assert_allclose(moment,0.,atol=1e-10)
        NewtonRobot.step(r)
        v=r.state.body_qd.numpy()
        np.testing.assert_allclose(2*v[p,:3]+v[c,:3],[0,10/240,0],atol=3e-6)
        self.assertLessEqual(float(weld.peak_force.max()),20.)

    def test_sub_limit_load_is_supported(self):
        r,p,c=warp_scene();r.force_controllers.append(Load(r,c,np.full(3,10.)))
        weld=WarpBoundedWeld(r,p,c);NewtonRobot.step(r)
        np.testing.assert_allclose(r.state.body_q.numpy()[c,:3],0.,atol=1e-8)
        np.testing.assert_allclose(weld.last_force[:3],-10.,atol=1e-6)

if __name__=='__main__':unittest.main()
