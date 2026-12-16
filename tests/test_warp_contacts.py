import unittest
import newton
import warp as wp
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from surgical_sim.backends.warp_contacts import touching_bodies


class WarpContactTests(unittest.TestCase):
    def scene(self,separation):
        b=newton.ModelBuilder(gravity=0.)
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        fixed=b.add_link(label='fixed')
        joint=b.add_joint_fixed(parent=-1,child=fixed);b.add_articulation([joint])
        b.add_shape_sphere(body=fixed,radius=.01)
        moving=b.add_link(label='moving',xform=wp.transform((separation,0,0),wp.quat_identity()))
        joint=b.add_joint_free(child=moving);b.add_articulation([joint])
        b.add_shape_sphere(body=moving,radius=.01)
        profile=MatchBoardContactProfile();profile.apply(b)
        model=b.finalize(device='cpu');state=model.state();out=model.state()
        newton.eval_fk(model,model.joint_q,model.joint_qd,state)
        solver=newton.solvers.SolverMuJoCo(model,**profile.solver_options())
        solver.step(state,out,model.control(),model.collide(state),1/960)
        return solver,fixed,moving

    def test_actual_contact_maps_bodies_in_both_orders(self):
        solver,a,b=self.scene(.0195)
        self.assertEqual(touching_bodies(solver,[a,b],[b]),[True,False])
        self.assertEqual(touching_bodies(solver,[b],[a]),[True])

    def test_detection_gap_is_not_reported_as_touch(self):
        solver,a,b=self.scene(.0205)
        self.assertGreater(int(solver.mjw_data.nacon.numpy()[0]),0)
        self.assertEqual(touching_bodies(solver,[a],[b]),[False])

    def test_separated_bodies_do_not_touch(self):
        solver,a,b=self.scene(.04)
        self.assertEqual(touching_bodies(solver,[a],[b]),[False])


if __name__=='__main__':unittest.main()
