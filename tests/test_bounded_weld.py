import unittest
from types import SimpleNamespace
import numpy as np
import newton
import warp as wp
from surgical_sim.backends.bounded_weld import BoundedWeld


def scene(parent_mass=0.,offset=(0.,0.,0.),parent_quat=(0.,0.,0.,1.),child_quat=(0.,0.,0.,1.),child_com=(0.,0.,0.)):
    from surgical_sim.warp_cache import warp_cache_dir
    wp.config.kernel_cache_dir = warp_cache_dir()
    b=newton.ModelBuilder(gravity=0.)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    parent_pose=wp.transform((0.,0.,0.),parent_quat)
    parent=b.add_link(label='parent',mass=float(parent_mass),inertia=wp.mat33(np.eye(3)*.01),xform=parent_pose)
    if parent_mass:j=b.add_joint_free(child=parent)
    else:j=b.add_joint_fixed(parent=-1,child=parent,parent_xform=parent_pose)
    b.add_articulation([j])
    # Match the floating-URDF adapter: dynamics coordinates are COM-centered.
    from scipy.spatial.transform import Rotation
    offset=np.asarray(offset)+Rotation.from_quat(child_quat).apply(child_com)
    child_com=(0.,0.,0.)
    child=b.add_link(label='child',mass=1.,inertia=wp.mat33(np.eye(3)*(.02/3)),xform=wp.transform(offset,child_quat),com=wp.vec3(child_com))
    child_joint=b.add_joint_free(child=child)
    b.add_articulation([child_joint])
    model=b.finalize(device='cpu');state=model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    solver=newton.solvers.SolverMuJoCo(model,use_mujoco_cpu=True)
    robot=SimpleNamespace(model=model,state=state,next_state=model.state(),control=model.control(),solver=solver,force_controllers=[],child_q_start=b.joint_q_start[child_joint])
    return robot,parent,child


class BoundedWeldTests(unittest.TestCase):
    def test_integrated_per_row_cap_and_slip_under_overload(self):
        r,p,c=scene();weld=BoundedWeld(r,p,c)
        before=r.state.body_q.numpy().copy();forces=r.state.body_f.numpy();forces[c,:3]=100.
        r.state.body_f.assign(forces);weld.apply(1/240)
        np.testing.assert_array_equal(r.state.body_q.numpy(),before)
        np.testing.assert_allclose(weld.last_force,[-20,-20,-20,0,0,0],atol=1e-8)
        r.solver.step(r.state,r.next_state,r.control,None,1/240)
        np.testing.assert_allclose(r.next_state.body_qd.numpy()[c,:3],np.full(3,80/240),atol=1e-6)
        self.assertGreater(np.linalg.norm(r.next_state.body_q.numpy()[c,:3]),0.)
        weld.release();r.state.clear_forces();weld.apply(1/240)
        np.testing.assert_array_equal(r.state.body_f.numpy(),0.)
        self.assertEqual(r.force_controllers,[])

    def test_dynamic_parent_reaction_and_moment_balance(self):
        r,p,c=scene(parent_mass=2.,offset=(.2,0,0));weld=BoundedWeld(r,p,c)
        forces=r.state.body_f.numpy();forces[c,1]=10.;r.state.body_f.assign(forces)
        weld.apply(1/240)
        np.testing.assert_allclose(weld.last_wrenches[:,:3].sum(axis=0),0.,atol=1e-12)
        moment=sum(w[3:]+np.cross(com,w[:3]) for w,com in zip(weld.last_wrenches,weld.last_coms))
        np.testing.assert_allclose(moment,0.,atol=1e-10)
        r.solver.step(r.state,r.next_state,r.control,None,1/240)
        v=r.next_state.body_qd.numpy()
        np.testing.assert_allclose(2*v[p,:3]+v[c,:3],[0,10/240,0],atol=2e-6)

    def test_sub_limit_load_is_supported(self):
        r,p,c=scene();weld=BoundedWeld(r,p,c)
        forces=r.state.body_f.numpy();forces[c,:3]=10.;r.state.body_f.assign(forces)
        weld.apply(1/240)
        np.testing.assert_allclose(weld.last_force,[-10,-10,-10,0,0,0],atol=1e-8)
        r.solver.step(r.state,r.next_state,r.control,None,1/240)
        np.testing.assert_allclose(r.next_state.body_q.numpy()[c,:3],0.,atol=1e-8)

    def test_angular_rows_cap_without_pose_edits(self):
        r,p,c=scene();weld=BoundedWeld(r,p,c)
        forces=r.state.body_f.numpy();forces[c,3:]=100.;r.state.body_f.assign(forces)
        before=r.state.body_q.numpy().copy()
        weld.apply(1/240)
        np.testing.assert_array_equal(r.state.body_q.numpy(),before)
        np.testing.assert_allclose(weld.last_force,[0,0,0,-20,-20,-20],atol=1e-8)
        r.solver.step(r.state,r.next_state,r.control,None,1/240)
        np.testing.assert_allclose(r.next_state.body_qd.numpy()[c,3:],np.full(3,50.),atol=1e-4)

