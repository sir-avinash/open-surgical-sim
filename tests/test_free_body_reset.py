import unittest
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from surgical_sim.backends.newton_robot import NewtonRobot


class FreeBodyResetTests(unittest.TestCase):
    def test_reset_one_object_preserves_measured_arms_and_other_object(self):
        bodies=[]
        def scene(builder):
            for x in (1.,2.):
                body=builder.add_link(xform=wp.transform([x,0,2.],wp.quat_identity()),
                    mass=.1,inertia=wp.mat33(np.eye(3)*.001),label=f'object_{x}')
                joint=builder.add_joint_free(child=body);builder.add_articulation([joint])
                bodies.append((body,joint))
        r=NewtonRobot(scene_builder=scene)
        r.command({'psm_yaw_joint':.2})
        for _ in range(3):r.step()
        body,joint=bodies[0];qstart=r.builder.joint_q_start[joint];dstart=r.builder.joint_qd_start[joint]
        q=r.state.joint_q.numpy();qd=r.state.joint_qd.numpy();poses=r.state.body_q.numpy()
        targets=r.target.copy();controls=r.control.joint_target_pos.numpy()
        pos=np.array([1.5,.3,3.]);quat=Rotation.from_euler('xyz',[.2,.3,.4]).as_quat()
        r.reset_free_body_pose(body,pos,quat)
        keepq=np.ones(len(q),bool);keepq[qstart:qstart+7]=False
        keepd=np.ones(len(qd),bool);keepd[dstart:dstart+6]=False
        for state in (r.state,r.next_state):
            np.testing.assert_array_equal(state.joint_q.numpy()[keepq],q[keepq])
            np.testing.assert_array_equal(state.joint_qd.numpy()[keepd],qd[keepd])
            np.testing.assert_array_equal(state.joint_qd.numpy()[dstart:dstart+6],np.zeros(6))
            np.testing.assert_allclose(state.body_q.numpy()[body],np.r_[pos,quat],atol=1e-7)
            np.testing.assert_array_equal(state.body_q.numpy()[bodies[1][0]],poses[bodies[1][0]])
        np.testing.assert_array_equal(r.target[keepq],targets[keepq])
        np.testing.assert_array_equal(r.control.joint_target_pos.numpy(),controls)
        r.step()
        np.testing.assert_allclose(r.state.body_q.numpy()[body,:3],pos,atol=2e-4)
        before=r.state.joint_q.numpy().copy()
        for invalid_body,position,orientation in [(r.bodies['psm_base_link'],pos,quat),(body,[np.nan,0,0],quat),(body,pos,[0,0,0,2])]:
            with self.assertRaises(ValueError):r.reset_free_body_pose(invalid_body,position,orientation)
            np.testing.assert_array_equal(r.state.joint_q.numpy(),before)
