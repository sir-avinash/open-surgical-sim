import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.assets import asset_path
from surgical_sim.robots.kinematics import UrdfKinematics

class KinematicsTests(unittest.TestCase):
    def test_newton_fk_matches_source_urdf(self):
        import newton,warp as wp
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()
        for kind in ['psm','ecm']:
            path=asset_path(f'{kind}/{kind}.urdf')
            k=UrdfKinematics(path);b=newton.ModelBuilder()
            b.add_urdf(str(path),floating=False,enable_self_collisions=False)
            model=b.finalize(device='cpu');state=model.state();q=model.joint_q.numpy()
            rng=np.random.default_rng(9)
            for trial in range(3):
                values={}
                for i,name in enumerate(b.joint_label):
                    if b.joint_type[i]==newton.JointType.FIXED:continue
                    idx=b.joint_q_start[i];d=b.joint_qd_start[i]
                    q[idx]=rng.uniform(max(b.joint_limit_lower[d],-.3),min(b.joint_limit_upper[d],.3))
                    values[name.split('/')[-1]]=q[idx]
                qa=wp.array(q,dtype=float,device='cpu');newton.eval_fk(model,qa,model.joint_qd,state)
                poses=k.forward(values)
                for name,pose in zip(b.body_label,state.body_q.numpy()):
                    ref=poses[name.split('/')[-1]]
                    np.testing.assert_allclose(pose[:3],ref[:3,3],atol=1e-6)
                    np.testing.assert_allclose(Rotation.from_quat(pose[3:]).as_matrix(),ref[:3,:3],atol=2e-6)


    def test_psm_inverse_round_trip(self):
        k=UrdfKinematics(asset_path('psm/psm.urdf'))
        active=['psm_'+n+'_joint' for n in ['yaw','pitch_end','main_insertion','tool_roll','tool_pitch','tool_yaw']]
        q=dict(zip(active,[.2,-.2,.12,.3,.2,-.2]))
        target=k.forward(q)['psm_tool_yaw_link']
        result=k.inverse('psm_tool_yaw_link',target,active,[.1,-.1,.1,.1,.1,-.1])
        self.assertTrue(result['success'],result)
