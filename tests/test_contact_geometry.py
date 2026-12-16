import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surgical_sim.backends.contact_geometry import offset_contact


class ContactGeometryTests(unittest.TestCase):
    def test_controller_configuration_precedes_settle_and_survives_reset(self):
        from surgical_sim.envs.needle_pick import NeedlePick
        from surgical_sim.backends.coupled_motor import CoupledContactMotor
        created=[]
        def configure(robot):
            controller=CoupledContactMotor(robot)
            ids=[i for i in range(controller.model.ngeom) if controller.model.body(controller.model.geom_bodyid[i]).name=='needle_baseLink']
            controller.surface_margins[ids]=.001
            controller.model.geom_margin[ids]=.001
            created.append(controller)
        env=NeedlePick(seed=0,attachment='none',controller_factory=configure)
        try:
            self.assertEqual(len(created),1)
            self.assertIs(env.robot.motor_controller,created[0])
            self.assertTrue(created[0].last_contacts)  # already ran during settling
            initial=env._get_obs()
            env.reset(seed=0)
            self.assertEqual(len(created),2)
            self.assertIs(env.robot.motor_controller,created[1])
            for name,value in initial.items():
                np.testing.assert_allclose(env._get_obs()[name],value,atol=1e-7,rtol=0)
        finally:env.close()

    def test_surface_endpoints_and_swapped_pair(self):
        point=np.array([.3,-.2,.7]);normal=np.array([0.,1.,0.]);distance=.02
        for a,b in [(0.,0.),(.001,0.),(0.,.002),(.001,.002)]:
            midpoint,gap=offset_contact(point,normal,distance,a,b)
            surface_a=point-distance/2*normal+a*normal
            surface_b=point+distance/2*normal-b*normal
            np.testing.assert_allclose(midpoint,(surface_a+surface_b)/2)
            np.testing.assert_allclose(gap,np.dot(surface_b-surface_a,normal))
            swapped,swapped_gap=offset_contact(point,-normal,distance,b,a)
            np.testing.assert_allclose(midpoint,swapped);self.assertEqual(gap,swapped_gap)

    def test_rigid_transform_invariance(self):
        R=Rotation.from_euler('xyz',[.4,-.3,.7]).as_matrix();t=np.array([2.,3.,4.])
        point=np.array([.1,.2,.3]);normal=np.array([1.,0.,0.])
        midpoint,gap=offset_contact(point,normal,-.001,.002,.001)
        transformed,other_gap=offset_contact(R@point+t,R@normal,-.001,.002,.001)
        np.testing.assert_allclose(transformed,R@midpoint+t);self.assertEqual(gap,other_gap)


    def test_invalid_contact_geometry_is_rejected(self):
        for normal,a,b in [([0,0,0],0,0),([0,0,2],0,0),([0,0,1],-.1,0),([0,0,1],0,float('nan'))]:
            with self.assertRaises(ValueError):offset_contact([0,0,0],normal,0.,a,b)
