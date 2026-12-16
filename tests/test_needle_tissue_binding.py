import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from surgical_sim.softbody.mpm import SurrolMPM
from surgical_sim.softbody.needle_scene import DevNeedleCollision, checked_dev_asset


class NeedleTissueBindingTests(unittest.TestCase):
    def model(self):
        # Needle root already rebased to COM, as in the repository's importer.
        coms = np.array([[0,0,0],[.00019605,.001435,-.00088478],[-.00019605,.001435,.00088478]],np.float32)
        coms[1:] *= 5
        return SimpleNamespace(body_com=wp.array(coms,dtype=wp.vec3,device='cpu'))

    def test_pinned_sdf_and_source_com_centered_jaws(self):
        m = SurrolMPM.from_source(count=64,seed=1)
        model = self.model()
        coupling = DevNeedleCollision(m,model,0,(1,2),base=(0,0,0))
        self.assertEqual(coupling.field.resolution,256)
        self.assertEqual(coupling.bindings[0].dimensions,None)
        for i in (1,2):
            np.testing.assert_allclose(coupling.bindings[i].dimensions,[.007,.051,.009],atol=1e-9)
            np.testing.assert_array_equal(coupling.bindings[i].local_position,model.body_com.numpy()[i])
        samples = np.load(checked_dev_asset('needle/needle_sdf256.npy'),allow_pickle=False)
        np.testing.assert_array_equal(coupling.field.samples.numpy(),samples.astype(np.float32).reshape(-1))
        # Place all rigid bodies away: no geometric collision, source free fall.
        state = SimpleNamespace(body_q=wp.array([[10,10,10,0,0,0,1]]*3,dtype=wp.transform,device='cpu'),
                                body_qd=wp.zeros(3,dtype=wp.spatial_vector,device='cpu'))
        before = state.body_q.numpy().copy()
        reference = SurrolMPM(m.positions())
        reference.step(1)
        coupling.step(state,substeps=1)
        np.testing.assert_array_equal(state.body_q.numpy(),before)
        self.assertEqual(int((coupling.field.tags.numpy()>=0).sum()),0)
        np.testing.assert_array_equal(m.v.numpy(),reference.v.numpy())
        np.testing.assert_array_equal(m.positions(),reference.positions())
        # Query the real pinned needle field, not only an empty far-away scene.
        poses = state.body_q.numpy(); poses[0,:3] = [.25,.375,.125]
        state.body_q.assign(poses)
        coupling.update(state)
        grid = np.indices((64,64,64)).reshape(3,-1).T.astype(np.float32)/64
        indices = ((grid-poses[0,:3])*128).astype(int)+128
        expected = samples[indices[:,0],indices[:,1],indices[:,2]]
        np.testing.assert_array_equal(m.sdf.numpy(), expected)
        np.testing.assert_array_equal(coupling.field.tags.numpy(),np.where(expected < .05,0,-1))
        self.assertGreater(int((expected < .05).sum()),0)
        with self.assertRaises(ValueError):coupling.step(state,threshold=.1)

    def test_unsupported_geometry_inputs_rejected(self):
        m = SurrolMPM.from_source(count=16,seed=2);model=self.model()
        for ids,scale in [((0,(1,2)),1.),((0,(1,1)),5.),((0,(1,3)),5.)]:
            with self.assertRaises(ValueError):DevNeedleCollision(m,model,*ids,base=(0,0,0),robot_scale=scale)


if __name__ == '__main__':unittest.main()
