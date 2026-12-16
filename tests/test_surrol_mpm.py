import unittest
import numpy as np
from surgical_sim.softbody.mpm import SurrolMPM

class MPMTests(unittest.TestCase):
    def points(self):
        return np.random.default_rng(7).uniform(.4,.6,(128,3)).astype(np.float32)

    def test_invalid_parameters_rejected_before_allocation(self):
        from unittest.mock import patch
        for key in ('young', 'poisson', 'density', 'dt', 'gravity'):
            for value in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(key=key, value=value), patch('warp.array') as allocate:
                    with self.assertRaises(ValueError):
                        SurrolMPM(self.points(), **{key:value})
                    allocate.assert_not_called()
        for value in (True, 16.5, float('nan'), 7):
            with self.subTest(grid_size=value), self.assertRaises(ValueError):
                SurrolMPM(self.points(), grid_size=value)

    def test_invalid_step_preserves_particles_and_force(self):
        m=SurrolMPM(self.points(), grid_size=16)
        m.step(2)
        m.grid_force.fill_([1.,2.,3.])
        keys=('x','v','C','F','grid_v','grid_m','grid_force')
        before={key:getattr(m,key).numpy().copy() for key in keys}
        for args in ({'substeps':-1}, {'substeps':1.5}, {'substeps':True},
                     {'threshold':float('nan')}, {'threshold':float('inf')}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                m.step(**args)
            for key in keys:
                np.testing.assert_array_equal(getattr(m,key).numpy(), before[key])

    def test_rest_and_grid_mass_conservation(self):
        x=self.points(); m=SurrolMPM(x,grid_size=16,gravity=0.)
        m.step(2)
        np.testing.assert_allclose(m.positions(),x,atol=1e-7)
        self.assertAlmostEqual(float(m.grid_m.numpy().sum()),len(x)*m.mass,places=6)
        np.testing.assert_allclose(m.F.numpy(),np.tile(np.eye(3),(len(x),1,1)),atol=1e-6)

    def test_uniform_freefall(self):
        x=self.points();m=SurrolMPM(x,grid_size=16)
        m.step(10)
        np.testing.assert_allclose(m.v.numpy()[:,2],-10*9.8*m.dt,atol=2e-6)
        np.testing.assert_allclose(m.positions()[:,2],x[:,2]-9.8*m.dt*m.dt*55,atol=2e-7)

    def test_sticky_collider_velocity(self):
        m=SurrolMPM(self.points(),grid_size=16)
        m.sdf.fill_(-1.)
        m.collider_velocity.assign(np.tile([.02,0.,0.],(16**3,1)).astype(np.float32))
        m.step(1)
        np.testing.assert_allclose(m.v.numpy(),np.tile([.02,0.,0.],(128,1)),atol=1e-7)

    def test_stress_buffer_accumulates_per_frame_and_clears_next_frame(self):
        x=self.points();batched=SurrolMPM(x,grid_size=16,gravity=0.)
        individual=SurrolMPM(x,grid_size=16,gravity=0.)
        F=np.tile(np.diag([1.03,.98,1.01]),(len(x),1,1)).astype(np.float32)
        batched.F.assign(F);individual.F.assign(F)
        for _ in range(2):
            expected=np.zeros((16**3,3),dtype=np.float32)
            for _ in range(5):
                individual.step(1);expected+=individual.grid_force.numpy()
            batched.step(5)
            np.testing.assert_allclose(batched.grid_force.numpy(),expected,atol=2e-6,rtol=1e-5)
            np.testing.assert_array_equal(batched.positions(),individual.positions())
            self.assertGreater(float(np.max(np.abs(expected))),1e-4)

    def test_deformed_step_matches_source_equations(self):
        # Independent NumPy evaluation of the upstream Taichi equations, including
        # nonzero deformation, stress and APIC affine momentum (not just freefall).
        x=self.points()[:12];m=SurrolMPM(x,grid_size=16,gravity=0.)
        rng=np.random.default_rng(12)
        v=rng.normal(0,.02,(len(x),3)).astype(np.float32)
        C=rng.normal(0,.03,(len(x),3,3)).astype(np.float32)
        F=np.tile(np.diag([1.03,.98,1.01]),(len(x),1,1)).astype(np.float32)
        m.v.assign(v);m.C.assign(C);m.F.assign(F)
        gm=np.zeros((16,16,16));gv=np.zeros((16,16,16,3))
        updated=[]
        for p in range(len(x)):
            f=(np.eye(3)+m.dt*C[p])@F[p];updated.append(f)
            sig=np.linalg.svd(f,compute_uv=False)
            stress=m.mu*(f@f.T-np.eye(3))+np.eye(3)*m.lam*np.log(sig.prod())
            stress*= -m.dt*m.vol*4*16**2
            affine=stress+m.mass*C[p]
            base=(x[p]*16-.5).astype(int);fx=x[p]*16-base
            weights=[.5*(1.5-fx)**2,.75-(fx-1)**2,.5*(fx-.5)**2]
            for o in np.ndindex(3,3,3):
                w=np.prod([weights[o[a]][a] for a in range(3)])
                idx=tuple(base+o);dpos=(np.array(o)-fx)/16
                gm[idx]+=w*m.mass
                gv[idx]+=w*(m.mass*v[p]+affine@dpos)
        gv[gm>0]/=gm[gm>0,None]
        expected=[]
        for p in range(len(x)):
            base=(x[p]*16-.5).astype(int);fx=x[p]*16-base
            weights=[.5*(1.5-fx)**2,.75-(fx-1)**2,.5*(fx-.5)**2]
            nv=np.zeros(3)
            for o in np.ndindex(3,3,3):
                w=np.prod([weights[o[a]][a] for a in range(3)])
                nv+=w*gv[tuple(base+o)]
            expected.append(nv)
        m.step(1)
        np.testing.assert_allclose(m.F.numpy(),updated,atol=2e-7)
        np.testing.assert_allclose(m.v.numpy(),expected,atol=3e-7,rtol=1e-4)

if __name__=='__main__': unittest.main()
