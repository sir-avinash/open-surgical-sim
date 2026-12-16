import unittest
import os

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from surgical_sim.softbody.mpm import SurrolMPM
from surgical_sim.softbody.collision import Collider, MovingCollisionField, NewtonCollider, newton_colliders


class CollisionFieldTests(unittest.TestCase):
    def solver(self):
        return SurrolMPM([[.5, .5, .5]], grid_size=16, gravity=0., device=os.environ.get('SURGICAL_MPM_TEST_DEVICE', 'cpu'))

    def test_source_box_and_sample_queries(self):
        m = self.solver()
        rng = np.random.default_rng(34)
        samples = rng.uniform(-.02, .1, (16, 16, 16)).astype(np.float32)
        field = MovingCollisionField(m, sampled_sdf=samples, base=(.2, -.1, .4), scale=2.)
        colliders = [Collider(Rotation.from_euler('xyz', [.2, -.3, .8]).as_matrix(),
                             [-.4, -.5, -.6], [.6, .4, .8], [.1, -.2, .3], [1., .3, -.4], dims)
                     for dims in ([.8, .6, .4], None)]
        field.update(colliders)
        expected = np.full(16**3, 9999.)
        tags = np.full(16**3, -1)
        velocity = np.zeros((16**3, 3))
        # Independent evaluation of upstream's interval/face/edge/corner rules.
        for idx, node in enumerate(np.ndindex(16, 16, 16)):
            p = np.asarray(node) / 16
            for tag, c in enumerate(colliders):
                local = np.asarray(c.inverse_rotation, np.float32) @ p + np.asarray(c.inverse_offset, np.float32)
                if c.dimensions is None:
                    q = local * 8
                    if np.any(q < -8) or np.any(q >= 8):
                        continue
                    distance = samples[tuple(q.astype(int)+8)]
                else:
                    half = np.asarray(c.dimensions, np.float32)/2
                    flags = np.where(local < -half, -1, np.where(local > half, 1, 0))
                    distances = np.where(flags == 0, np.minimum(half-local, local+half),
                                         np.where(flags < 0, abs(-half-local), local-half))
                    distance = min(distances) if not np.any(flags) else np.linalg.norm(distances[flags != 0])
                if distance < expected[idx]:
                    expected[idx] = distance
                    if distance < .05:
                        tags[idx] = tag
            if tags[idx] >= 0:
                c = colliders[tags[idx]]
                velocity[idx] = c.linear_velocity + np.cross(c.angular_velocity, p*2+field.base-c.center)
        np.testing.assert_allclose(m.sdf.numpy(), expected, atol=2e-7)
        np.testing.assert_array_equal(field.tags.numpy(), tags)
        np.testing.assert_allclose(m.collider_velocity.numpy(), velocity, atol=4e-7)

    def test_unsigned_box_interior_and_first_tie(self):
        m = self.solver(); field = MovingCollisionField(m)
        c = Collider(np.eye(3), [-.5]*3, [.5]*3, [1, 0, 0], [0]*3, [1]*3)
        other = Collider(np.eye(3), [-.5]*3, [.5]*3, [2, 0, 0], [0]*3, [1]*3)
        field.update([c, other])
        idx = (8*16+8)*16+8
        self.assertEqual(m.sdf.numpy()[idx], .5)  # Source quirk: no deep-interior contact.
        self.assertEqual(field.tags.numpy()[idx], -1)
        self.assertEqual(field.tags.numpy()[0], 0)  # Strict less-than tie chooses first.
        field.update([])
        np.testing.assert_array_equal(field.tags.numpy(), -1)
        np.testing.assert_array_equal(m.collider_velocity.numpy(), 0)
        np.testing.assert_array_equal(m.sdf.numpy(), 9999)

    def test_sample_truncation_and_domain_edges(self):
        m = self.solver()
        samples = np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)
        field = MovingCollisionField(m, sampled_sdf=samples)
        c = Collider(np.zeros((3, 3)), [-.1, 0, 0], [0]*3, [0]*3, [0]*3)
        field.update([c])
        np.testing.assert_array_equal(m.sdf.numpy(), samples[4, 4, 4])  # -0.4 truncates to zero.
        for x, expected in [(-1., samples[0, 4, 4]), (1., 9999.)]:
            field.update([Collider(np.zeros((3, 3)), [x, 0, 0], [0]*3, [0]*3, [0]*3)])
            np.testing.assert_array_equal(m.sdf.numpy(), expected)

    def test_moving_field_drives_mpm_without_rigid_feedback(self):
        m = self.solver(); field = MovingCollisionField(m)
        # Thin parallel slabs cover every node in the particle's support.
        colliders = [Collider(np.eye(3), [-.5, -.5, -z], [.5, .5, z], [.03, 0, 0], [0]*3, [2, 2, .02])
                     for z in (.4375, .5, .5625)]
        field.update(colliders)
        m.step(5)
        np.testing.assert_allclose(m.v.numpy(), [[.03, 0, 0]], atol=1e-7)
        np.testing.assert_allclose(m.positions(), [[.5+5*m.dt*.03, .5, .5]], atol=2e-7)

    def test_newton_frame_and_com_velocity(self):
        import newton
        b = newton.ModelBuilder()
        rotation = Rotation.from_euler('xyz', [.3, -.2, .6])
        b.add_body(xform=wp.transform(wp.vec3(.4, .2, .7), wp.quat(*rotation.as_quat())),
                   com=wp.vec3(.1, -.05, .03), mass=1.)
        model = b.finalize(device='cpu'); state = model.state()
        state.body_qd.assign(np.array([[.1, -.2, .3, .4, .5, -.6]], np.float32))
        before = state.body_q.numpy().copy()
        local = Rotation.from_euler('x', .7)
        binding = NewtonCollider(0, [1, 1, 1], (.02, .03, .04), tuple(local.as_quat()))
        base = np.array([.3, .1, .5])
        c, = newton_colliders(model, state, [binding], base=base)
        origin = before[0, :3] + rotation.apply(binding.local_position)
        point = np.array([.2, .6, .7])
        np.testing.assert_allclose(c.inverse_rotation@point+c.inverse_offset,
                                   (rotation*local).inv().apply(point+base-origin), atol=1e-7)
        np.testing.assert_allclose(c.center, before[0, :3]+rotation.apply([.1, -.05, .03]), atol=1e-7)
        field = MovingCollisionField(self.solver(), base=base)
        field.update([c])
        np.testing.assert_array_equal(state.body_q.numpy(), before)
        np.testing.assert_array_equal(state.body_qd.numpy(), [[np.float32(v) for v in [.1, -.2, .3, .4, .5, -.6]]])
        with self.assertRaises(ValueError):
            newton_colliders(model, state, [NewtonCollider(-1)])

    def test_newton_simulated_motion_drives_tissue(self):
        from tests.test_bounded_weld import scene
        r, _, body = scene(offset=(.5, .5, .5))
        m = self.solver(); field = MovingCollisionField(m)
        bindings = [NewtonCollider(body, [2, 2, .02], (0., 0., z))
                    for z in (-.0625, 0., .0625)]
        for _ in range(8):
            r.state.clear_forces()
            force = r.state.body_f.numpy(); force[body, 0] = 2.
            r.state.body_f.assign(force)
            r.solver.step(r.state, r.next_state, r.control, None, m.dt)
            r.state, r.next_state = r.next_state, r.state
            before = r.state.body_f.numpy().copy()
            field.update(newton_colliders(r.model, r.state, bindings))
            m.step(1)
            np.testing.assert_allclose(m.v.numpy()[0], r.state.body_qd.numpy()[body, :3], atol=2e-7)
            np.testing.assert_array_equal(r.state.body_f.numpy(), before)
        self.assertGreater(m.positions()[0, 0], .5)
        self.assertGreater(r.state.body_q.numpy()[body, 0], .5)

    def test_invalid_input_does_not_replace_field(self):
        m = self.solver(); field = MovingCollisionField(m)
        with self.assertRaises(ValueError):
            field.update([Collider(np.eye(3), [0]*3, [0]*3, [0]*3, [0]*3)])
        with self.assertRaises(ValueError):
            field.update([Collider(np.eye(3), [0]*3, [0]*3, [0]*3, [0]*3, [-1, 1, 1])])
        np.testing.assert_array_equal(m.sdf.numpy(), 1e6)
        with self.assertRaises(ValueError):
            MovingCollisionField(m, scale=0)
        with self.assertRaises(ValueError):
            MovingCollisionField(m, sampled_sdf=np.zeros((3, 3, 3)))


if __name__ == '__main__':
    unittest.main()
