import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from surgical_sim.assets import asset_path
from surgical_sim.backends.urdf_assets import obj_parts,prepared_urdf,restore_collision_inertias

class AssetTests(unittest.TestCase):
    def test_needle_preserves_convex_parts_and_visual(self):
        source=asset_path('needle/needle_40mm.urdf')
        original=ET.parse(source)
        prepared_path=prepared_urdf(source)
        prepared=ET.parse(prepared_path)
        colliders=prepared.findall('./link[@name="baseLink"]/collision')
        parts=obj_parts(source.parent/'meshes/needle_40mm_vhacd.obj')
        self.assertEqual(len(parts),14)
        self.assertEqual(len(colliders),len(parts))
        for (_,vertices,faces),collision in zip(parts,colliders):
            _,actual_vertices,actual_faces=obj_parts(prepared_path.parent/collision.find('geometry/mesh').get('filename'))[0]
            np.testing.assert_array_equal(actual_vertices,vertices)
            np.testing.assert_array_equal(actual_faces,faces)
            self.assertEqual(collision.find('origin').attrib,original.find('./link/collision/origin').attrib)
        visual=prepared.find('./link/visual/geometry/mesh')
        self.assertEqual(Path(visual.get('filename')),source.parent/'meshes/needle_40mm.obj')
        # Every piece remains narrow; one whole-arc convex hull cannot pass this.
        self.assertLess(max(np.ptp(v,axis=0).max() for _,v,_ in parts),.012)

    def test_geometry_inertia_matches_offset_box(self):
        import newton,warp as wp
        b=newton.ModelBuilder()
        body=b.add_body(mass=2.,inertia=wp.mat33(0.),com=wp.vec3(0.))
        b.add_shape_box(body,xform=wp.transform(wp.vec3(.3,0,0),wp.quat_identity()),
                        hx=.1,hy=.2,hz=.4,cfg=newton.ModelBuilder.ShapeConfig(density=0.))
        changed=restore_collision_inertias(b)
        expected=np.diag(2/3*np.array([.2**2+.4**2,.1**2+.4**2,.1**2+.2**2]))
        expected+=np.diag([0,2*.3**2,2*.3**2])
        self.assertEqual(changed,[body])
        np.testing.assert_allclose(np.asarray(b.body_inertia[body]).reshape(3,3),expected,rtol=2e-6)
        np.testing.assert_allclose(np.asarray(b.body_inv_inertia[body]).reshape(3,3),np.linalg.inv(expected),rtol=2e-6)
        self.assertEqual(restore_collision_inertias(b),[])

    def test_contact_tags_and_bullet_defaults(self):
        import newton
        from surgical_sim.backends.urdf_assets import apply_contact_materials
        b=newton.ModelBuilder()
        # Include an earlier body with a colliding shape to check range scoping.
        unrelated=b.add_body(mass=1.)
        b.add_shape_sphere(unrelated,radius=.01)
        old=b.shape_material_mu[0]
        start=b.body_count
        path=asset_path('psm/psm.urdf')
        b.add_urdf(str(prepared_urdf(path)),floating=False)
        changed=apply_contact_materials(b,path,first_body=start)
        self.assertNotIn(0,changed)
        self.assertEqual(b.shape_material_mu[0],old)
        jaws=[]
        for i in changed:
            name=b.body_label[b.shape_body[i]].split('/')[-1]
            expected=1. if 'gripper' in name else .5
            self.assertEqual(b.shape_material_mu[i],expected)
            self.assertEqual(b.shape_material_mu_rolling[i],0.)
            self.assertEqual(b.shape_material_mu_torsional[i],0.)
            self.assertEqual(b.shape_material_restitution[i],0.)
            if 'gripper' in name:jaws.append(name)
        self.assertCountEqual(jaws,['psm_tool_gripper1_link','psm_tool_gripper2_link'])

    def test_floating_root_normalization_preserves_world_geometry_and_fk(self):
        from surgical_sim.backends.urdf_assets import root_inertial_frame,origin_matrix
        from surgical_sim.robots.kinematics import UrdfKinematics
        source=asset_path('needle/needle_40mm.urdf')
        original_path=prepared_urdf(source)
        original=ET.parse(original_path)
        normalized_path=prepared_urdf(source,rebase_root=True)
        normalized=ET.parse(normalized_path)
        C=root_inertial_frame(source)
        np.testing.assert_allclose(C[:3,3],[-.0127,0,0])
        np.testing.assert_allclose(root_inertial_frame(normalized_path),np.eye(4))
        for tag in ('visual','collision'):
            a=original.findall(f'./link[@name="baseLink"]/{tag}')
            b=normalized.findall(f'./link[@name="baseLink"]/{tag}')
            self.assertEqual(len(a),len(b))
            for old,new in zip(a,b):
                np.testing.assert_allclose(C@origin_matrix(new.find('origin')),origin_matrix(old.find('origin')),atol=1e-12)
                old_mesh=old.find('geometry/mesh').get('filename')
                new_mesh=new.find('geometry/mesh').get('filename')
                self.assertEqual((original_path.parent/old_mesh).read_bytes(),
                                 (normalized_path.parent/new_mesh).read_bytes())
        for scale in (1.,5.):
            spawn=C.copy();spawn[:3,3]*=scale
            a=UrdfKinematics(source,scale=scale).forward({})
            b=UrdfKinematics(normalized_path,scale=scale,base_pose=spawn).forward({})
            for name in a:
                if name!='baseLink':np.testing.assert_allclose(a[name],b[name],atol=1e-10)
