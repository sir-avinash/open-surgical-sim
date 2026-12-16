"""Add URDF models and procedural rigid shapes to a Newton builder, tracking their bodies by name."""
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation

from surgical_sim.assets import asset_path
from surgical_sim.backends.urdf_assets import (apply_contact_materials, prepared_urdf, root_inertial_frame)
from surgical_sim.backends.visual_materials import apply_primitive_materials
from surgical_sim.backends.source_inertia import apply_source_inertias


def rename_new(builder, body_start, joint_start, prefix):
    """Prefix labels so contact reports and the viewer can tell assets apart."""
    for i in range(body_start, builder.body_count):
        builder.body_label[i] = prefix + '/' + builder.body_label[i].split('/')[-1]
    for i in range(joint_start, builder.joint_count):
        builder.joint_label[i] = prefix + '/' + builder.joint_label[i].split('/')[-1]


def add_urdf(builder, relative, source, position, rotation=(0., 0., 0., 1.), *, floating=False, scale=5., prefix=None):
    """Import a pinned SurRoL URDF; floating roots are normalised to their centre of mass."""
    path = asset_path(relative, source)
    body_start, joint_start = builder.body_count, builder.joint_count
    if floating:
        frame = root_inertial_frame(path)
        frame[:3, 3] *= scale
        r = Rotation.from_quat(rotation)
        position = np.asarray(position) + r.apply(frame[:3, 3])
        rotation = (r * Rotation.from_matrix(frame[:3, :3])).as_quat()
    builder.add_urdf(str(prepared_urdf(path, rebase_root=floating)), xform=wp.transform(position, rotation), scale=scale,
                     floating=floating, enable_self_collisions=False, collapse_fixed_joints=False)
    apply_contact_materials(builder, path, first_body=body_start)
    apply_primitive_materials(builder, path, first_body=body_start)
    apply_source_inertias(builder, path, scale=scale, first_body=body_start, rebase_root=floating)
    bodies = {n.split('/')[-1]: i for i, n in enumerate(builder.body_label) if i >= body_start}
    if prefix:
        rename_new(builder, body_start, joint_start, prefix)
    return bodies


def add_primitive(builder, kind, size, position, rotation=(0., 0., 0., 1.), *, density=1000., mu=.6,
                  color=(.8, .6, .5), prefix='primitive'):
    """Free rigid box/sphere/cylinder; `size` is full extents (box) or (diameter,) / (diameter, length)."""
    xform = wp.transform(position, rotation)
    body = builder.add_body(xform=xform, label=prefix + '/body')   # creates its own free joint
    cfg = newton.ModelBuilder.ShapeConfig(density=density, mu=mu, ke=2.5e4, kd=500., gap=.005)
    if kind in ('block', 'sheet', 'strip'):
        builder.add_shape_box(body, hx=size[0] / 2, hy=size[1] / 2, hz=size[2] / 2, cfg=cfg, color=color)
    elif kind == 'sphere':
        builder.add_shape_sphere(body, radius=size[0] / 2, cfg=cfg, color=color)
    elif kind == 'cylinder':
        # Lying along y: rotate the z-aligned shape a quarter turn about x.
        lay = wp.transform((0., 0., 0.), Rotation.from_euler('x', np.pi / 2).as_quat())
        builder.add_shape_cylinder(body, xform=lay, radius=size[0] / 2, half_height=size[1] / 2, cfg=cfg, color=color)
    else:
        raise ValueError(f'Unknown primitive: {kind}')
    return {'baseLink': body}
