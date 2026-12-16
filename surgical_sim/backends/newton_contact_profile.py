"""Opt-in contact configuration validated for Match Board settling only."""
from dataclasses import dataclass
import math
import newton
import numpy as np
from .fixed_collision_filter import filter_world_fixed_shapes


@dataclass(frozen=True)
class MatchBoardContactProfile:
    gap: float=.001
    mesh_margin: float=.001
    response_time: float=.0025
    contact_capacity: int=1024
    constraint_capacity: int=4096
    jaw_box_margin: float=0.

    def __post_init__(self):
        if not all(math.isfinite(v) and v>=0 for v in (self.gap,self.mesh_margin,self.jaw_box_margin)):
            raise ValueError('Contact gap and margin must be finite and nonnegative')
        if not math.isfinite(self.response_time) or self.response_time<=0:
            raise ValueError('Contact response time must be finite and positive')
        if any(not isinstance(v,int) or v<1 for v in (self.contact_capacity,self.constraint_capacity)):
            raise ValueError('Contact and constraint capacities must be positive integers')

    def apply(self,builder):
        boxes=[i for i,kind in enumerate(builder.shape_type) if kind==newton.GeoType.BOX
            and builder.shape_flags[i]&newton.ShapeFlags.COLLIDE_SHAPES and builder.shape_body[i]>=0
            and builder.body_label[builder.shape_body[i]].split('/')[-1] in ('psm_tool_gripper1_link','psm_tool_gripper2_link',
                'psm2_tool_gripper1_link','psm2_tool_gripper2_link')]
        if self.jaw_box_margin and any(np.any(np.asarray(builder.shape_scale[i])<=self.jaw_box_margin) for i in boxes):
            raise ValueError('Box margin must be smaller than every collider half extent')
        builder.shape_gap[:]=[self.gap]*len(builder.shape_gap)
        builder.shape_margin[:]=[self.mesh_margin if kind in (newton.GeoType.MESH,newton.GeoType.CONVEX_MESH)
            else 0. for kind in builder.shape_type]
        # Bullet's URDF box margin rounds edges inward while retaining outer
        # dimensions. Newton margins expand the support shape, so inset the
        # box core first. Visual shapes and precomputed source inertias stay.
        # Scope this measured correction to the PSM jaws; other box colliders
        # include thin source markers and require their own geometry checks.
        for i in boxes:
            if self.jaw_box_margin:
                builder.shape_scale[i]=np.asarray(builder.shape_scale[i])-self.jaw_box_margin
                builder.shape_margin[i]=self.jaw_box_margin
        builder.shape_material_ke[:]=[1/self.response_time**2]*len(builder.shape_material_ke)
        builder.shape_material_kd[:]=[2/self.response_time]*len(builder.shape_material_kd)
        return filter_world_fixed_shapes(builder)

    def solver_options(self):
        return {'use_mujoco_cpu':False,'use_mujoco_contacts':False,
            'nconmax':self.contact_capacity,'njmax':self.constraint_capacity}
