"""Computed single-arm original Peg Board scene and yaw/ECM controls."""
import newton
from surgical_sim.assets import asset_path
from .pick_place_org_scene import PickPlaceOrgScene
from surgical_sim.tasks import peg_board_org as contracts


class PegBoardOrgScene(PickPlaceOrgScene):
    def __init__(self,*,target_index,variant='original'):
        self.target_index=target_index
        super().__init__(variant=variant)

    def _make_layout(self,rng,variant):
        return contracts.layout(variant=variant,target_index=self.target_index)

    def _scene(self,b):
        self._add(b,0,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add(b,2,'table/table.urdf',[2.5,0,.005])
        self._add(b,3,'sphere/sphere.urdf',self._marker_position(),scale=self._marker_scale())
        for row in self.layout['objects']:
            first_shape=b.shape_count
            self._add(b,row['source_id'],row['asset'],row['position'],row['rotation'],not row['fixed'],row['scale'])
            for index in range(first_shape,b.shape_count):
                if row['rgba'] is not None:b.shape_color[index]=row['rgba'][:3]
                if row['texture'] is not None and b.shape_flags[index]&newton.ShapeFlags.VISIBLE:
                    if not hasattr(b,'surrol_shape_texture_overrides'):b.surrol_shape_texture_overrides={}
                    b.surrol_shape_texture_overrides[index]=str(asset_path(row['texture'],'dev'))
                    if row['asset'].endswith(('upper_nut.urdf','lower_nut.urdf')):
                        # Pinned OBJ files have no vt data; Bullet uses (0.5, 0.5).
                        if not hasattr(b,'surrol_shape_uv_defaults'):b.surrol_shape_uv_defaults={}
                        b.surrol_shape_uv_defaults[index]=(.5,.5)
                if b.shape_type[index]==newton.GeoType.MESH and b.shape_flags[index]&newton.ShapeFlags.COLLIDE_SHAPES:
                    b.shape_type[index]=newton.GeoType.CONVEX_MESH
