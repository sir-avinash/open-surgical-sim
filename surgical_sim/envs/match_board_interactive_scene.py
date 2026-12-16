"""Computed source scenes for the four unregistered Match Board variants."""
import newton
from surgical_sim.backends.newton_contact_profile import MatchBoardContactProfile
from .pick_place_full_scene import PickPlaceFullScene
from .pick_place_org_scene import PickPlaceOrgScene
from surgical_sim.tasks import match_board_interactive as contracts


class MatchBoardInteractiveScene(PickPlaceFullScene):
    def __init__(self,*,variant='original',seed=0,rng=None):
        super().__init__(variant=variant,seed=seed,rng=rng)

    def _contact_profile(self):
        # Nine loose pieces generate more than 1024 broad/narrow-phase contacts.
        # Increase storage only; retain the shared contact material parameters.
        return MatchBoardContactProfile(jaw_box_margin=.001,contact_capacity=2048,constraint_capacity=8192)

    def _make_layout(self,rng,variant):return contracts.layout(variant=variant)
    def _marker_scale(self):return 5. if self.variant.startswith('full-') else .0001

    def _scene(self,b):
        self._add(b,0,'plane/plane.urdf',[0,0,-.001],scale=1.)
        self._add(b,2,'table/table.urdf',[2.5,0,.005])
        self._add(b,3,'sphere/sphere.urdf',self._marker_position(),scale=self._marker_scale())
        for row in self.layout['objects']:
            first_shape=b.shape_count
            self._add(b,row['source_id'],row['asset'],row['position'],row['rotation'],not row['fixed'],row['scale'])
            for index in range(first_shape,b.shape_count):
                if b.shape_type[index]==newton.GeoType.MESH and b.shape_flags[index]&newton.ShapeFlags.COLLIDE_SHAPES:
                    b.shape_type[index]=newton.GeoType.CONVEX_MESH

    def command_action(self,action,*,block_gripper=False):
        if self.variant.startswith('full-'):
            raise NotImplementedError('Full variants require an action and absolute RCM rotation matrix')
        return PickPlaceOrgScene.command_action(self,action,block_gripper=block_gripper)

    def command_full_dof(self,action,orientation,*,block_gripper=False):
        if not self.variant.startswith('full-'):
            raise NotImplementedError('Original variants require five-value yaw/jaw actions')
        return super().command_full_dof(action,orientation,block_gripper=block_gripper)
