"""Source external view for the dual-object Dev PickAndPlaceRL task."""
from .dev_match_board import DevMatchBoardView


class DevPickAndPlaceView(DevMatchBoardView):
    def __init__(self,env,stage,*,root='/DevPickAndPlace',**kwargs):
        super().__init__(env,stage,root=root,**kwargs)

    def _source_bodies(self):
        env=self.env
        arm={name:i for i,name in enumerate(env.robot.model.body_label)
             if name.split('/')[-1].startswith('psm_')}
        return {0:env.plane_bodies,1:arm,2:env.table_bodies,3:env.goal_bodies,
                4:env.ecm_bodies,5:env.tray_bodies,6:env.pot_bodies[0],7:env.pot_bodies[1],
                8:env.object_bodies[0],9:env.object_bodies[1]}
