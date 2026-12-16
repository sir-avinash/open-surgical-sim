"""Optional real ECM view that leaves Dev tracking observation mode unchanged."""
from .needle_rings import NeedleRingsView


class DevTrackingView(NeedleRingsView):
    def __init__(self,env,stage,*,root='/DevTrackingView',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

    def _source_bodies(self):
        env=self.env
        arm={name:i for i,name in enumerate(env.robot.model.body_label)
             if name.split('/')[-1].startswith('ecm_')}
        return {0:env.plane_bodies,1:arm,
                **{2+i:{'base':body} for i,body in enumerate(env.cube_bodies)}}
