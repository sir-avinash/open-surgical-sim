"""Optional ECM cameras for main tasks; main MisOrient has no source cubes."""
from .needle_rings import NeedleRingsView
from .dev_ecm_reach import DevECMReachView


class MainECMView(NeedleRingsView):
    def __init__(self,env,stage,*,root='/MainECMView',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

    def _source_bodies(self):
        env=self.env
        arm={name:i for i,name in enumerate(env.robot.model.body_label)
             if name.split('/')[-1].startswith('ecm_')}
        return {1:arm,**{2+i:{'base':body} for i,body in enumerate(getattr(env,'cube_bodies',[]))}}

    def _build(self):
        super()._build()
        ground=self.stage.GetPrimAtPath(self.root+'/static')
        if ground:self.camera.register_object(ground,0)


class MainECMReachView(DevECMReachView):
    _source_bodies=MainECMView._source_bodies

    def __init__(self,env,stage,*,root='/MainECMReach',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

    def _build(self):
        super()._build()
        ground=self.stage.GetPrimAtPath(self.root+'/static')
        if ground:self.camera.register_object(ground,0)
