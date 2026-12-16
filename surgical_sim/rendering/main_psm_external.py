"""Main-revision single-PSM external cameras, with explicit source IDs."""
from .dev_psm_external import DevPsmExternalView


class MainPsmExternalView(DevPsmExternalView):
    def __init__(self,env,stage,*,root='/MainPsmExternal',width=640,height=480,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)

    def _source_bodies(self):
        env=self.env
        arm={name:i for i,name in enumerate(env.robot.model.body_label)
             if name.split('/')[-1].startswith('psm_')}
        return {1:arm,2:env.table_bodies,4:env.tray_bodies,5:env.needle_bodies}

    def _build(self):
        super()._build()
        ground=self.stage.GetPrimAtPath(self.root+'/static')
        if ground:self.camera.register_object(ground,0)


class MainPegTransferView(MainPsmExternalView):
    def _source_bodies(self):
        env=self.env
        arms={prefix:{name:i for i,name in enumerate(env.robot.model.body_label)
                      if name.split('/')[-1].startswith(prefix+'_')}
              for prefix in ('psm','psm2')}
        ids={1:arms['psm'],2:env.table_bodies}
        board_id=4
        if arms['psm2']:
            ids[4]=arms['psm2'];board_id=5
        ids[board_id]=env.board_bodies
        ids.update({board_id+1+i:bodies for i,bodies in enumerate(env.block_bodies)})
        return ids


class MainNeedleRegraspView(MainPsmExternalView):
    def _source_bodies(self):
        env=self.env
        arms={prefix:{name:i for i,name in enumerate(env.robot.model.body_label)
                      if name.split('/')[-1].startswith(prefix+'_')}
              for prefix in ('psm','psm2')}
        return {1:arms['psm'],2:env.table_bodies,4:arms['psm2'],5:env.needle_bodies}
