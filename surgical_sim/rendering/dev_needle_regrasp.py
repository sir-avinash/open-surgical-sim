"""Pinned Dev bimanual needle-regrasp external camera and source IDs."""
from .dev_psm_external import DevPsmExternalView


class DevNeedleRegraspView(DevPsmExternalView):
    def _source_bodies(self):
        env=self.env
        arms={prefix:{name:i for i,name in enumerate(env.robot.model.body_label)
                      if name.split('/')[-1].startswith(prefix+'_')}
              for prefix in ('psm','psm2')}
        return {0:env.plane_bodies,1:arms['psm'],2:env.table_bodies,
                4:arms['psm2'],5:env.needle_bodies}
