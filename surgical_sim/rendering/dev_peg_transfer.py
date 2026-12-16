"""Reset-aware ECM view with pinned source IDs for Dev PegTransferRL."""
from .dev_needle_reach import DevNeedleReachView


class DevPegTransferView(DevNeedleReachView):
    def __init__(self,env,stage,*,root='/DevPegTransfer',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)
