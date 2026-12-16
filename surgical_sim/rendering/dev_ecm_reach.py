"""Dev ECMReach live camera and noncolliding source goal marker.

The source task scales the sphere URDF by three and creates it after the
floor and ECM. This optional real camera does not replace the source stub.
"""
from .dev_needle_reach import DevNeedleReachView


class DevECMReachView(DevNeedleReachView):
    MARKER_SCALE=3.
    MARKER_SOURCE_ID=2

    def __init__(self,env,stage,*,root='/DevECMReach',width=256,height=256,camera_factory=None):
        super().__init__(env,stage,root=root,width=width,height=height,camera_factory=camera_factory)
