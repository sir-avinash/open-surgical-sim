"""Calibrated SurRoL ECM RGB/depth/object masks in an active Isaac Sim 6.0.1 app."""
import numpy as np
from surgical_sim.robots.ecm_camera import camera_matrices


class IsaacEcmCamera:
    def __init__(self, stage, path='/SurrolCamera', width=256, height=256, *, vertical_fov=60., clipping=(.01,10.)):
        from pxr import UsdGeom
        import omni.replicator.core as rep
        if width<=0 or height<=0:raise ValueError('Image dimensions must be positive')
        if not np.isfinite(vertical_fov) or not 0<vertical_fov<180:raise ValueError('Expected field of view in (0, 180)')
        if len(clipping)!=2 or not np.isfinite(clipping).all() or not 0<clipping[0]<clipping[1]:
            raise ValueError('Expected positive increasing clipping distances')
        self.rep=rep
        self.object_paths={}
        self.width,self.height=width,height
        self.camera=UsdGeom.Camera.Define(stage,path)
        self.camera.ClearXformOpOrder()
        self.transform=self.camera.AddTransformOp()
        self.camera.CreateProjectionAttr('perspective')
        aperture=20.955
        self.camera.CreateVerticalApertureAttr(aperture)
        self.camera.CreateHorizontalApertureAttr(aperture*width/height)
        self.camera.CreateFocalLengthAttr(aperture/(2*np.tan(np.deg2rad(vertical_fov)/2)))
        self.camera.CreateClippingRangeAttr(clipping)
        self.product=rep.create.render_product(path,(width,height))
        self.annotators={name:rep.AnnotatorRegistry.get_annotator(name) for name in
                         ('rgb','distance_to_image_plane','instance_id_segmentation_fast')}
        for annotator in self.annotators.values():annotator.attach(self.product)

    def register_object(self, prim, object_id):
        if int(object_id)<0:raise ValueError('Object IDs must be nonnegative')
        self.object_paths[str(prim.GetPath())]=int(object_id)

    def set_pose(self, eef_pose, tip_position):
        from pxr import Gf
        view,_=camera_matrices(eef_pose,tip_position,self.width,self.height)
        # USD uses row-vector matrices; the source view matrix uses columns.
        self.transform.Set(Gf.Matrix4d(np.linalg.inv(view).T.tolist()))

    def capture(self):
        # Flush USD changes before the acquisition frame. Hold stage
        # time fixed: Newton owns simulation time, not the render orchestrator.
        self.rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=False)
        self.rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=False)
        rgb=self.annotators['rgb'].get_data()
        depth=self.annotators['distance_to_image_plane'].get_data()
        depth=np.asarray(depth)
        if depth.shape!=(self.height,self.width) or np.isnan(depth).any():
            raise RuntimeError('Depth annotator has not produced a complete frame')
        objects=np.full(depth.shape,-1,dtype=np.int32)
        # Isaac 6.0.1's instance-ID annotator exposes an invalid buffer when no
        # geometry is visible. Infinite metric depth proves every ray missed;
        # avoid reading that buffer and return the exact empty object mask.
        if np.isfinite(depth).any():
            segmentation=self.annotators['instance_id_segmentation_fast'].get_data()
            ids=np.asarray(segmentation['data'])
            labels=segmentation['info']['idToLabels']
            for instance_id,path in labels.items():
                matches=[root for root in self.object_paths if path==root or path.startswith(root+'/')]
                if matches:objects[ids==int(instance_id)]=self.object_paths[max(matches,key=len)]
        if np.asarray(rgb).shape[:2]!=(self.height,self.width):
            raise RuntimeError('Camera annotators have not produced a complete frame')
        return {'rgb':np.asarray(rgb)[...,:3].copy(),'depth':np.asarray(depth).copy(),'mask':objects}

    def close(self):
        for annotator in self.annotators.values():annotator.detach(self.product)
        self.product.destroy()
