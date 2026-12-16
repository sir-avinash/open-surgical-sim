"""Update a USD tissue surface without adding another physics owner."""
import numpy as np

from surgical_sim.softbody.surface import reconstruct_surface


class TissueUsdMesh:
    def __init__(self, stage, path='/Tissue', *, color=(.93, .33, .23)):
        from pxr import UsdGeom
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.):
            raise ValueError('Tissue USD mesh requires meter units')
        if stage.GetPrimAtPath(path):
            raise ValueError(f'USD prim already exists: {path}')
        self.stage, self.path, self.color = stage, path, color
        self.root = UsdGeom.Xform.Define(stage, path).GetPrim()
        self.mesh = None
        self.generation = 0

    def _replace_mesh(self):
        from pxr import UsdGeom
        if self.mesh is not None:
            self.stage.RemovePrim(self.mesh.GetPath())
        self.mesh = UsdGeom.Mesh.Define(self.stage, f'{self.path}/surface_{self.generation}')
        self.generation += 1
        self.mesh.CreateSubdivisionSchemeAttr('none')
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateDisplayColorAttr([self.color])
        self.mesh.SetNormalsInterpolation('vertex')

    def sync(self, mpm, *, deformation_colors=False, **surface_options):
        from pxr import Vt,UsdGeom,Sdf
        if deformation_colors:surface_options['with_deformation']=True
        surface = reconstruct_surface(mpm, **surface_options)
        colors=None
        if deformation_colors:
            from surgical_sim.softbody.colors import source_deformation_colors
            colors=source_deformation_colors(surface.deformation)
        # Like SurRoL's remove/recreate visual mesh path, replace topology.
        # Isaac retains stale ray geometry for in-place empty mesh updates.
        self._replace_mesh()
        self.mesh.CreateVisibilityAttr().Set('inherited' if len(surface.vertices) else 'invisible')
        self.mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(surface.vertices, dtype=np.float32)))
        self.mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(surface.faces), 3, np.int32)))
        self.mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(surface.faces.reshape(-1), dtype=np.int32)))
        self.mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(surface.normals, dtype=np.float32)))
        extent = np.array([surface.vertices.min(axis=0), surface.vertices.max(axis=0)], np.float32) if len(surface.vertices) else np.zeros((2,3), np.float32)
        self.mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
        if colors is not None:
            self.mesh.GetDisplayColorPrimvar().SetInterpolation('vertex')
            self.mesh.GetDisplayColorAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors[:,:3],dtype=np.float32)))
            self.mesh.CreateDisplayOpacityPrimvar('vertex').Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(colors[:,3],dtype=np.float32)))
            UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar('surrolDeformation',Sdf.ValueTypeNames.FloatArray,'vertex').Set(
                Vt.FloatArray.FromNumpy(np.ascontiguousarray(surface.deformation,dtype=np.float32)))
        return surface

    def close(self):
        self.stage.RemovePrim(self.path)
