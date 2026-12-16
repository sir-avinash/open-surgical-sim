"""Live Newton visual geometry in USD; Newton remains the only physics owner."""
import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose):
    matrix=np.eye(4)
    matrix[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3,3]=pose[:3]
    return matrix


def visual_mesh(model, index):
    """Use Newton's own primitive tessellation and authored source mesh data."""
    import newton
    kind=newton.GeoType(int(model.shape_type.numpy()[index]))
    scale=model.shape_scale.numpy()[index]
    if kind in (newton.GeoType.MESH,newton.GeoType.CONVEX_MESH):
        source=model.shape_source[index]
        return source,np.asarray(source.vertices)*scale
    kwargs={'compute_inertia':False}
    if kind==newton.GeoType.PLANE:
        source=newton.Mesh.create_plane(*(float(s) if s>0 else 1000. for s in scale[:2]),**kwargs)
    elif kind==newton.GeoType.BOX:
        source=newton.Mesh.create_box(*map(float,scale),duplicate_vertices=True,**kwargs)
    elif kind==newton.GeoType.SPHERE:
        source=newton.Mesh.create_sphere(float(scale[0]),**kwargs)
    elif kind==newton.GeoType.ELLIPSOID:
        source=newton.Mesh.create_ellipsoid(*map(float,scale),**kwargs)
    elif kind in (newton.GeoType.CAPSULE,newton.GeoType.CYLINDER,newton.GeoType.CONE):
        factory={newton.GeoType.CAPSULE:newton.Mesh.create_capsule,
                 newton.GeoType.CYLINDER:newton.Mesh.create_cylinder,newton.GeoType.CONE:newton.Mesh.create_cone}[kind]
        source=factory(*map(float,scale[:2]),up_axis=newton.Axis.Z,**kwargs)
    else:raise NotImplementedError(f'USD visual geometry {kind}')
    return source,np.asarray(source.vertices)


class NewtonUsdScene:
    def __init__(self, stage, model, root='/Newton'):
        from pxr import UsdGeom,Gf,Sdf
        import newton
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage),1.):raise ValueError('Newton USD scene requires meter units')
        if stage.GetPrimAtPath(root):raise ValueError(f'USD root already exists: {root}')
        self.stage,self.model,self.root=stage,model,root
        UsdGeom.Xform.Define(stage,root)
        self.body_ops={};self.shape_paths={};self.unhandled_textures=[];self.texture_paths={}
        flags=model.shape_flags.numpy();bodies=model.shape_body.numpy()
        transforms=model.shape_transform.numpy();colors=model.shape_color.numpy() if model.shape_color is not None else np.full((len(bodies),3),.5)
        for i,body in enumerate(bodies):
            if not int(flags[i])&int(newton.ShapeFlags.VISIBLE):continue
            body=int(body)
            parent=f'{root}/body_{body}' if body>=0 else f'{root}/static'
            if body>=0 and body not in self.body_ops:
                self.body_ops[body]=UsdGeom.Xform.Define(stage,parent).AddTransformOp()
            else:UsdGeom.Xform.Define(stage,parent)
            path=f'{parent}/shape_{i}'
            mesh=UsdGeom.Mesh.Define(stage,path)
            source,vertices=visual_mesh(model,i)
            override=getattr(model,'surrol_shape_texture_overrides',{}).get(i)
            if override is not None:
                # Texture changes are per shape; never mutate shared imported meshes.
                import copy
                source=copy.copy(source)
                source.texture=override
                default_uv=getattr(model,'surrol_shape_uv_defaults',{}).get(i)
                if getattr(source,'uvs',None) is None and default_uv is not None:
                    from types import SimpleNamespace
                    source=SimpleNamespace(**{name:getattr(source,name,None) for name in
                        ('vertices','indices','normals','texture','roughness','metallic')},
                        uvs=np.tile(default_uv,(len(vertices),1)))
            indices=np.asarray(source.indices).reshape(-1)
            mesh.CreatePointsAttr(vertices.tolist())
            mesh.CreateFaceVertexCountsAttr([3]*(len(indices)//3))
            mesh.CreateFaceVertexIndicesAttr(indices.tolist())
            mesh.CreateSubdivisionSchemeAttr('none')
            normals=getattr(source,'normals',None)
            if normals is not None and len(normals):
                normals=np.asarray(normals).copy()
                import newton
                if int(model.shape_type.numpy()[i]) in (int(newton.GeoType.MESH),int(newton.GeoType.CONVEX_MESH)):
                    normals=normals/model.shape_scale.numpy()[i]
                    lengths=np.linalg.norm(normals,axis=-1,keepdims=True)
                    normals=normals/np.maximum(lengths,1e-30)
                mesh.CreateNormalsAttr(normals.tolist())
                mesh.SetNormalsInterpolation('vertex' if len(normals)==len(vertices) else 'faceVarying')
            uvs=getattr(source,'uvs',None)
            if uvs is not None:
                primvar=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
                    'vertex' if len(uvs)==len(vertices) else 'faceVarying')
                primvar.Set(np.asarray(uvs).tolist())
            mesh.CreateDisplayColorAttr([tuple(map(float,colors[i]))])
            mesh.CreateDisplayOpacityAttr([getattr(model,'surrol_shape_opacity',{}).get(i,1.)])
            mesh.CreateDoubleSidedAttr(True)
            mesh.AddTransformOp().Set(Gf.Matrix4d(pose_matrix(transforms[i]).T.tolist()))
            if getattr(source,'texture',None) is not None:
                from surgical_sim.assets import ROOT
                from .texture_material import bind_texture
                texture=bind_texture(stage,mesh,source,colors[i],getattr(model,'surrol_shape_opacity',{}).get(i,1.),
                    material_path=f'{root}/Materials/shape_{i}',cache_dir=ROOT/'runs/surrol/texture-cache')
                if texture is None:self.unhandled_textures.append(i)
                else:self.texture_paths[i]=texture
            elif getattr(model,'surrol_shape_opacity',{}).get(i,1.)<1.:
                from .texture_material import bind_color
                bind_color(stage,mesh,colors[i],model.surrol_shape_opacity[i],
                           material_path=f'{root}/Materials/shape_{i}')
            self.shape_paths[i]=path

    def sync(self, state):
        from pxr import Gf
        poses=state.body_q.numpy()
        for body,op in self.body_ops.items():op.Set(Gf.Matrix4d(pose_matrix(poses[body]).T.tolist()))

    def register_body(self, camera, body, object_id=None):
        if body not in self.body_ops:raise ValueError(f'Body {body} has no visible geometry')
        camera.register_object(self.stage.GetPrimAtPath(f'{self.root}/body_{body}'),body if object_id is None else object_id)

    def close(self):
        self.stage.RemovePrim(self.root)
