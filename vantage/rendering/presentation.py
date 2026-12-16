"""Task-agnostic presentation layer for rollout videos.

Applied only to rollout videos (never to image observations): steel tools and
needles, matte black table and ground, a near-camera headlight, and a fixed
camera framed so tool tips and the manipulated objects stay inside the image.
Roles come from rigid-body names and the environment's own body dictionaries.
"""
import numpy as np

STEEL=dict(color=(.78,.80,.84),metallic=1.,roughness=.22)
NEEDLE=dict(color=(.95,.96,1.),metallic=1.,roughness=.08)  # polished steel needle: mirror-like, so highlights streak along the wire
NEEDLE_GLOW=(.14,.145,.16)  # faint self-light only: the old strong glow (.45) flattened the metal into a white line; this keeps the dark reflections visible on black
GUNMETAL=dict(color=(.085,.09,.10),metallic=1.,roughness=.45)  # dark steel shaft: the headlight must not blow it out at close range
BLACK_TABLE=dict(color=(.015,.015,.017),metallic=0.,roughness=1.)
# Table-surface choices for domain randomization: base RGB (linear-ish display colour).
SURFACES={'black':(.015,.015,.017),'gray':(.08,.08,.085),'teal':(.012,.15,.16),'navy':(.012,.03,.15)}
GAUZE=dict(color=(.74,.70,.62),metallic=0.,roughness=.85)  # warm off-white: clear of clipping, far brighter than any dark surface
TISSUE=dict(color=(.78,.26,.22),metallic=0.,roughness=.45)  # soft-tissue block: saturated red-pink, matte-wet
PIECE=dict(color=(.50,.14,.58),metallic=0.,roughness=.5)  # pale rigid task pieces (match-board digits): violet, distinct from cream/black/red/green/blue
TOOL_GLOW={'tool_shaft':(.03,.03,.035),'tool_tip':(.05,.05,.055)}
HEADLIGHT_REF_DISTANCE=.5  # camera-target distance at which HEADLIGHT_INTENSITY gives the reference exposure
PEG=dict(color=(.62,.62,.60),metallic=0.,roughness=.5)
TRAY_LIFT=(1.5,.03)    # raised parts (tray top, rim): surface*gain+offset, so edges stay readable
BOARD_LIFT=(2.0,.05)   # base plates / boards carrying pegs


def sample_surface(kind='black',seed=0):
    """Seeded table-surface appearance: matte cloth-like, slight hue/brightness/roughness variation.

    Returns a JSON-serializable record suitable for episode metadata.
    """
    import colorsys
    if kind not in SURFACES:raise ValueError(f'Unknown surface {kind!r}; choose from {sorted(SURFACES)}')
    rng=np.random.RandomState(int(seed)+7919)
    h,sat,v=colorsys.rgb_to_hsv(*SURFACES[kind])
    hue_shift=float(rng.uniform(-.015,.015)) if kind!='black' else 0.
    gain=float(rng.uniform(.85,1.15))
    roughness=float(rng.uniform(.85,1.))
    rgb=colorsys.hsv_to_rgb((h+hue_shift)%1.,sat,min(v*gain,1.))
    return {'surface':kind,'seed':int(seed),'color':[float(c) for c in rgb],'hue_shift':hue_shift,
            'brightness_gain':gain,'roughness':roughness,'metallic':0.,'specular':0.}
STEEL_LINKS=('gripper','tip','jaw')
OBJECT_ATTRS=('needle_bodies','object_bodies','block_bodies','board_bodies','tray_bodies')
POINT_ATTRS=('needle_bodies','object_bodies','block_bodies')
FOV=45.
ELEVATION_MIN=np.deg2rad(45.)  # reference endoscope views look down at about 45 degrees
HEADLIGHT_INTENSITY=float(__import__('os').environ.get('PRES_HEADLIGHT',1.6e4))
DOME_INTENSITY=float(__import__('os').environ.get('PRES_DOME',100.))


def _flatten(value):
    """Yield body indices from a dict, a body index or nested lists/dicts of them."""
    if isinstance(value,dict):
        for item in value.values():yield from _flatten(item)
    elif isinstance(value,(list,tuple)):
        for item in value:yield from _flatten(item)
    elif isinstance(value,(int,np.integer)):yield int(value)


def _bind_pbr(stage,prim,path,color,metallic,roughness,specular=None,emissive=None):
    from pxr import UsdShade,Sdf
    material=UsdShade.Material.Define(stage,path)
    surface=UsdShade.Shader.Define(stage,path+'/Surface');surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(tuple(map(float,color)))
    surface.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(metallic))
    surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(roughness))
    if emissive is not None:surface.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(tuple(map(float,emissive)))
    if specular is not None:
        surface.CreateInput('useSpecularWorkflow',Sdf.ValueTypeNames.Int).Set(1)
        surface.CreateInput('specularColor',Sdf.ValueTypeNames.Color3f).Set((specular,)*3)
    surface.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants)


def tool_bodies(env):
    return {i for i,name in enumerate(env.robot.model.body_label)
            if name.split('/')[-1].startswith(('psm_','psm2_'))}


def _is_pale(rgb):
    rgb=np.asarray(rgb,float)
    return float(rgb@[.2126,.7152,.0722])>.5 and float(rgb.max()-rgb.min())<.25


def _lift(color,lift):
    return tuple(float(min(c*lift[0]+lift[1],1.)) for c in color)


def apply_materials(view,env,surface=None):
    """Steel tools, glowing steel needle, and every pale support surface recoloured from the seeded surface.

    Support surface = table, ground, tray, boards/base plates: any untextured pale shape that is
    not a task object. Pale task objects (gauze) become a warm off-white (never saturated).
    """
    scene=view.scene;stage=view.stage;model=env.robot.model
    tools=tool_bodies(env)
    surface=surface or sample_surface('black')
    base=surface['color']
    table=set(_flatten(getattr(env,'table_bodies',{})))|set(_flatten(getattr(env,'plane_bodies',{})))
    objects=set()
    for attr in OBJECT_ATTRS[:3]:objects|=set(_flatten(getattr(env,attr,{})))
    objects|=set(_flatten(getattr(env,'goal_bodies',{})))
    needle=set(_flatten(getattr(env,'needle_bodies',{}))) if 'needle' in str(getattr(env,'OBJECT_URDF','needle')).lower() and not hasattr(env,'block_bodies') and not hasattr(env,'object_bodies') and 'match_board' not in type(env).__module__ else set()
    if 'needle_rings' in type(env).__module__ or 'needle_rings' in type(env).__mro__[1].__module__:
        needle|=set(_flatten(env.source_bodies.get(13,{})))  # NeedleRings keeps its needle only in source_bodies (id 13)
    boards=set(_flatten(getattr(env,'board_bodies',{})))
    bodies=model.shape_body.numpy();colors=model.shape_color.numpy()
    roles={}
    for shape,path in scene.shape_paths.items():
        body=int(bodies[shape]);prim=stage.GetPrimAtPath(path);emissive=None;specular=None
        if body<0 or body in table:role,spec='table',dict(color=base,metallic=0.,roughness=surface['roughness']);specular=0.
        elif body in tools:
            link=model.body_label[body].split('/')[-1]
            role,spec=('tool_tip',STEEL) if any(k in link for k in STEEL_LINKS) else ('tool_shaft',GUNMETAL)
            emissive=TOOL_GLOW[role]  # faint self-light: dark steel stays a readable silhouette against the black surface at any range
        elif body in needle:role,spec,emissive='needle',NEEDLE,NEEDLE_GLOW
        elif shape in scene.texture_paths:continue
        elif body in boards and not _is_pale(colors[shape]) and float(np.ptp(colors[shape]))<.15:
            role,spec='peg',PEG   # grey pegs would vanish against a dark base plate
        elif not _is_pale(colors[shape]):continue
        elif body in objects:role,spec=('gauze',GAUZE) if 'gauze' in str(getattr(env,'OBJECT_URDF','')).lower() else ('piece',PIECE)
        else:
            lift=BOARD_LIFT if body in boards else TRAY_LIFT
            role,spec='board' if body in boards else 'tray',dict(color=_lift(base,lift),metallic=0.,roughness=surface['roughness']);specular=0.
        _bind_pbr(stage,prim,f'{scene.root}/PresentationMaterials/{role}_{shape}',spec['color'],spec['metallic'],spec['roughness'],specular=specular,emissive=emissive)
        roles[role]=roles.get(role,0)+1
    return roles


def add_headlight(stage,root,*,dome_path='/RolloutLight',distance=None,min_gain=1.):
    """Dim the uniform dome to a fill and add a bright light that follows the camera."""
    from pxr import UsdLux,UsdGeom,Gf
    dome=stage.GetPrimAtPath(dome_path)
    if dome:UsdLux.DomeLight(dome).GetIntensityAttr().Set(DOME_INTENSITY)
    light=UsdLux.SphereLight.Define(stage,root+'/Headlight')
    # Irradiance falls as 1/d^2, so far framings (large boards) get proportionally more power; near ones keep the reference.
    gain=min(max((distance/HEADLIGHT_REF_DISTANCE)**2,min_gain),4.) if distance else 1.
    # Close-up framings (min_gain<1) shrink the light with the camera distance so the sphere never intersects the scene.
    radius=.15*min(1.,distance/HEADLIGHT_REF_DISTANCE) if (min_gain<1. and distance) else .15
    light.CreateRadiusAttr(radius);light.CreateIntensityAttr(HEADLIGHT_INTENSITY*gain);light.CreateColorAttr((1.,.97,.92))
    op=UsdGeom.Xformable(light).AddTranslateOp()
    return op


class CameraIntrinsics:
    def __init__(self,view):
        cam=view.camera.camera
        self.tan_v=cam.GetVerticalApertureAttr().Get()/(2*cam.GetFocalLengthAttr().Get())
        self.aspect=view.camera.width/view.camera.height


def look_at_world(eye,target):
    """Camera-to-world rotation and translation for a Z-up look-at (camera looks along -Z)."""
    f=np.asarray(target,float)-eye;f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1.]);r/=np.linalg.norm(r)
    u=np.cross(r,f)
    return np.stack([r,u,-f],axis=1)


def project(points,eye,rot,intrinsics):
    """Normalized device coordinates in [-1,1]^2 (x right, y up) and depth."""
    cam=(np.asarray(points,float)-eye)@rot
    depth=-cam[...,2]
    return np.stack([cam[...,0]/depth/(intrinsics.tan_v*intrinsics.aspect),cam[...,1]/depth/intrinsics.tan_v],axis=-1),depth


def fit_camera(points,direction,intrinsics,margin=.18,iterations=40):
    """Fixed eye that keeps every point inside the frame with the given NDC margin.

    `direction` is the unit vector from the look-at target toward the eye; the
    view orientation of the task's own camera is preserved, only the framing moves.
    """
    points=np.asarray(points,float).reshape(-1,3)
    direction=np.asarray(direction,float)/np.linalg.norm(direction)
    target=(points.min(0)+points.max(0))/2
    dist=1.
    limit=1.-margin
    for _ in range(iterations):
        eye=target+dist*direction;rot=look_at_world(eye,target)
        ndc,_=project(points,eye,rot,intrinsics)
        center=(ndc.max(0)+ndc.min(0))/2
        # Recentre in the image plane, then change distance until the extent just fits.
        depth=dist
        target=target+rot[:,0]*center[0]*depth*intrinsics.tan_v*intrinsics.aspect+rot[:,1]*center[1]*depth*intrinsics.tan_v
        eye=target+dist*direction;rot=look_at_world(eye,target)
        ndc,_=project(points,eye,rot,intrinsics)
        extent=np.abs(ndc).max()
        dist=max(dist*max(extent/limit,.05),.05) if extent>0 else dist
    eye=target+dist*direction
    return eye,target


class Presentation:
    """Install materials, light and a fixed framed camera on a NeedleRings-family view."""

    def __init__(self,env,view,points,*,margin=.18,surface=None,min_gain=1.):
        self.surface=surface or sample_surface('black')
        self.env,self.view=env,view
        self.intrinsics=CameraIntrinsics(view)
        view._sync_camera()
        original=np.array(view.camera.transform.Get()).T  # camera-to-world, column vectors
        direction=original[:3,3]
        base=np.asarray(points,float)
        # Original camera looks at its own target; reuse its viewing direction.
        forward=-original[:3,2]
        direction=-forward/np.linalg.norm(forward)
        elevation=np.arcsin(direction[2])
        if elevation<ELEVATION_MIN:
            horizontal=direction[:2]/np.linalg.norm(direction[:2])
            direction=np.r_[np.cos(ELEVATION_MIN)*horizontal,np.sin(ELEVATION_MIN)]
        self.eye,self.target=fit_camera(base,direction,self.intrinsics,margin)
        self.rot=look_at_world(self.eye,self.target)
        self.margin_request=margin
        self.roles=apply_materials(view,env,self.surface)
        getattr(view,'post_materials',lambda surface:None)(self.surface)
        self.distance=float(np.linalg.norm(self.eye-self.target))
        self.light_op=add_headlight(view.stage,view.root,distance=self.distance,min_gain=min_gain)
        self._wrap()
        self._apply_pose()
        self.min_margin=np.inf;self.worst=None;self.contrast=[]

    def _apply_pose(self):
        from pxr import Gf
        m=np.eye(4);m[:3,:3]=self.rot;m[:3,3]=self.eye
        self.view.camera.transform.Set(Gf.Matrix4d(m.T.tolist()))
        # Headlight just above the lens, pushed slightly toward the scene.
        self.light_op.Set(Gf.Vec3d(*(self.eye+self.rot[:,1]*.1*np.linalg.norm(self.eye-self.target))))

    def _wrap(self):
        view=self;inner=view.view
        sync_camera=inner._sync_camera;build=inner._build
        def _sync_camera():sync_camera();view._apply_pose()
        def _build():
            build();view.roles=apply_materials(inner,view.env,view.surface)
            getattr(inner,'post_materials',lambda surface:None)(view.surface)
        inner._sync_camera=_sync_camera;inner._build=_build

    def record(self,step,points):
        """Project tool tips and objects through the live camera; track margin to the frame edge."""
        ndc,depth=project(points,self.eye,self.rot,self.intrinsics)
        if (depth<=0).any():margin=-np.inf
        else:margin=float(1.-np.abs(ndc).max())  # NDC half-width units; 1.0 = at the centre
        if margin<self.min_margin:self.min_margin=margin;self.worst=step
        return margin

    def measure_contrast(self,step,frame):
        self.contrast.append({'step':step,'objects':surface_contrast(frame['rgb'],frame['mask'])})

    def summary(self):
        # Convert NDC margin (fraction of half-frame) to a fraction of the full frame dimension.
        return {'min_margin_ndc':float(self.min_margin),'min_margin_frame_fraction':float(self.min_margin/2),
                'worst_step':self.worst,'camera_distance':self.distance,'roles':self.roles,'surface':self.surface,'contrast':self.contrast}


def soft_positions(env):
    """Deformable (cloth / tet block) particle positions of an env, or None."""
    if hasattr(env,'cloth_pos'):return np.asarray(env.cloth_pos())
    return None


def tip_points(env):
    """Tool-tip positions only (k,3)."""
    pose=env.robot.link_pose
    return np.array([pose(n.split('/')[-1])[:3] for n in env.robot.model.body_label
                     if n.split('/')[-1] in ('psm_tool_tip_link','psm2_tool_tip_link')],float)


def wrist_points(env):
    """Tool wrist (yaw link) positions, same order as tip_points: used so the framing keeps the jaws' body in view."""
    pose=env.robot.link_pose
    return np.array([pose(n.split('/')[-1].replace('tip','yaw'))[:3] for n in env.robot.model.body_label
                     if n.split('/')[-1] in ('psm_tool_tip_link','psm2_tool_tip_link')],float)


def soft_sample(env,count=48):
    soft=soft_positions(env)
    if soft is None:return np.zeros((0,3))
    soft=soft[np.isfinite(soft).all(1)]
    return soft[::max(len(soft)//count,1)]


def window_points(steps,radius,use_wrist=False):
    """Framing set for a close camera: soft-body points at every step plus only those tool tips
    that come within `radius` of the soft body (the manipulation window). `steps`: [(tips,soft),...]."""
    out=[]
    for tips,soft,wrist in steps:
        out.append(soft)
        if len(soft) and len(tips):
            c=soft.mean(0);near=np.linalg.norm(tips-c,axis=1)<radius
            if near.any():out.append(tips[near])
            if use_wrist:out.append(wrist[near])
    return np.concatenate(out)


def mask_width_fraction(mask,object_id):
    cols=np.where((mask==object_id).any(0))[0]
    return float((cols.max()-cols.min()+1)/mask.shape[1]) if len(cols) else 0.


def tracked_points(env):
    """Tool-tip and manipulated-object positions at the current state (N,3)."""
    pose=env.robot.link_pose
    pts=[]
    for name in env.robot.model.body_label:
        last=name.split('/')[-1]
        if last in ('psm_tool_tip_link','psm2_tool_tip_link'):pts.append(pose(last)[:3])
    q=env.robot.state.body_q.numpy();com=env.robot.model.body_com.numpy()
    from scipy.spatial.transform import Rotation
    for attr in POINT_ATTRS:
        for body in _flatten(getattr(env,attr,{})):
            pts.append(q[body,:3]+Rotation.from_quat(q[body,3:]).apply(com[body]))
    soft=soft_positions(env)
    if soft is not None and len(soft):
        soft=soft[np.isfinite(soft).all(1)]
        pts.extend(soft[::max(len(soft)//48,1)])
    return np.array(pts,float)


def _luminance(rgb):
    lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    return lin@np.array([.2126,.7152,.0722])


def surface_contrast(frame,mask,table_ids=(0,2),tool_ids=(1,)):
    """Per object-ID contrast against table pixels: mean luminance (linear, 0-1) and hue difference (deg).

    Object IDs are every mask ID that is neither table/ground, tool nor background (-1).
    Hue difference is meaningless for near-grey pixels, so saturation is also reported.
    """
    import colorsys
    rgb=np.asarray(frame,float)/255.
    table=np.isin(mask,table_ids)
    if table.sum()<50:return {}
    t_mean=rgb[table].mean(0);t_lum=float(_luminance(t_mean))
    t_h,t_s,_=colorsys.rgb_to_hsv(*t_mean)
    out={}
    for oid in np.unique(mask):
        if oid==-1 or oid in table_ids or oid in tool_ids or (mask==oid).sum()<20:continue
        o_mean=rgb[mask==oid].mean(0);o_lum=float(_luminance(o_mean))
        o_h,o_s,_=colorsys.rgb_to_hsv(*o_mean)
        dh=abs((o_h-t_h+.5)%1.-.5)*360
        out[int(oid)]={'pixels':int((mask==oid).sum()),'object_luminance':o_lum,'table_luminance':t_lum,
            'luminance_ratio':(max(o_lum,t_lum)+.01)/(min(o_lum,t_lum)+.01),'hue_diff_deg':float(dh),
            'object_saturation':float(o_s),'table_saturation':float(t_s)}
    return out


def boundary_faces(tets):
    """Outer triangles of a tetrahedral mesh (faces used by exactly one tet)."""
    tets=np.asarray(tets).reshape(-1,4)
    faces=np.concatenate([tets[:,[0,2,1]],tets[:,[0,1,3]],tets[:,[0,3,2]],tets[:,[1,2,3]]])
    key=np.sort(faces,axis=1)
    _,inverse,counts=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    return faces[counts[inverse.reshape(-1)]==1]


class SoftMesh:
    """USD triangle mesh for a deformable body drawn with the shared role material (no per-vertex colours)."""

    def __init__(self,stage,path,faces,role_spec,*,source_id=3):
        from pxr import UsdGeom,UsdShade
        faces=np.asarray(faces).reshape(-1,3)
        self.stage,self.path,self.source_id=stage,path,source_id
        self.mesh=UsdGeom.Mesh.Define(stage,path)
        self.mesh.CreateSubdivisionSchemeAttr('none');self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateFaceVertexCountsAttr([3]*len(faces));self.mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        self.mesh.CreateDisplayColorAttr([tuple(map(float,role_spec['color']))])
        _bind_pbr(stage,self.mesh.GetPrim(),path+'_Material',role_spec['color'],role_spec['metallic'],role_spec['roughness'],specular=0.)

    def update(self,points):
        from pxr import Vt
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points,dtype=np.float32)))


class SceneView:
    """View for tasks that draw the Newton rigid scene plus deformable meshes (gauze cloth, tissue block).

    Presents the same interface as the registered views (`scene`, `stage`, `root`, `camera`,
    `_sync_camera`, `_build`, `capture`) so `Presentation` treats every task identically.
    Mask IDs: 0 static scene, 1 tools, 3+ soft bodies.
    """

    def __init__(self,env,stage,*,root,soft=(),width=848,height=480):
        from surgical_sim.rendering.newton_scene import NewtonUsdScene
        from surgical_sim.rendering.isaac_camera import IsaacEcmCamera
        self.env,self.stage,self.root,self.soft=env,stage,root,list(soft)
        self.width,self.height=width,height
        self.scene=NewtonUsdScene(stage,env.robot.model,root=root)
        self.camera=IsaacEcmCamera(stage,path=root+'/Cam',width=width,height=height,vertical_fov=FOV,clipping=(.01,20.))
        # The registered task views have an infinite ground plane; these scenes only own a small
        # platform, so add a visual-only ground (no physics) to keep the background from showing the dome.
        from pxr import UsdGeom
        z0=float(getattr(env,'PLATFORM_TOP',3.45))-1.0
        ground=UsdGeom.Mesh.Define(stage,root+'/Ground');half=30.
        ground.CreatePointsAttr([(-half+2.75,-half,z0),(half+2.75,-half,z0),(half+2.75,half,z0),(-half+2.75,half,z0)])
        ground.CreateFaceVertexCountsAttr([4]);ground.CreateFaceVertexIndicesAttr([0,1,2,3]);ground.CreateDoubleSidedAttr(True)
        self.ground=ground
        static=stage.GetPrimAtPath(root+'/static')
        if static:self.camera.register_object(static,0)
        self.camera.register_object(ground.GetPrim(),0)
        for body in tool_bodies(env):
            if body in self.scene.body_ops:self.scene.register_body(self.camera,body,1)
        for mesh in self.soft:self.camera.register_object(mesh.mesh.GetPrim(),mesh.source_id)
        self.default_eye=np.array([2.74,0.,3.42])+np.array([.30,-.02,.20]);self.default_target=np.array([2.74,0.,3.42])
        self.closed=False
        self._sync_camera()

    def _build(self):pass

    def post_materials(self,surface):
        """Ground takes the seeded surface; the platform is lifted like a tray so its edge stays readable."""
        _bind_pbr(self.stage,self.ground.GetPrim(),self.root+'/PresentationMaterials/ground',surface['color'],0.,surface['roughness'],specular=0.)
        for shape,path in self.scene.shape_paths.items():
            if int(self.env.robot.model.shape_body.numpy()[shape])<0:
                _bind_pbr(self.stage,self.stage.GetPrimAtPath(path),f'{self.root}/PresentationMaterials/platform_{shape}',
                          _lift(surface['color'],TRAY_LIFT),0.,surface['roughness'],specular=0.)

    def _sync_camera(self):
        from pxr import Gf
        world=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self.default_eye),Gf.Vec3d(*self.default_target),Gf.Vec3d(0,0,1)).GetInverse()
        self.camera.transform.Set(world)

    def sync(self):
        self.scene.sync(self.env.robot.state)
        pos=soft_positions(self.env)
        for mesh in self.soft:mesh.update(pos)
        self._sync_camera()

    def capture(self):
        self.sync()
        return self.camera.capture()

    def close(self):
        if self.closed:return
        self.camera.close();self.scene.close();self.closed=True
