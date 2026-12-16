"""Preserve SurRoL VHACD OBJ components during Newton's URDF import.

Newton 1.2.1's mesh loader forces OBJ scenes into one mesh. A convex native
backend would then fill a needle's hollow arc. Expand each authored OBJ object
into a separate collision element, with exact source vertices and triangles.
"""
from pathlib import Path
import copy
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from surgical_sim.assets import ROOT


def obj_parts(path):
    vertices=[];groups=[];faces=[];name='default'
    for line in Path(path).read_text().splitlines():
        fields=line.split()
        if not fields:continue
        if fields[0]=='v':vertices.append([float(v) for v in fields[1:4]])
        elif fields[0]=='o':
            if faces:groups.append((name,faces));faces=[]
            name=fields[1]
        elif fields[0]=='f':
            ids=[int(v.split('/')[0]) for v in fields[1:]]
            ids=[i-1 if i>0 else len(vertices)+i for i in ids]
            for k in range(1,len(ids)-1):faces.append([ids[0],ids[k],ids[k+1]])
    if faces:groups.append((name,faces))
    vertices=np.asarray(vertices)
    result=[]
    for name,faces in groups:
        faces=np.asarray(faces);used=np.unique(faces)
        remap={old:new for new,old in enumerate(used)}
        result.append((name,vertices[used],np.array([[remap[v] for v in f] for f in faces])))
    return result


def prepared_urdf(path,*,rebase_root=False):
    path=Path(path).resolve();tree=ET.parse(path)
    # Measured with Bullet 3.2.7: five pinned Match Board joint origins
    # use this malformed token. Bullet consumes its 0.0 prefix, not 0.04.
    # Normalize only the exact observed value; keep other parse failures strict.
    normalized=False
    for origin in tree.findall('.//origin'):
        if origin.get('xyz')=='0.02 0 0.0.04':
            origin.set('xyz','0.02 0 0');normalized=True
    # Include each referenced mesh in cache identity; source updates cannot
    # accidentally reuse a stale expanded collider.
    h=hashlib.sha256(path.read_bytes()+str(path).encode())
    h.update(b'relative-expanded-mesh-paths-v2')
    if rebase_root:h.update(b'root-inertial-frame-v1')
    if normalized:h.update(b'bullet-origin-0.0.04-prefix-v1')
    for mesh in tree.findall('.//mesh'):
        file=(path.parent/mesh.get('filename')).resolve()
        if file.is_file():h.update(file.read_bytes())
    directory=ROOT/'assets/cache/surrol-prepared'/h.hexdigest()[:20]
    output=directory/path.name
    if output.is_file():return output
    directory.mkdir(parents=True,exist_ok=True)
    for mesh in tree.findall('.//mesh'):
        mesh.set('filename',str((path.parent/mesh.get('filename')).resolve()))
    for link in tree.findall('link'):
        for collision in list(link.findall('collision')):
            mesh=collision.find('geometry/mesh')
            if mesh is None or not mesh.get('filename').lower().endswith('.obj'):continue
            parts=obj_parts(mesh.get('filename'))
            if len(parts)<=1:continue
            link.remove(collision)
            for index,(name,vertices,faces) in enumerate(parts):
                digest=hashlib.sha256((mesh.get('filename')+str(index)).encode()).hexdigest()[:12]
                target=directory/f'{digest}.obj'
                with target.open('w') as f:
                    f.write(f'o {name}\n')
                    for vertex in vertices:f.write('v '+' '.join(format(float(v),'.17g') for v in vertex)+'\n')
                    for face in faces:f.write('f '+' '.join(str(int(v)+1) for v in face)+'\n')
                element=copy.deepcopy(collision)
                element.find('geometry/mesh').set('filename',target.name)
                link.append(element)
    if rebase_root:rebase_root_inertial_frame(tree)
    tree.write(output,encoding='utf-8',xml_declaration=True)
    return output


def restore_collision_inertias(builder):
    """Replace zero URDF tensors using colliders, preserving authored mass/COM.

Newton's version-pinned shape integrator handles primitive and mesh tensors.
Only invalid zero tensors are replaced; bodies without colliders retain the
backend's regularization. This matches Bullet's geometry-derived policy but
exact Bullet box-approximation tensor parity is not claimed.
"""
    import newton
    import warp as wp
    from newton._src.geometry.inertia import compute_inertia_shape
    grouped={}
    for i,body in enumerate(builder.shape_body):
        if body<0 or not (builder.shape_flags[i]&newton.ShapeFlags.COLLIDE_SHAPES):continue
        if builder.body_mass[body]<=0 or np.any(np.asarray(builder.body_inertia[body])):continue
        mass,com,inertia=compute_inertia_shape(builder.shape_type[i],builder.shape_scale[i],builder.shape_source[i],1.)
        if mass<=0:continue
        transform=builder.shape_transform[i]
        center=np.asarray(wp.transform_point(transform,com))
        rotation=np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(transform))).reshape(3,3)
        tensor=rotation@np.asarray(inertia).reshape(3,3)@rotation.T
        grouped.setdefault(body,[]).append((mass,center,tensor))
    for body,parts in grouped.items():
        density=builder.body_mass[body]/sum(p[0] for p in parts)
        I=np.zeros((3,3))
        for mass,center,tensor in parts:
            delta=center-np.asarray(builder.body_com[body])
            I+=density*(tensor+mass*(np.dot(delta,delta)*np.eye(3)-np.outer(delta,delta)))
        builder.body_inertia[body]=wp.mat33(I)
        builder.body_inv_inertia[body]=wp.mat33(np.linalg.inv(I))
    return sorted(grouped)


def apply_contact_materials(builder,path,first_body=0):
    """Restore Bullet URDF contact tags that Newton's importer does not read.

Defaults (0.5 sliding, zero rolling/spinning/restitution) are checked against
PyBullet 3.2.7. Matching material coefficients does not imply matching contact
mixing, compliance or constraint solvers across the two engines.
    """
    import newton
    links={link.get('name'):link for link in ET.parse(path).findall('link')}
    fields=[('lateral_friction','shape_material_mu',.5),
            ('rolling_friction','shape_material_mu_rolling',0.),
            ('spinning_friction','shape_material_mu_torsional',0.),
            ('restitution','shape_material_restitution',0.)]
    updated=[]
    for shape,body in enumerate(builder.shape_body):
        if body<first_body or not (builder.shape_flags[shape]&newton.ShapeFlags.COLLIDE_SHAPES):continue
        link=links.get(builder.body_label[body].split('/')[-1])
        if link is None:continue
        for tag,attribute,default in fields:
            element=link.find('contact/'+tag)
            value=default if element is None else float(element.get('value'))
            if not np.isfinite(value) or value<0:raise ValueError(f'Invalid contact {tag}: {value}')
            getattr(builder,attribute)[shape]=value
        updated.append(shape)
    return updated


def origin_matrix(element):
    from scipy.spatial.transform import Rotation
    T=np.eye(4)
    if element is not None:
        T[:3,3]=np.fromstring(element.get('xyz','0 0 0'),sep=' ')
        T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(element.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return T


def root_inertial_frame(path):
    tree=ET.parse(path)
    root=_root_link(tree)
    return origin_matrix(root.find('inertial/origin'))


def _root_link(tree):
    children={j.find('child').get('link') for j in tree.findall('joint')}
    roots=[link for link in tree.findall('link') if link.get('name') not in children]
    if len(roots)!=1:raise ValueError('Expected one URDF root link')
    return roots[0]


def rebase_root_inertial_frame(tree):
    """Put a floating body's coordinates at its authored inertial frame.

The caller must multiply the source world spawn by root_inertial_frame,
scaling its translation with scene scale. Meshes and outgoing joint frames
are transformed inversely, so world geometry and descendant FK are unchanged.
The normalized root body's frame is COM, not the source root link frame.
    """
    from scipy.spatial.transform import Rotation
    root=_root_link(tree)
    C=origin_matrix(root.find('inertial/origin'));inverse=np.linalg.inv(C)
    targets=list(root.findall('visual'))+list(root.findall('collision'))
    targets += [j for j in tree.findall('joint') if j.find('parent').get('link')==root.get('name')]
    for target in targets:
        origin=target.find('origin');T=inverse@origin_matrix(origin)
        if origin is None:origin=ET.SubElement(target,'origin')
        origin.set('xyz',' '.join(format(v,'.17g') for v in T[:3,3]))
        origin.set('rpy',' '.join(format(v,'.17g') for v in Rotation.from_matrix(T[:3,:3]).as_euler('xyz')))
    inertial=root.find('inertial')
    if inertial is not None:
        origin=inertial.find('origin')
        if origin is None:origin=ET.SubElement(inertial,'origin')
        origin.set('xyz','0 0 0');origin.set('rpy','0 0 0')


def link_pose_at_zero(path,link,*,root_pose=None,scale=1.):
    """World pose (4x4) of a URDF link with every joint at zero, before Newton FK.

    Bullet scales joint-origin translations by globalScaling. Builder body poses
    are not forward-kinematics evaluated until finalization, so scene code that
    needs a link's spawn-time world pose (e.g. to place an object on a board
    cell) composes the fixed origin chain here.
    """
    tree=ET.parse(path)
    parent_of={j.find('child').get('link'):(j.find('parent').get('link'),j) for j in tree.findall('joint')}
    chain=[]
    while link in parent_of:
        parent,joint=parent_of[link];chain.append(joint);link=parent
    pose=np.eye(4) if root_pose is None else np.array(root_pose,dtype=float)
    for joint in reversed(chain):
        T=origin_matrix(joint.find('origin'));T[:3,3]*=scale
        pose=pose@T
    return pose
