"""Pack scene geometry (once per build) and frame state (per frame) as JSON plus raw binary arrays."""
import json
import struct

import newton
import numpy as np

MAGIC = b'SFR1'


def pack(header, arrays):
    """[magic][u32 json length][json][padding to 4][array bytes...]; json['arrays'] lists dtype/shape/offset."""
    entries, blobs, offset = [], [], 0
    for a in arrays:
        a = np.ascontiguousarray(a)
        entries.append({'dtype': str(a.dtype), 'shape': list(a.shape), 'offset': offset, 'bytes': a.nbytes})
        blobs.append(a.tobytes())
        offset += a.nbytes + (-a.nbytes) % 4
    body = dict(header, arrays=entries)
    text = json.dumps(body, separators=(',', ':')).encode()
    pad = (-len(text)) % 4
    out = bytearray(MAGIC + struct.pack('<I', len(text) + pad) + text + b' ' * pad)
    for blob in blobs:
        out += blob + b'\0' * ((-len(blob)) % 4)
    return bytes(out)


def scene_geometry(model, builder):
    """Visible shapes grouped per body; unique meshes shipped once. Returns (header, arrays) for `pack`."""
    types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
    bodies, flags = model.shape_body.numpy(), model.shape_flags.numpy()
    transforms, colors = model.shape_transform.numpy(), model.shape_color.numpy()
    visible = int(newton.ShapeFlags.VISIBLE)
    geo = {name: int(getattr(newton.GeoType, name)) for name in
           ('BOX', 'SPHERE', 'CAPSULE', 'CYLINDER', 'MESH', 'CONVEX_MESH', 'PLANE')}
    mesh_ids, arrays, shapes = {}, [], []
    for i in range(model.shape_count):
        if not flags[i] & visible or types[i] == geo['PLANE']:
            continue
        t = int(types[i])
        shape = {'body': int(bodies[i]), 'pos': transforms[i][:3].tolist(), 'quat': transforms[i][3:].tolist(),
                 'color': [float(c) for c in colors[i][:3]]}
        if t == geo['BOX']:
            shape.update(type='box', size=(2 * scales[i]).tolist())
        elif t == geo['SPHERE']:
            shape.update(type='sphere', radius=float(scales[i][0]))
        elif t in (geo['CAPSULE'], geo['CYLINDER']):
            shape.update(type='capsule' if t == geo['CAPSULE'] else 'cylinder', radius=float(scales[i][0]), half=float(scales[i][1]))
        elif t in (geo['MESH'], geo['CONVEX_MESH']):
            source = model.shape_source[i]
            key = id(source)
            if key not in mesh_ids:
                mesh_ids[key] = len(mesh_ids)
                arrays.append(np.asarray(source.vertices, np.float32).reshape(-1, 3))
                arrays.append(np.asarray(source.indices, np.uint32).reshape(-1))
            shape.update(type='mesh', mesh=mesh_ids[key], scale=scales[i].tolist())
        else:
            continue
        shapes.append(shape)
    names = [l for l in builder.body_label]
    return {'shapes': shapes, 'bodies': names, 'meshes': len(mesh_ids)}, arrays
