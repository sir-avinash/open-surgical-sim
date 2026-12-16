"""Collision inputs for the pinned Dev NeedlePick soft-body example.

This is a coupling component, not a registered surgical task. Upstream queries
needle and jaw COM frames, deliberately ignoring jaw collision-origin offsets.
"""
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np

from surgical_sim.assets import ROOT, asset_path
from .collision import MovingCollisionField, NewtonCollider, newton_colliders


def checked_dev_asset(relative):
    path = asset_path(relative, 'dev')
    manifest = json.loads((ROOT/'assets/surrol-dev-assets.json').read_text())
    row = next((r for r in manifest if r['path'] == 'assets/'+relative), None)
    if row is None or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'Pinned Dev asset hash mismatch: {relative}')
    return path


class DevNeedleCollision:
    """Source needle SDF and two jaw boxes for a scale-five Newton scene.

    The caller supplies the source needle and gripper body indices. Newton body
    frames must retain source link orientation (or the COM-rebased root used by
    this repository). The pinned source inertial rotations are all identity.
    This component neither creates the rigid scene nor defines its controller.
    """
    def __init__(self, mpm, model, needle_body, jaw_bodies, *, base, robot_scale=5.):
        if robot_scale != 5.:
            raise ValueError('The pinned needle SDF is calibrated for source robot scale 5')
        bodies = (needle_body, *tuple(jaw_bodies))
        if len(bodies) != 3 or len(set(bodies)) != 3:
            raise ValueError('Expected one needle and two distinct jaw bodies')
        coms = model.body_com.numpy()
        if any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(coms) for i in bodies):
            raise ValueError('Collider body index out of range')
        psm = ET.parse(checked_dev_asset('psm/psm.urdf')).getroot()
        needle = ET.parse(checked_dev_asset('needle/needle_40mm_RL.urdf')).getroot()
        links = [needle.find("link[@name='baseLink']")]+[
            psm.find(f"link[@name='psm_tool_gripper{i}_link']") for i in (1,2)]
        for link in links:
            origin = link.find('inertial/origin')
            if origin is not None and np.any(np.fromstring(origin.get('rpy','0 0 0'), sep=' ')):
                raise ValueError('This source binding requires identity inertial rotations')
        dimensions = [None]+[tuple(np.fromstring(link.find('collision/geometry/box').get('size'), sep=' ')*robot_scale)
                                  for link in links[1:]]
        self.bindings = tuple(NewtonCollider(body, dims, tuple(coms[body])) for body,dims in zip(bodies,dimensions))
        samples = np.load(checked_dev_asset('needle/needle_sdf256.npy'), allow_pickle=False)
        if samples.shape != (256,256,256):
            raise ValueError('Expected source 256-cubed needle SDF')
        self.field = MovingCollisionField(mpm, sampled_sdf=samples, base=base, scale=1.)
        self.model = model
        self.mpm = mpm

    def update(self, state):
        self.field.update(newton_colliders(self.model, state, self.bindings, base=self.field.base))

    def step(self, state, *, substeps=25, threshold=.05):
        """Freeze source rigid snapshot for a tissue frame; rigid stepping is external."""
        if not np.isfinite(threshold) or not 0 < threshold <= .05:
            raise ValueError('Source collision tag band requires 0 < threshold <= .05')
        self.update(state)
        self.mpm.step(substeps=substeps, threshold=threshold)
