"""Numerical reproduction of the pinned SurRoL/Bullet arm IK convention.

Independent NumPy implementation of Bullet 3.2.7's damped normal equations
(Jacobian::CalcDeltaThetasDLS2), 45-degree update cap and position-only stopping
condition. SurRoL scales and wraps the returned coordinates before commanding
motors. No Bullet runtime dependency. This solver does not enforce joint limits. Position-only mode omits angular
rows, as used by the source ECM.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def psm_source_ik(kinematics, link, target, active, initial, *, iterations=200, threshold=1e-9, position_only=False):
    target = np.asarray(target, dtype=float)
    q = np.asarray(initial, dtype=float).copy()
    if target.shape != (4,4) or q.shape != (len(active),) or not np.isfinite(target).all() or not np.isfinite(q).all():
        raise ValueError('Expected a finite target transform and active joint vector')
    if iterations < 1 or threshold < 0:
        raise ValueError('Expected positive iterations and nonnegative threshold')
    specs = {j['name']: j for j in kinematics.joints}
    by_child = {j['child']: j for j in kinematics.joints}
    ancestors = set(); child = link
    while child in by_child:
        joint = by_child[child]; ancestors.add(joint['name']); child = joint['parent']
    if len(set(active)) != len(active) or not set(active) <= ancestors:
        raise ValueError('Active joints must be distinct ancestors of the target link')
    if any(specs[n]['kind'] not in ('revolute','continuous','prismatic') for n in active):
        raise ValueError('Only scalar movable joints are supported')
    error = np.inf
    count = 0
    for _ in range(iterations):
        # Bullet tests the previous iteration's position residual, then performs
        # one final update even when the current FK meets the threshold.
        if error <= threshold:
            break
        fk = kinematics.forward(dict(zip(active,q))); pose = fk[link]
        translation = target[:3,3] - pose[:3,3]
        error = np.linalg.norm(translation)
        angular = Rotation.from_matrix(target[:3,:3] @ pose[:3,:3].T).as_rotvec()
        jacobian = np.zeros((6,len(active)))
        for column, name in enumerate(active):
            spec = specs[name]; origin = fk[spec['parent']] @ spec['origin']
            axis = origin[:3,:3] @ spec['axis']
            if spec['kind'] == 'prismatic':
                jacobian[:3,column] = axis
            else:
                jacobian[:3,column] = np.cross(axis, pose[:3,3]-origin[:3,3])
                jacobian[3:,column] = axis
        residual = translation if position_only else np.r_[translation,angular]
        if position_only:jacobian=jacobian[:3]
        update = np.linalg.solve(jacobian.T @ jacobian + np.eye(len(active))*.5,
                                 jacobian.T @ residual)
        largest = np.abs(update).max()
        if largest > np.pi/4:
            update *= (np.pi/4)/largest
        q += update; count += 1
    # This includes the source's unusual wrapping of the prismatic coordinate
    # in unscaled metres. Physical constraints still belong to the simulator.
    for i,name in enumerate(active):
        scale = kinematics.scale if specs[name]['kind'] == 'prismatic' else 1.
        q[i] = ((q[i]/scale + np.pi) % (2*np.pi) - np.pi)*scale
    if not np.isfinite(q).all():
        raise FloatingPointError('Nonfinite source IK candidate')
    pose = kinematics.forward(dict(zip(active,q)))[link]
    return {'positions':dict(zip(active,q)), 'iterations':count,
            'position_error':float(np.linalg.norm(pose[:3,3]-target[:3,3])),
            'rotation_error':float(Rotation.from_matrix(target[:3,:3].T @ pose[:3,:3]).magnitude())}


# The same source Arm solver is used by the ECM with no orientation target.
source_arm_ik = psm_source_ik
