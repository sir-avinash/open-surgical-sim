"""Pinned Dev single/bimanual matrix command semantics, without hardware drivers."""
import numpy as np


def full_dof_targets(world_poses,actions,orientations,workspaces,world_to_rcm,*,scale=5.,block_gripper=False):
    """Return normalized RCM poses and continuous jaw angles for both arms.

    Orientation matrices are absolute rotations in the source normalized RCM
    tip frame. Translation increments are applied in world coordinates first.
    """
    if not all(len(values)==2 for values in (world_poses,actions,orientations,workspaces,world_to_rcm)):
        raise ValueError('Expected inputs for two arms')
    return _targets(world_poses,actions,orientations,workspaces,world_to_rcm,
                    scale=scale,block_gripper=block_gripper)


def single_full_dof_target(world_pose,action,orientation,workspace,world_to_rcm,*,scale=5.,block_gripper=False):
    """Pinned PsmEnv matrix setter: xyz increments plus continuous jaw at index 3.

    This four-value matrix interface does not reinterpret the task's separate
    five-value yaw/jaw oracle output as a valid matrix command.
    """
    return _targets([world_pose],[action],[orientation],[workspace],[world_to_rcm],
                    scale=scale,block_gripper=block_gripper)[0]


def _targets(world_poses,actions,orientations,workspaces,world_to_rcm,*,scale,block_gripper):
    result=[]
    for pose,action,matrix,workspace,convert in zip(world_poses,actions,orientations,workspaces,world_to_rcm):
        pose=np.asarray(pose,dtype=float).copy();action=np.asarray(action,dtype=float)
        matrix=np.asarray(matrix,dtype=float);workspace=np.asarray(workspace,dtype=float)
        if pose.shape!=(4,4) or action.shape!=(4,) or matrix.shape not in ((3,3),(4,4)) or workspace.shape!=(3,2):
            raise ValueError('Expected pose (4,4), action (4,), rotation (3,3)/(4,4), workspace (3,2)')
        if not all(np.isfinite(x).all() for x in (pose,action,matrix,workspace)):
            raise ValueError('Expected finite command inputs')
        rotation=matrix[:3,:3]
        if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6,rtol=0) or not np.isclose(np.linalg.det(rotation),1.,atol=1e-6,rtol=0):
            raise ValueError('Expected a proper rotation matrix')
        pose[:3,3]=np.clip(pose[:3,3]+action[:3]*.01*scale,
                          workspace[:,0]-[.02,.02,0],workspace[:,1]+[.02,.02,.08])
        target=np.asarray(convert(pose),dtype=float).copy();target[:3,:3]=rotation
        jaw=0. if block_gripper or action[3]<0 else float(action[3])
        result.append((target,jaw))
    return result
