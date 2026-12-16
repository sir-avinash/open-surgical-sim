"""Dev cb797f3 PickAndPlaceRL semantics; scene/contact runtime is not implemented.

Source: med-air/SurRoL, MIT (licenses/surrol-MIT.txt). This task overrides
its RL_2 base's yaw increment and observes two independently placed objects.
"""
import numpy as np
from .contracts import psm_action_target,goal_distance


def action_target(position,angles,action,workspace,locked_angles,*,scale=5.,mode='yaw',block_gripper=False):
    # Direct source setter does not clip; Gym step clips before dispatch.
    return psm_action_target(position,angles,action,workspace,locked_angles,scale=scale,
        mode=mode,block_gripper=block_gripper,yaw_degrees=30.,clip_action=False)


def observation(robot_state,object_positions,waypoint_positions,waypoint_angles,goal,*,waypoint_goal=True):
    robot=np.asarray(robot_state,dtype=float)
    objects=np.asarray(object_positions,dtype=float)
    points=np.asarray(waypoint_positions,dtype=float)
    angles=np.asarray(waypoint_angles,dtype=float)
    desired=np.asarray(goal,dtype=float)
    if robot.shape!=(7,) or objects.shape!=(2,3) or points.shape!=(2,3) or angles.shape!=(2,3) or desired.shape!=(6,):
        raise ValueError('Expected robot (7,), objects/waypoints/angles (2,3), and goal (6,)')
    if not all(np.isfinite(a).all() for a in (robot,objects,points,angles,desired)):
        raise ValueError('Expected finite observation inputs')
    return {'observation':np.concatenate([robot,objects.ravel(),(objects-robot[:3]).ravel(),points.ravel(),angles.ravel()]),
            'achieved_goal':(points if waypoint_goal else objects).ravel().copy(),'desired_goal':desired.copy()}


def fixed_goal(scale=5.):
    return np.array([.55,-.025,.6781,.55,.03,.6781])*scale


def is_success(achieved,desired,threshold=.053):
    a,b=np.asarray(achieved),np.asarray(desired)
    if a.shape!=b.shape or not a.shape or a.shape[-1]!=6:raise ValueError('Expected matching goals (...,6)')
    return ((goal_distance(a[...,:3],b[...,:3])<threshold)&
            (goal_distance(a[...,3:],b[...,3:])<threshold)).astype(np.float32)


def reward(achieved,desired,threshold=.053):
    return is_success(achieved,desired,threshold)-1.


def waypoints(positions,yaws,eef_yaw,goal,scale=5.):
    positions=np.asarray(positions);yaws=np.asarray(yaws);goal=np.asarray(goal).reshape(2,3)
    if positions.shape!=(2,3) or yaws.shape!=(2,):raise ValueError('Expected two waypoint positions and yaws')
    wrap=lambda t:(t+np.pi)%(2*np.pi)-np.pi
    result=[]
    for position,yaw,target in zip(positions,yaws,goal):
        yaw=yaw if abs(wrap(yaw-eef_yaw))<abs(wrap(yaw+np.pi-eef_yaw)) else wrap(yaw+np.pi)
        x,y,z=position
        result.extend([np.array([x,y,z+.0145*scale,yaw,.5]),
            np.array([x,y,z+.0055*scale,yaw,.5]),np.array([x,y,z+.0055*scale,yaw,-.5]),
            np.array([target[0],target[1],target[2]+.0502*scale,yaw,-.5]),
            np.array([target[0],target[1],target[2]+.0502*scale,yaw,.5])])
    return result


def oracle_action(obs,pending,scale=5.):
    """Return action and consume a reached waypoint in the supplied list."""
    action=np.array([0.,0.,0.,0.,.5])
    for i,point in enumerate(pending):
        if point is None:continue
        delta=(point[:3]-obs['observation'][:3])/.01/scale
        yaw=np.clip(point[3]-obs['observation'][5],-.4,.4)
        if np.abs(delta).max()>1:delta/=np.abs(delta).max()
        delta*=.45
        action=np.r_[delta,yaw,point[4]]
        # Lift/transport waypoints 3 and 8 ignore yaw completion in the source.
        if np.linalg.norm(delta)*.01/.45<1e-4 and (abs(yaw)<1e-2 or i in (3,8)):
            pending[i]=None
        break
    return action
