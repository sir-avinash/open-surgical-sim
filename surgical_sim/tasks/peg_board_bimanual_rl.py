"""Dev cb797f3 BiPegBoardRL contracts; no task runtime or contact parity claim.

Altered implementation of SurRoL's MIT-licensed task (see licenses/surrol-MIT.txt).
Preserves mixed pitch/yaw controls, positive-only noise and tuple oracle result.
"""
import numpy as np
from .contracts import psm_action_target,goal_distance


def action_targets(positions,angles,action,workspaces,locked_angles,*,scale=5.,block_gripper=False):
    action=np.asarray(action,dtype=float)
    if action.shape!=(10,) or not np.isfinite(action).all():raise ValueError('Expected finite action (10,)')
    return [psm_action_target(positions[i],angles[i],action[i*5:i*5+5],workspaces[i],locked_angles[i],
        scale=scale,mode='pitch' if i==0 else 'yaw',yaw_degrees=30.,clip_action=False,block_gripper=block_gripper)
        for i in range(2)]


def sample_layout(rng,loaded_ring_ids):
    """Preserve both RNG shuffles and the source's subsequent ID overwrite."""
    ids=np.asarray(loaded_ring_ids).copy()
    if ids.shape!=(3,):raise ValueError('Expected three source ring IDs')
    pegs=np.arange(14);rng.shuffle(pegs[2:5]);rng.shuffle(ids)
    return {'pegs':pegs,'spawn_pegs':pegs[2:5].copy(),'rings':[8,7,9]}


def goal(peg_position,scale=5.):
    return np.asarray(peg_position,dtype=float)-[0,0,.01*scale]


def observation(robot_state,object_position,waypoint_positions,waypoint_angles,desired,*,waypoint_goal=False):
    robot=np.asarray(robot_state);obj=np.asarray(object_position);points=np.asarray(waypoint_positions);angles=np.asarray(waypoint_angles);desired=np.asarray(desired)
    if robot.shape!=(14,) or obj.shape!=(3,) or points.shape!=(2,3) or angles.shape!=(2,3) or desired.shape!=(3,):
        raise ValueError('Expected robot (14,), object/goal (3,), and two waypoint poses')
    if not all(np.isfinite(a).all() for a in (robot,obj,points,angles,desired)):raise ValueError('Expected finite observation inputs')
    return {'observation':np.r_[robot,obj,obj-robot[:3],obj-robot[7:10],points[0],angles[0],points[1],angles[1]],
        'achieved_goal':(points[0] if waypoint_goal else obj).copy(),'desired_goal':desired.copy()}


def is_success(achieved,desired,threshold=.025):
    return (goal_distance(achieved,desired)<threshold).astype(np.float32)


def reward(achieved,desired,threshold=.025):return is_success(achieved,desired,threshold)-1.


def waypoints(positions,waypoint_yaws,eef_yaws,peg_positions,target,rng,scale=5.):
    p1,p2=np.asarray(positions,dtype=float);pegs=np.asarray(peg_positions);target=np.asarray(target)
    wrap=lambda t:(t+np.pi)%(2*np.pi)-np.pi
    yaw=waypoint_yaws[1];eef=eef_yaws[1]
    yaw=yaw if abs(wrap(yaw-eef))<abs(wrap(yaw+np.pi-eef)) else wrap(yaw+np.pi)
    middle_y=(pegs[0,1]+pegs[1,1])/2
    m1=np.array([p1[0]+.15,middle_y+.009*scale,p1[2]])
    m2=np.array([p2[0]+.15,middle_y-.009*scale,p2[2]+.0025*scale])
    noise=np.clip(.04*rng.random(3),-.04,.04)
    n1=m1+noise;n2=m2+noise
    def row(a,b,grip1=.5,grip2=-.5,pitch=0.):return np.r_[a,pitch,grip1,b,yaw,grip2]
    high2=np.array([p2[0],p2[1],m2[2]])
    front2=np.array([n2[0],p2[1],m2[2]])
    lifted1=n1+[0,.02*scale,0]
    above=target+[0,.017*scale,.03*scale];place=target+[0,.017*scale,.02*scale]
    result=[row(n1,high2,grip2=.5),row(n1,p2,grip2=.5),row(n1,p2),row(n1,high2),row(n1,front2),
        row(n1,n2),row(n1,n2,grip1=-.5),row(n1,n2,grip1=-.5,grip2=.5),
        row(lifted1,n2,grip1=-.5,grip2=.5),row(above,n2,grip1=-.5,grip2=.5,pitch=np.pi/2.1),
        row(place,n2,grip1=-.5,grip2=.5,pitch=np.pi/2.1),row(place,n2,grip2=.5,pitch=np.pi/2.1)]
    return result,[np.r_[n1,front2],np.r_[n2,lifted1],np.r_[n2,target]]


def oracle_action(obs,pending,done,scale=5.):
    """Return (action,index); consume completion flags, retaining waypoint arrays."""
    if len(pending)==0 or len(pending)!=len(done):raise ValueError('Expected nonempty matching waypoint/flag lists')
    action=np.zeros(10)
    for i,point in enumerate(pending):
        if done[i]:continue
        first=(point[:3]-obs['observation'][:3])/.01/scale
        second=(point[5:8]-obs['observation'][7:10])/.01/scale
        pitch=np.clip(point[3]-obs['observation'][4],-1,1)
        yaw=np.clip(point[8]-obs['observation'][12],-1,1)
        if np.abs(first).max()>1:first/=np.abs(first).max()
        if np.abs(second).max()>1:second/=np.abs(second).max()
        first*=.4;second*=.4
        action=np.r_[first,pitch,point[4],second,yaw,point[9]]
        if np.linalg.norm(first)*.01/.4<.002 and abs(pitch)<np.deg2rad(2) and np.linalg.norm(second)*.01/.4<.002 and abs(yaw)<np.deg2rad(2):done[i]=True
        break
    return action,i


def attachment_height_met(object_height,target_height,scale=5.):
    return object_height>target_height+.01*scale
