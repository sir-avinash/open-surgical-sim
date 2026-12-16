"""Pinned Dev MatchBoardRL contracts (MIT SurRoL); no scene runtime yet."""
import numpy as np
from .contracts import goal_distance,psm_action_target

OBJECTS=('0','1','2','4','5','6','A','B','C')
CATCH={
    '0':(0,.025,0,0),'1':(0,0,0,0),'2':(0,0,0,-np.pi/6),
    '4':(.02,.015,0,0),'5':(0,0,0,-np.pi/2),'6':(.035,0,0,-np.pi/2),
    'A':(.01,0,0,0),'B':(0,0,0,0),'C':(0,-.025,0,-np.pi/2)}
TARGET={key:(x,y,0) for key,x,y in zip(OBJECTS,
    [-.125,-.125,-.125,0,0,0,.125,.125,.125],[-.125,0,.125,-.125,0,.125,-.125,0,.125])}
TARGET_OFFSET={
    '0':(-.125,-.095,0),'1':(-.125,0,0),'2':(-.115,.125,0),
    '4':(.025,-.110,0),'5':(0,0,0),'6':(.035,.125,0),
    'A':(.125,-.125,0),'B':(.125,0,0),'C':(.125,.100,0)}



def sample_object(rng,*,scale=5.):
    """Sample the source identity and spawn pose using a NumPy RandomState.

    Source randint's exclusive upper bound intentionally leaves candidate 5
    unused. Rejected C placements consume another position draw, not a new
    identity. Offsets are world units; only the board origin is scaled.
    """
    candidates=[[-.15,-.075-.15,.06],[-.15,.075+.15,.06],
        [0,-.075-.15,.06],[0,.075+.15,.06],
        [.15,-.075-.15,.06],[.15,.075+.15,.06]]
    name=str(rng.choice(OBJECTS,1)[0])
    offset=candidates[rng.randint(0,len(candidates)-1)]
    while name=='C' and offset[1]>0:
        offset=candidates[rng.randint(0,len(candidates)-1)]
    return {'object':name,'urdf':'match_board_rl/'+name.lower()+'.urdf',
        'position':np.array([.55,0,.6781])*scale+offset,
        'euler':np.array([1.57,0.,0.]),'scale':.03}


def goal(object_name,*,manipulation=False,scale=5.):
    return np.array([.55,0,.6781])*scale+np.asarray((TARGET_OFFSET if manipulation else TARGET)[object_name])


def action_target(position,angles,action,workspace,locked_angles,*,scale=5.,mode='yaw',block_gripper=False):
    return psm_action_target(position,angles,action,workspace,locked_angles,scale=scale,
        mode=mode,block_gripper=block_gripper,yaw_degrees=30.,clip_action=False)


def observation(robot,object_name,position,point,angles,desired,*,waypoint_goal=True):
    robot=np.asarray(robot,dtype=float)
    position,point,angles,desired=[np.asarray(x,dtype=float) for x in (position,point,angles,desired)]
    if robot.shape!=(7,) or any(x.shape!=(3,) for x in (position,point,angles,desired)):
        raise ValueError('Expected robot (7,) and positions/angles/goal (3,)')
    if not all(np.isfinite(x).all() for x in (robot,position,point,angles,desired)):
        raise ValueError('Expected finite observations')
    return {'observation':np.r_[robot,OBJECTS.index(object_name),position,position-robot[:3],point,angles],
        'achieved_goal':(point if waypoint_goal else position).copy(),'desired_goal':desired.copy()}


def is_success(achieved,desired,threshold=.02):
    return (goal_distance(np.asarray(achieved),np.asarray(desired))<threshold).astype(np.float32)


def reward(achieved,desired,threshold=.02):
    return is_success(achieved,desired,threshold)-1.


def waypoints(object_name,position,yaw,eef_yaw,scale=5.):
    wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
    yaw=yaw if abs(wrap(yaw-eef_yaw))<abs(wrap(yaw+np.pi-eef_yaw)) else wrap(yaw+np.pi)
    catch=CATCH[object_name];x,y,z=np.asarray(position)+np.asarray(catch[:3]);yaw+=catch[3]
    gx,gy,gz=goal(object_name,manipulation=True,scale=scale)
    return [np.array(row) for row in [
        [x,y,z+.0145*scale,yaw,.5],[x,y,z+.0095*scale,yaw,.5],
        [x,y,z+.0095*scale,yaw,-.5],[x,y,gz+.0397*scale,yaw,-.5],
        [gx,gy,gz+.0302*scale,yaw,-.5],[gx,gy,gz+.0302*scale,yaw,.5],
        [gx,gy,gz+.0302*scale,yaw,.5]]]


def oracle_action(obs,pending,scale=5.):
    """Preserve source consumption and its in-place yaw unwrap of observation."""
    action=np.array([0.,0.,0.,0.,-.5])
    for i,point in enumerate(pending):
        if point is None:continue
        delta=(point[:3]-obs['observation'][:3])/.01/scale
        if obs['observation'][5]<-np.pi+.1:obs['observation'][5]+=2*np.pi
        yaw=np.clip(point[3]-obs['observation'][5],-.4,.4)
        if np.abs(delta).max()>1:delta/=np.abs(delta).max()
        delta*=.5
        action=np.r_[delta,yaw,point[4]]
        if np.linalg.norm(delta)*.01/.5<1e-3 and abs(yaw)<1e-2:pending[i]=None
        break
    return action


def attachment_eligible(height,initial_height,*,approximate=False,haptic=False,scale=5.):
    return bool(approximate or haptic or height>initial_height+.008*scale)
