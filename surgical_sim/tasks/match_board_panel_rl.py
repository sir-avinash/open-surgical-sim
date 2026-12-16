"""Pinned Dev MatchBoardPanelRL contracts (MIT SurRoL); backend-free.

The source class inherits the single-arm `psm_env_RL.PsmEnv` action, success and
attachment methods. Its base `_meet_contact_constraint_requirement` always
returns False, so this task never creates a stabilization attachment: grasps
are pure jaw friction. It also overwrites its random object draw with `'C'`
after consuming that draw, and its constructor threshold (0.005 * SCALING) is
never replaced by a task-specific value.
"""
import numpy as np
from .contracts import goal_distance,psm_action_target

OBJECTS=('0','1','2','4','5','6','A','B','C')
OBJECT='C'
SCALING=5.
DISTANCE_THRESHOLD=.005
POSE_BOARD=((.55,-.02,.6771),(1.57,0.,1.57))
# Board and object both load with globalScaling = 0.25 * SCALING.
BOARD_SCALE=.25*SCALING
WORKSPACE_LIMITS1=((.48,.60),(-.05,.10),(.676,.715))
WAYPOINT_COUNT=16
# The object spawns above this board link (2 * 6 + 2).
SPAWN_LINK=14


def threshold(scale=SCALING):
    return DISTANCE_THRESHOLD*scale


def sample_layout(rng,spawn_link_position,*,scale=SCALING):
    """Consume the source `_env_setup` draws and return the target cell and object position.

    Draw order: object identity (discarded, then `'C'` is forced), target row,
    target column, x jitter, y jitter. Only the spawn link's world position enters.
    """
    rng.choice(OBJECTS)
    row=int(rng.randint(0,3));col=int(rng.randint(0,3))
    jx=.01*rng.rand();jy=.02*rng.rand()
    x,y,z=np.asarray(spawn_link_position,dtype=float)
    return {'object':OBJECT,'urdf':'match_board_panel_rl/letter_C.urdf','target_row':row,'target_col':col,
        'position':np.array([x+.025*scale+jx,y+.03*scale+jy,z]),'euler':np.zeros(3),'scale':BOARD_SCALE}


def goal(cell_position,handle_position,*,scale=SCALING):
    """Six-value goal: object target cell (raised 2 mm unscaled) and closed handle position."""
    cell=np.array(cell_position,dtype=float);cell[2]+=.002*scale
    return np.concatenate([cell,np.asarray(handle_position,dtype=float)])


def observation(robot,object_position,waypoint_position,waypoint_angles,lid_position,handle_position,desired):
    robot,object_position,waypoint_position,waypoint_angles,lid_position,handle_position=[
        np.asarray(x,dtype=float) for x in (robot,object_position,waypoint_position,waypoint_angles,lid_position,handle_position)]
    desired=np.asarray(desired,dtype=float)
    if robot.shape!=(7,) or desired.shape!=(6,) or any(x.shape!=(3,) for x in
            (object_position,waypoint_position,waypoint_angles,lid_position,handle_position)):
        raise ValueError('Expected robot (7,), goal (6,) and three-value positions/angles')
    if not all(np.isfinite(x).all() for x in (robot,object_position,waypoint_position,waypoint_angles,
            lid_position,handle_position,desired)):
        raise ValueError('Expected finite observations')
    return {'observation':np.concatenate([robot,object_position,object_position-robot[:3],waypoint_position,
            waypoint_angles,lid_position,handle_position,desired]),
        'achieved_goal':np.concatenate([object_position,handle_position]),'desired_goal':desired.copy()}


def is_success(achieved,desired,limit=None):
    limit=threshold() if limit is None else limit
    return (goal_distance(np.asarray(achieved),np.asarray(desired))<limit).astype(np.float32)


def reward(achieved,desired,limit=None):
    return is_success(achieved,desired,limit)-1.


def action_target(position,angles,action,workspace,locked_angles,*,scale=SCALING,block_gripper=False):
    """Inherited RL base `_set_action`: yaw mode, 30 degrees, unclipped (Gym step clips first)."""
    return psm_action_target(position,angles,action,workspace,locked_angles,scale=scale,
        mode='yaw',block_gripper=block_gripper,yaw_degrees=30.,clip_action=False)


def waypoints(pos_handle,pos_obj,obj_yaw,eef_yaw,goal_position,block_size,rng,*,scale=SCALING,noise_std=0.):
    """Sixteen waypoints, four subgoals and the two handle constants.

    `noise_std` is zero in the source, but its three random draws are still
    consumed, so `rng` must be the environment stream.
    """
    wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
    yaw=obj_yaw if abs(wrap(obj_yaw-eef_yaw))<abs(wrap(obj_yaw+np.pi-eef_yaw)) else wrap(obj_yaw+np.pi)
    yaw_handle=0
    noise=np.clip(noise_std*rng.random_sample(3),-noise_std,noise_std)
    h=np.asarray(pos_handle,dtype=float);o=np.asarray(pos_obj,dtype=float);g=np.asarray(goal_position,dtype=float)
    s=scale;b=block_size
    rows=[
        [h[0],h[1]-.001*s,h[2]+.02*s,yaw_handle,-.5],
        [h[0],h[1]-.001*s,h[2]+.01*s,yaw_handle,-.5],
        [h[0],h[1]-.001*s,h[2]+.01*s,yaw_handle,-.5],
        [h[0],h[1]+(2.85+noise[1])*b,h[2]+.01*s,yaw_handle,-.5],
        [h[0],h[1]+(2.85+noise[1])*b,h[2]+.03*s+noise[2],yaw_handle,-.5],
        [o[0],o[1],o[2]+.02*s,yaw,.5],
        [o[0],o[1],o[2],yaw,.5],
        [o[0],o[1],o[2],yaw,-.5],
        [o[0],o[1],o[2]+.03*s+noise[2],yaw,-.5],
        [g[0],g[1],g[2]+.03*s+noise[2],yaw,-.5],
        [g[0],g[1],g[2]+.03*s+noise[2],yaw,.5],
        [h[0],h[1]+3.05*b,h[2]+.03*s,yaw_handle,-.5],
        [h[0],h[1]+3.05*b,h[2]+.01*s,yaw_handle,-.5],
        [h[0],h[1]+3.05*b,h[2]+.01*s,yaw_handle,-.5],
        [h[0],h[1]+.003*s,h[2]+.01*s,yaw_handle,-.5],
        [h[0],h[1]+.003*s,h[2]+.02*s,yaw_handle,-.5]]
    subgoals=[
        [h[0],h[1]+(2.85+noise[1])*b,h[2]+.03*s+noise[2],o[0],o[1],o[2],h[0],h[1]+(3+noise[1])*b,h[2]],
        [o[0],o[1],o[2]+.03*s+noise[2],o[0],o[1],o[2]+.02*s+noise[2],h[0],h[1]+(3+noise[1])*b,h[2]],
        [g[0],g[1],g[2]+.03*s+noise[2],g[0],g[1],g[2],h[0],h[1]+(3+noise[1])*b,h[2]],
        [h[0],h[1]+.003*s,h[2]+.02*s,g[0],g[1],g[2],h[0],h[1],h[2]]]
    return {'waypoints':[np.array(r,dtype=float) for r in rows],'subgoals':[np.array(r,dtype=float) for r in subgoals],
        'pos_handle_target':h[1]+3*b,'pull_noise':noise_std*b}


def oracle_action(obs,points,done,*,scale=SCALING):
    """Return `(action, index)`; once every waypoint is done the source keeps the last index."""
    action=np.zeros(5);index=len(points)-1
    for i,point in enumerate(points):
        index=i
        if done[i]:continue
        delta=(point[:3]-obs['observation'][:3])/.01/scale
        yaw=np.clip(point[3]-obs['observation'][5],-.4,.4)
        if np.abs(delta).max()>1:delta/=np.abs(delta).max()
        delta*=.85
        action=np.array([delta[0],delta[1],delta[2],yaw,point[4]])
        if np.linalg.norm(delta)*.01/.85<2e-3 and np.abs(yaw)<np.deg2rad(5.):done[i]=True
        break
    return action,index
