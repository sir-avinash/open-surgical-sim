"""Pinned original single-arm Peg Board contracts (SurRoL Dev, MIT)."""
import numpy as np
from . import peg_board_full as full
from .pick_place_org import workspace,action_target,haptic_action
from .pick_place_full import observation as single_observation

oracle_action=full.oracle_action
is_success=full.is_success
reward=full.reward


def goal(*,variant='original',scale=5.):
    if variant not in ('original','haptic'):raise ValueError('Expected original or haptic')
    return np.array([.55,0,.6861 if variant=='original' else .676])*scale


def layout(*,variant='original',target_index,scale=5.):
    result=full.layout(target_index=target_index,scale=scale)
    delta=goal(variant=variant,scale=scale)-full.goal(scale)
    for row in result['objects']:
        row['source_id']-=1;row['position']=row['position']+delta
    result['fixed_ids']=[3]+[i-1 for i in result['fixed_ids'][1:]]
    for key in ('selected_id','red_id','target_id'):result[key]-=1
    result['rigid_ids']=[i-1 for i in result['rigid_ids']]
    limits=workspace(scale);result['workspace']=limits
    result.pop('eef_positions');result.pop('eef_rotations')
    result['eef_position']=np.array([limits[0,0],limits[1,1],limits[2,1]])
    result['eef_rotation']=np.array([.5,.5,-.5,-.5])
    result['variant']=variant
    return result


def waypoints(position,object_yaw,eef_yaw,target_peg_position,*,variant='original',scale=5.):
    result=full.waypoints(position,object_yaw,eef_yaw,target_peg_position,scale)
    # The other four rows depend only on the selected object. The last two
    # incorporate the variant-specific board origin used as the desired goal.
    place=goal(variant=variant,scale=scale)[:2]+np.asarray(position)[:2]-np.asarray(target_peg_position)[:2]
    for row in result[4:]:row[:2]=place
    return result


def observation(robot,object_position,object_angles,desired):
    # obj_link1 == -1: the waypoint is the same Bullet base COM pose.
    return single_observation(robot,object_position,object_position,object_angles,desired,waypoint_goal=False)


def attachment_height_met(height,goal_height,*,variant='original',scale=5.):
    if variant not in ('original','haptic'):raise ValueError('Expected original or haptic')
    return True if variant=='original' else height>goal_height+.01*scale
