"""Pinned Dev pick_and_place_org contracts, separate from full-DoF variants.

SurRoL MIT source: psm_env_pegboard supplies the actual workspace and yaw
controller. No Newton runtime or hardware connection is implemented here.
"""
import numpy as np
from . import pick_place_full as full
from .contracts import psm_action_target

waypoints=full.waypoints
oracle_action=full.oracle_action
haptic_action=full.haptic_action
observation=full.observation
attachment_height_met=full.attachment_height_met


def workspace(scale=5.):
    # Both task classes' WORKSPACE_LIMITS declaration is unused by this base.
    return (np.array([[.50,.60],[-.07,.07],[.675,.778]])+np.array([0,0,.0102])[:,None])*scale


def layout(rng,*,variant='original',scale=5.):
    if variant not in ('original','haptic'):raise ValueError('Expected original or haptic')
    result=full.layout(rng,variant='full-dof' if variant=='original' else 'haptic',scale=scale)
    # Object positions depend on the unchanged workspace XY midpoint/Z minimum.
    limits=workspace(scale);result['workspace']=limits
    result['eef_position']=np.array([limits[0,0],limits[1,1],limits[2].mean()])
    return result


def sample_goal(rng,scale=5.):
    limits=workspace(scale)
    return np.array([limits[0].mean()+.01*rng.randn()*scale,
        limits[1].mean()+.01*rng.randn()*scale,limits[2,1]-.04*scale])


def action_target(position,angles,action,locked_angles,*,scale=5.,block_gripper=False):
    return psm_action_target(position,angles,action,workspace(scale),locked_angles,
        scale=scale,mode='yaw',yaw_degrees=20.,clip_action=False,block_gripper=block_gripper)
