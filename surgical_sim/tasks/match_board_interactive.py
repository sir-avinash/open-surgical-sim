"""Pinned unregistered Match Board setup/contracts (SurRoL Dev, MIT).

These retain the source's fixed-board observation target. They are separate
from registered MatchBoardRL and do not yet provide a Newton runtime.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from . import pick_place_org as original
from . import pick_place_full as full

VARIANTS=('original','haptic','full-dof','full-haptic')
waypoints=full.waypoints
oracle_action=full.oracle_action
haptic_action=full.haptic_action
observation=full.observation
attachment_height_met=full.attachment_height_met


def workspace(*,variant='original',scale=5.):
    if variant not in VARIANTS:raise ValueError('Unknown Match Board variant')
    return (original if variant in ('original','haptic') else full).workspace(scale)


def sample_goal(rng,*,variant='original',scale=5.):
    limits=workspace(variant=variant,scale=scale)
    return np.array([limits[0].mean()+.01*rng.randn()*scale,
        limits[1].mean()+.01*rng.randn()*scale,limits[2,1]-.04*scale])


def layout(*,variant='original',scale=5.):
    limits=workspace(variant=variant,scale=scale);records=[]
    origin=np.array([.55,0,.6781])*scale
    rotation=Rotation.from_euler('xyz',[1.57,0,0]).as_quat()
    def add(asset,position,quat,scaling,fixed):
        records.append({'source_id':5+len(records),'asset':asset,'position':np.asarray(position),
            'rotation':np.asarray(quat),'scale':scaling,'fixed':fixed,'tracked':True})
    add('tray/tray.urdf',np.array([.55,0,.6751])*scale,[0,0,0,1],scale,True)
    add('match_board/match_board.urdf',origin,rotation,.03,True)
    for i in (0,1,2,4,5,6):
        if i<3:offset=[-.15,-.075*(i%3+1)-.15 if i%3==0 else .075*i+.15,.06]
        else:offset=[0,-.075*(i%3)-.15 if i==4 else .075*(i-4)+.15,.06]
        add(f'match_board/{i}.urdf',origin+offset,rotation,.03,False)
    for i in range(3):
        offset=[.15,-.075*(i%3+1)-.15 if i%3==0 else .075*i+.15,.06]
        add(f'match_board/{chr(i+ord("a"))}.urdf',origin+offset,rotation,.03,False)
    return {'variant':variant,'workspace':limits,'objects':records,'fixed_ids':[3,5,6],
        'rigid_ids':list(range(7,16)),'selected_id':6,'selected_link':1,'waypoint_goal':True,
        'eef_position':np.array([limits[0,0],limits[1,1],limits[2].mean()]),
        'eef_rotation':np.array([.5,.5,-.5,-.5]),
        'ecm_position':np.array([.15,0,.8524]),'ecm_joints':np.array([0,.6,.04,0])}
