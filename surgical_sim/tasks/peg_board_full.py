"""Pinned unregistered BiPegBoardFullDof setup and task contracts (SurRoL MIT).

Separate from the registered three-ring RL task. Matrix control uses the
already-ported bimanual full-DoF contract; the source oracle is only five values.
"""
import numpy as np
from .contracts import success
from .peg_board_bimanual_rl import observation

BASES=((.05,.25,.8224,-110),(.05,-.26,.8524,-70))
WORKSPACES=np.array([[[.47,.66],[0,.10],[.606,.785]],[[.47,.66],[-.15,0],[.606,.785]]])


def workspace(scale=5.):return (WORKSPACES+np.array([0,0,.0102])[None,:,None])*scale

def goal(scale=5.):return np.array([.52,0,.6861])*scale


def layout(*,target_index,scale=5.):
    """target_index is the source class-level rand_id (3 or 4), not a reset RNG.

    Source IDs assume the plane, PSM/table/marker, second PSM and ECM have been
    loaded in that order. Nonregistered fixed pieces still participate in physics.
    """
    if target_index not in (3,4):raise ValueError('Expected source rand_id 3 or 4')
    origin=goal(scale);size=.15;records=[];fixed_ids=[3];rings=[]
    def add(asset,position,fixed,texture=None,tracked=False,red=False):
        source_id=6+len(records)
        records.append({'source_id':source_id,'asset':asset,'position':np.asarray(position,dtype=float),
            'rotation':np.array([0.,0.,0.,1.]),'scale':size,'fixed':fixed,'tracked':tracked,
            'texture':texture,'rgba':(1.,69/255,58/255,1.) if red else None})
        if fixed and tracked:fixed_ids.append(source_id)
        if not fixed:rings.append(source_id)
        return source_id
    add('pegboard/horizontal_pegboard.urdf',origin,True,'texture/wood.jpg',True)
    add('pegboard/vertical_pegboard.urdf',origin,True,'texture/wood.jpg',True)
    for i in range(2):
        for j in range(6):
            pos=origin+np.array([0,j*.75*size,-i*1.6*size])
            add('pegboard/upper_nut.urdf',pos,True,'texture/metal2.jpg')
            add('pegboard/upper_peg.urdf',pos,True,'texture/metal2.jpg')
            add('ring/newring.urdf',pos,False,tracked=True,red=(i==0 and j==3))
    for i in range(2):
        pos=origin+np.array([0,i*2.8*size,0])
        add('pegboard/lower_nut.urdf',pos,True,'texture/metal2.jpg')
        add('pegboard/lower_peg.urdf',pos,True,'texture/metal2.jpg',True)
        border=origin+np.array([0,i*4.8443*size,0])
        add('pegboard/hor_border.urdf',border,True,'texture/metal.jpg')
        add('pegboard/ver_border.urdf',border,True,'texture/metal.jpg')
    limits=workspace(scale)
    return {'objects':records,'fixed_ids':fixed_ids,'rigid_ids':rings,'selected_id':rings[0],
        'red_id':rings[3],'target_id':fixed_ids[target_index],'target_index':target_index,
        'workspace':limits,'eef_positions':np.array([[w[0,0],w[1].mean(),w[2,1]] for w in limits]),
        'eef_rotations':(np.array([0.,0.,-1.,0.]),np.array([.5,0,0,-.5])),
        'ecm_position':np.array([.15,0,.8524]),'ecm_joints':np.array([0,.8,.04,0])}


def waypoints(position,object_yaw,eef_yaw,target_peg_position,scale=5.):
    wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
    yaw=object_yaw if abs(wrap(object_yaw-eef_yaw))<abs(wrap(object_yaw+np.pi-eef_yaw)) else wrap(object_yaw+np.pi)
    x,y,z=position;desired=goal(scale);peg=np.asarray(target_peg_position)
    high=z+.045*scale;low=z+(.003+.0102)*scale
    place=desired[:2]+np.asarray(position)[:2]-peg[:2]
    return [np.array([x,y,high,yaw,.5]),np.array([x,y,low,yaw,.5]),
        np.array([x,y,low,yaw,-.5]),np.array([x,y,high,yaw,-.5]),
        np.array([place[0],place[1],high,yaw,-.5]),np.array([place[0],place[1],high,yaw,.5])]


def oracle_action(obs,pending,scale=5.):
    action=np.zeros(5)
    for index,point in enumerate(pending):
        if point is None:continue
        delta=(point[:3]-obs['observation'][:3])/.01/scale
        yaw=(point[3]-obs['observation'][5]).clip(-.4,.4)
        if np.abs(delta).max()>1:delta/=np.abs(delta).max()
        delta*=.7;action=np.r_[delta,yaw,point[4]]
        if np.linalg.norm(delta)*.01/.7<.002 and abs(yaw)<np.deg2rad(2.):pending[index]=None
        break
    return action


def is_success(achieved,desired,scale=5.):return success(achieved,desired,scale=scale,kind='peg')
def reward(achieved,desired,scale=5.):return is_success(achieved,desired,scale)-1.
