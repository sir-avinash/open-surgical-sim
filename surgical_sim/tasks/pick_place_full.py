"""Unregistered Dev PickAndPlaceFullDof/Haptic task contracts.

Adapted from SurRoL Dev cb797f3, MIT. These are setup and input contracts,
not a registered Newton environment or an operational haptic driver.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .haptic import needle_rings_haptic_action


def workspace(scale=5.):
    # Both classes inherit WORKSPACE_LIMITS1. Haptic's WORKSPACE_LIMITS lower
    # bound .685 is unused by its base constructor and _env_setup.
    return (np.array([[.50,.60],[-.05,.05],[.675,.745]])+np.array([0,0,.0102])[:,None])*scale


def layout(rng, *, variant='full-dof', scale=5.):
    if variant not in ('full-dof','haptic'):raise ValueError('Expected full-dof or haptic')
    limits=workspace(scale);records=[]
    def add(asset,position,angles,scaling,fixed,tracked,green=False):
        records.append({'asset':asset,'position':np.asarray(position,dtype=float),
            'rotation':Rotation.from_euler('xyz',angles).as_quat(),'scale':scaling,
            'fixed':fixed,'tracked':tracked,'green':green,
            'specular':(80,80,80) if not fixed or green else None})
    add('tray/tray.urdf',np.array([.55,0,.6751])*scale,[0,0,0],scale,True,True)
    add('pot/pot.urdf',np.array([.55,-.025,.6781])*scale,[1.57,0,0],1.,True,True)
    add('pot/pot.urdf',np.array([.55,.03,.6781])*scale,[1.57,0,0],1.,True,True,True)
    yaw=(rng.rand()-.5)*np.pi
    add('CH4/CH4_waypoints.urdf',[limits[0].mean()+(rng.rand()-.5)*.1,
        limits[1].mean()+(rng.rand()-.5)*.1,limits[2,0]+.01],[0,0,yaw],scale,False,True)
    for i in range(1,6):
        pos=[limits[0].mean()-i/3*(.25 if i<=2 else .1),
             limits[1].mean()+i/3*(-.15 if i<=2 else .15),limits[2,0]+.05]
        add('CH4/CH4_waypoints.urdf' if variant=='full-dof' else 'CH4/CH4.urdf',
            pos,[0,0,yaw],scale,False,variant=='full-dof',i>2)
    return {'workspace':limits,'objects':records,
            'eef_position':np.array([limits[0,0],limits[1,1],limits[2].mean()]),
            'eef_rotation':np.array([.5,.5,-.5,-.5]),
            'ecm_position':np.array([.15,0,.8524]),'ecm_joints':np.array([0,.6,.04,0])}


def sample_goal(rng,scale=5.):
    limits=workspace(scale)
    return np.array([limits[0].mean()+.01*rng.randn()*scale,
        limits[1].mean()+.01*rng.randn()*scale,limits[2,1]-.04*scale])


def waypoints(position,object_yaw,eef_yaw,goal,scale=5.):
    wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
    yaw=object_yaw if abs(wrap(object_yaw-eef_yaw))<abs(wrap(object_yaw+np.pi-eef_yaw)) else wrap(object_yaw+np.pi)
    x,y,z=position
    return [np.array([x,y,z+(-.0007+.0102+.005)*scale,yaw,.5]),
            np.array([x,y,z+(-.0007+.0102)*scale,yaw,.5]),
            np.array([x,y,z+(-.0007+.0102)*scale,yaw,-.5]),
            np.array([goal[0],goal[1],goal[2]+.0102*scale,yaw,-.5])]


def oracle_action(observation,pending,scale=5.):
    action=np.zeros(5);action[4]=-.5
    for index,point in enumerate(pending):
        if point is None:continue
        delta=(point[:3]-observation['observation'][:3])/.01/scale
        yaw=(point[3]-observation['observation'][5]).clip(-.4,.4)
        if np.abs(delta).max()>1:delta/=np.abs(delta).max()
        delta*=.4
        action=np.r_[delta,yaw,point[4]]
        if np.linalg.norm(delta)*.01/.4<1e-4 and np.abs(yaw)<1e-2:pending[index]=None
        break
    return action


def haptic_action(sample):
    # Both pinned methods use the same right-hand float32 mapping.
    return needle_rings_haptic_action(sample,np.zeros(5))[:5]


def observation(robot,object_position,waypoint_position,waypoint_angles,goal,*,waypoint_goal=True):
    robot=np.asarray(robot);obj=np.asarray(object_position);point=np.asarray(waypoint_position)
    return {'observation':np.concatenate([robot,obj,obj-robot[:3],point,waypoint_angles]),
            'achieved_goal':(point if waypoint_goal else obj).copy(),'desired_goal':np.asarray(goal).copy()}


def attachment_height_met(height,initial_height,*,haptic=True,approximate=False,scale=5.):
    return True if haptic or approximate else height>initial_height+.005*scale
