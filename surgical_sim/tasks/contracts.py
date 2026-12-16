"""Engine-independent SurRoL benchmark semantics.

Derived from med-air/SurRoL main (MIT); licence text in licenses/surrol-MIT.txt.
Legacy behavior is deliberate, including StaticTrack's upstream zero misorientation
term. Corrected behavior must use a distinct benchmark/version, not silently drift.
"""
import numpy as np

def goal_distance(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape: raise ValueError('Goal shapes differ')
    return np.linalg.norm(a-b,axis=-1)

def success(achieved,desired,*,scale=5.,threshold=.005,kind='distance'):
    a,b=np.asarray(achieved),np.asarray(desired)
    if a.shape!=b.shape: raise ValueError('Goal shapes differ')
    if kind=='peg':
        result=(goal_distance(a[...,:2],b[...,:2])<.005*scale)&(np.abs(a[...,-1]-b[...,-1])<.004*scale)
    elif kind=='static_track_legacy':
        result=goal_distance(a[...,:2],b[...,:2])<threshold*scale
    elif kind=='distance':
        result=goal_distance(a,b)<threshold*scale
    else: raise ValueError(kind)
    return result.astype(np.float32)

def sparse_reward(achieved,desired,**kwargs):
    return success(achieved,desired,**kwargs)-1.

def active_track_reward(observation,goal):
    obs=np.asarray(observation)
    return 1.-(goal_distance(obs[-3:-1],np.asarray(goal))/2+np.linalg.norm(obs[-1])*.1)

def needle_reach_oracle(observation):
    delta=(np.asarray(observation['desired_goal'])-np.asarray(observation['achieved_goal']))/.01
    if np.linalg.norm(delta)<1.5:delta.fill(0)
    if np.abs(delta).max()>1:delta/=np.abs(delta).max()
    return np.r_[delta*.3,0.,0.]

def psm_action_target(position,angles,action,workspace,locked_angles,*,scale=5.,mode='yaw',block_gripper=False,
                      yaw_degrees=30.,clip_action=True):
    a=np.asarray(action,dtype=float).copy()
    if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected finite action (5,)')
    if clip_action:a=np.clip(a,-1,1)
    limits=np.asarray(workspace)
    pos=np.clip(np.asarray(position)+a[:3]*.01*scale,limits[:,0]-[.02,.02,0],limits[:,1]+[.02,.02,.08])
    wrap=lambda t: (t+np.pi)%(2*np.pi)-np.pi
    if mode=='yaw':rot=np.array([locked_angles[0],locked_angles[1],wrap(angles[2]+a[3]*np.deg2rad(yaw_degrees))])
    elif mode=='pitch':rot=np.array([locked_angles[0],np.clip(wrap(angles[1]+a[3]*np.deg2rad(15)),-np.pi/2,np.pi/2),locked_angles[2]])
    else:raise ValueError(mode)
    jaw=0. if block_gripper or a[4]<0 else np.deg2rad(40)
    return pos,rot,jaw


def dev_psm_action_target(position,angles,action,workspace,locked_angles,*,scale=5.,mode='yaw',block_gripper=False):
    """Dev direct _set_action contract; Gym step clips before calling this."""
    return psm_action_target(position,angles,action,workspace,locked_angles,
        scale=scale,mode=mode,block_gripper=block_gripper,yaw_degrees=20.,clip_action=False)


def dev_rl_psm_action_target(position,angles,action,workspace,locked_angles,*,
                             source_module,scale=5.,mode='yaw',block_gripper=False):
    """One arm of either pinned Dev RL parent's direct action contract.

    psm_env_RL uses 30-degree yaw increments; psm_env_RL_2 uses 20.
    Both leave direct actions unclipped and apply the same workspace margins,
    15-degree pitch increments and 40-degree jaw opening. Public Gym step
    clipping and recording/attachment callbacks belong to the runtime caller.
    """
    yaw={'psm_env_RL':30.,'psm_env_RL_2':20.}
    if source_module not in yaw:raise ValueError('Expected an explicit pinned Dev RL parent module')
    return psm_action_target(position,angles,action,workspace,locked_angles,
        scale=scale,mode=mode,block_gripper=block_gripper,
        yaw_degrees=yaw[source_module],clip_action=False)
