"""Original Dev NeedleRings control contracts, without simulator or hardware imports.

Altered implementation of the MIT-licensed pinned SurRoL task. The source
uses pitch errors in this oracle although its inherited action mode is yaw.
This module preserves that behavior; it does not register a task runtime.
"""
import numpy as np


def oracle_action(observation, waypoints, *, scale=5.):
    """Return a ten-coordinate action and consume completed waypoints in place.

    Preserve the source's normalized pitch completion check (<2), translation
    check, and default jaw values after all waypoints are consumed.
    """
    obs=np.asarray(observation['observation'],dtype=float)
    if obs.ndim!=1 or len(obs)<14 or not np.isfinite(obs).all():
        raise ValueError('Expected a finite bimanual observation')
    action=np.zeros(10);action[4],action[9]=.8,-.8
    for index,waypoint in enumerate(waypoints):
        if waypoint is None:continue
        waypoint=np.asarray(waypoint,dtype=float)
        if waypoint.shape!=(10,) or not np.isfinite(waypoint).all():
            raise ValueError('Expected finite ten-coordinate waypoints')
        first=(waypoint[:3]-obs[:3])/.01/scale
        second=(waypoint[5:8]-obs[7:10])/.01/scale
        pitch1=np.clip((waypoint[3]-obs[4])/np.deg2rad(15),-1,1)
        pitch2=np.clip((waypoint[8]-obs[11])/np.deg2rad(15),-1,1)
        if np.abs(first).max()>1:first/=np.abs(first).max()
        if np.abs(second).max()>1:second/=np.abs(second).max()
        first*=.5;second*=.5
        action=np.r_[first,pitch1,waypoint[4],second,pitch2,waypoint[9]]
        if np.linalg.norm(first)*.01/.5<1e-4 and abs(pitch1)<2 and np.linalg.norm(second)*.01/.5<1e-4 and abs(pitch2)<2:
            waypoints[index]=None
        break
    return action


def waypoints(needle_link2, needle_link1, goal, tip_to_eef, *, scale=5.):
    """Build the six source handoff waypoints using each arm's tip transform.

    tip_to_eef contains two callables accepting (position, xyzw quaternion)
    and returning the transformed pose. The source uses link2's X/Z and half
    the endpoint distance for Y; it does not centre Y on the needle position.
    """
    from scipy.spatial.transform import Rotation
    first=np.asarray(needle_link2,dtype=float);second=np.asarray(needle_link1,dtype=float)
    goal=np.asarray(goal,dtype=float)
    if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (first,second,goal)):
        raise ValueError('Expected finite endpoint and goal positions')
    half=np.linalg.norm(first-second)/2
    orientations=[Rotation.from_euler('xyz',[90,-30,90],degrees=True).as_quat(),
                  Rotation.from_euler('xyz',[90,-150,90],degrees=True).as_quat()]
    def convert(arm,point):return np.asarray(tip_to_eef[arm]((point,orientations[arm]))[0])
    def row(a,b,jaw1,jaw2):return np.r_[a,np.deg2rad(-30),jaw1,b,np.deg2rad(-30),jaw2]
    a=convert(0,(first[0]+.002*scale,half,first[2]))
    b=convert(1,(first[0]-.002*scale,-half,first[2]))
    result=[row(a,b,-.8,.8)]
    a=convert(0,(first[0],half,first[2]))
    b=convert(1,(first[0]+.002*scale,-half,first[2]))
    result.extend([row(a,b,-.8,.8),row(a,b,-.8,-.8),row(a,b,.8,-.8)])
    a=convert(0,(first[0]-.005*scale,half+.01*scale,first[2]))
    b=convert(1,(first[0]+.005*scale,-half,first[2]))
    result.append(row(a,b,.8,-.8))
    result.append(row(a,convert(1,goal),.8,-.8))
    return result


def action_targets(positions,angles,action,workspaces,locked_angles,*,scale=5.,block_gripper=False):
    """Original inherited yaw controls, intentionally distinct from pitch oracle."""
    from .contracts import dev_psm_action_target
    action=np.asarray(action,dtype=float)
    if action.shape!=(10,) or not np.isfinite(action).all():
        raise ValueError('Expected finite action (10,)')
    return [dev_psm_action_target(positions[i],angles[i],action[5*i:5*i+5],
                workspaces[i],locked_angles[i],scale=scale,mode='yaw',block_gripper=block_gripper)
            for i in range(2)]
