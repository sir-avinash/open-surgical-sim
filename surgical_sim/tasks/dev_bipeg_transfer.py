"""Pinned Dev BiPegTransferRL noisy waypoints, subgoals and tuple oracle (MIT)."""
import numpy as np


def waypoints(objects,yaws,peg,goal,noise,scale=5.):
    a,b=np.asarray(objects);peg=np.asarray(peg);goal=np.asarray(goal);noise=np.asarray(noise)
    middle=[np.array([p[0],p[1]-peg[1],p[2]+.043*scale]) for p in (a,b)]
    m1,m2=[p+noise for p in middle];high1=m1+[0,0,.015*scale];high2=m2+[0,0,.015*scale]
    above2=np.r_[b[:2],middle[1][2]];approach2=b+[0,0,.0132*scale]
    lift2=np.r_[b[:2],m2[2]];place=np.r_[goal[:2]+a[:2]-peg[:2],m1[2]]
    intermediate=np.r_[place[:2]*.3+m1[:2]*.7,place[2]]
    pairs=[(high1,.5,above2,.5),(high1,.5,approach2,.5),(high1,.5,approach2,-.5),
        (high1,.5,lift2,-.5),(high1,.5,m2,-.5),(m1,.5,m2,-.5),(m1,-.5,m2,-.5),
        (m1,-.5,m2,.5),(m1,-.5,high2,.5),(intermediate,-.5,high2,.5),
        (place,-.5,high2,.5),(place,.5,high2,.5)]
    rows=[np.r_[p1,yaws[0],j1,p2,yaws[1],j2] for p1,j1,p2,j2 in pairs]
    return rows,[np.r_[high1,lift2],np.r_[high2,intermediate],np.r_[high2,goal]]


def oracle(observation,waypoints,done,scale=5.):
    action=np.zeros(10);index=len(waypoints)-1
    for index,waypoint in enumerate(waypoints):
        if done[index]:continue
        reached=[]
        for arm in range(2):
            a=arm*5;o=arm*7
            delta=(waypoint[a:a+3]-observation[o:o+3])/.01/scale
            yaw=np.clip(waypoint[a+3]-observation[o+5],-1,1)
            if np.abs(delta).max()>1:delta/=np.abs(delta).max()
            delta*=.4;action[a:a+5]=np.r_[delta,yaw,waypoint[a+4]]
            reached.append(np.linalg.norm(delta)*.01/.4<.002 and abs(yaw)<np.deg2rad(2))
        if all(reached):done[index]=True
        break
    return action,index
