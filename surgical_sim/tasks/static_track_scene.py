"""Original SurRoL StaticTrack cube sampling, including failed-placement behavior."""
import numpy as np

COLORS=np.array([(230,25,75),(60,180,75),(255,225,25),(0,130,200),(245,130,48),
                (145,30,180),(70,240,240),(240,50,230),(210,245,60),(250,190,190)])/255.


def sample_cubes(rng):
    initial=rng.uniform(np.deg2rad([0,0,-90]),np.deg2rad([0,0,90]))
    accepted=[];result=[]
    for i in range(19):
        rotation=rng.uniform([0,0,-3.14],[0,0,3.14])
        success=False
        for _ in range(100):
            position=np.array([rng.uniform(-.5,.5),rng.uniform(-.4,.4),rng.uniform(.05,.05)])
            if all(np.linalg.norm(position-other)>=.15 for other in accepted):
                success=True;accepted.append(position);break
        if not success:
            position=np.array([0,0,.05]);rotation=initial if i==0 else np.zeros(3)
        result.append({'position':position,'rotation':rotation,'accepted':success,
                       'color':COLORS[0 if i==0 else 1+(i-1)//2]})
    return result
