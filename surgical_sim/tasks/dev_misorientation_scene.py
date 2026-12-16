"""Dev MisOrient's 144-cube layout and RNG ordering (SurRoL MIT)."""
import numpy as np

COLORS=np.array([(230,25,75),(60,180,75),(255,225,25),(0,130,200),(245,130,48),
    (145,30,180),(70,240,240),(240,50,230),(210,245,60),(250,190,190),(0,128,128),
    (230,190,255),(170,110,40),(255,250,200),(128,0,0),(170,255,195),(128,128,0),
    (255,215,180),(0,0,128),(128,128,128),(0,0,0),(255,255,255)])


def sample_scene(rng,textures):
    if not textures:raise ValueError('Expected source cube textures')
    joints=rng.uniform([np.deg2rad(-45),np.deg2rad(-22.5),0,np.deg2rad(-45)],
                       [np.deg2rad(45),np.deg2rad(33.2),.24,np.deg2rad(45)])
    cubes=[]
    for x in np.linspace(-.6,.4,9):
        for y in np.linspace(-.8,.8,16):
            color=COLORS[rng.randint(len(COLORS))] if rng.rand()>.6 else np.array([225,225,225])
            texture=textures[rng.randint(len(textures))]
            cubes.append(dict(position=np.array([x,y,.04]),color=color/255.,texture=texture,scale=.4))
    return joints,cubes
