"""Read active rigid contacts from a single-world MuJoCo Warp solve."""
import numpy as np


def touching_bodies(solver,query_bodies,target_bodies):
    """Return one touch flag per Newton query body, excluding detection-gap pairs.

    This reports contacts included in the Warp constraint solve. Bullet's
    persistent contact-manifold semantics have not been calibrated against it.
    """
    if solver.use_mujoco_cpu:raise ValueError('Expected MuJoCo Warp contacts')
    data=solver.mjw_data
    if data.nefc.numpy().size!=1:raise ValueError('Contact query requires one world')
    count=int(data.nacon.numpy()[0])
    if not 0<=count<=data.naconmax:raise RuntimeError('Invalid contact count')
    pairs=data.contact.geom.numpy()[:count]
    active=np.any(data.contact.efc_address.numpy()[:count]>=0,axis=1)
    mapping=solver.mjc_body_to_newton.numpy()[0]
    targets=set(target_bodies);queries=list(query_bodies);touch=[False]*len(queries)
    for pair in pairs[active]:
        if np.any(pair<0):continue  # Flex contacts are not rigid body contacts.
        a,b=(int(mapping[solver.mj_model.geom_bodyid[g]]) for g in pair)
        for i,query in enumerate(queries):
            touch[i]|=(a==query and b in targets) or (b==query and a in targets)
    return touch
