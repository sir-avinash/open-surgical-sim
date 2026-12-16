"""Optional Newton filter for shapes attached to world through fixed joints.

This is opt-in: scene builders must call it before finalization. Unjointed
bodies and descendants of movable joints remain dynamic regardless of mass.
"""
import newton


def filter_world_fixed_shapes(builder):
    incoming={}
    for j,child in enumerate(builder.joint_child):incoming.setdefault(child,[]).append(j)
    fixed={-1}
    changed=True
    while changed:
        changed=False
        for child,joints in incoming.items():
            if child in fixed or len(joints)!=1:continue
            j=joints[0]
            if builder.joint_type[j]==newton.JointType.FIXED and builder.joint_parent[j] in fixed:
                fixed.add(child);changed=True
    # A shared negative group suppresses fixed-fixed collisions while retaining
    # interactions with the default positive group. Reject custom policies.
    if any(g not in (0,1) for g in builder.shape_collision_group):
        raise ValueError('Fixed-world filtering requires default collision groups 0/1')
    shapes=[]
    for i,body in enumerate(builder.shape_body):
        if body in fixed and builder.shape_collision_group[i]==1:
            builder.shape_collision_group[i]=-1;shapes.append(i)
    return {'bodies':sorted(b for b in fixed if b>=0),'shapes':shapes}
