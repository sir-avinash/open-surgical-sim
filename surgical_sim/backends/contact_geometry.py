"""Map bare collision geometry to outward-offset contact surfaces."""

# Basis formulas follow Bullet 3.2.7; see licenses/bullet-zlib.txt.
# Altered Python implementation.
import numpy as np


def bullet_tangent_basis(normal):
    """btPlaneSpace1 basis used by Bullet 3.2.7 multibody contacts."""
    n=np.asarray(normal,float)
    if n.shape!=(3,) or not np.isfinite(n).all() or not np.isclose(np.linalg.norm(n),1.):
        raise ValueError('Expected a finite unit contact normal')
    if abs(n[2])>np.sqrt(.5):
        a=n[1]**2+n[2]**2;k=1/np.sqrt(a)
        p=np.array([0.,-n[2]*k,n[1]*k])
        q=np.array([a*k,-n[0]*p[2],n[0]*p[1]])
    else:
        a=n[0]**2+n[1]**2;k=1/np.sqrt(a)
        p=np.array([-n[1]*k,n[0]*k,0.])
        q=np.array([-n[2]*p[1],n[2]*p[0],a*k])
    return np.array([p,q])


def offset_contact(position,normal,distance,margin_a=0.,margin_b=0.):
    """Return midpoint and separation after outward offsets of both shapes.

The normal points from shape A toward B. Candidate detection margins are a
separate concern; the caller must request enough near-surface contacts.
"""
    point=np.asarray(position,dtype=float);axis=np.asarray(normal,dtype=float)
    values=np.array([distance,margin_a,margin_b],dtype=float)
    if point.shape!=(3,) or axis.shape!=(3,) or not np.isfinite(point).all() or not np.isfinite(axis).all() or not np.isfinite(values).all():
        raise ValueError('Expected finite contact geometry')
    if margin_a<0 or margin_b<0 or not np.isclose(np.linalg.norm(axis),1.,atol=1e-6):
        raise ValueError('Expected nonnegative offsets and a unit normal')
    return point+.5*(margin_a-margin_b)*axis,float(distance-margin_a-margin_b)
