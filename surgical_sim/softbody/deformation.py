"""Warp port of Dev update_J and interpolate_deformation (MIT, Med-AIR).

The source divides a determinant sum without particle-mass weighting by grid mass. Consequently
this is not a dimensionless physical volume ratio; preserve it for source plots.
"""
import numpy as np
import warp as wp
from .mpm import weight


@wp.kernel
def scatter_determinants(x: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
                         grid: wp.array(dtype=float), n: int):
    p=wp.tid()
    xp=x[p]*float(n)
    base=wp.vec3i(int(xp[0]-.5),int(xp[1]-.5),int(xp[2]-.5))
    fx=xp-wp.vec3(float(base[0]),float(base[1]),float(base[2]))
    J=wp.determinant(F[p])
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node=base+wp.vec3i(i,j,k)
                if node[0]>=0 and node[0]<n and node[1]>=0 and node[1]<n and node[2]>=0 and node[2]<n:
                    w=weight(fx[0],i)*weight(fx[1],j)*weight(fx[2],k)
                    wp.atomic_add(grid,(node[0]*n+node[1])*n+node[2],w*J)


@wp.kernel
def interpolate(grid: wp.array(dtype=float), mass: wp.array(dtype=float),
                points: wp.array(dtype=wp.vec3), values: wp.array(dtype=float), n: int):
    p=wp.tid()
    point=points[p]
    base=wp.vec3i(int(point[0]),int(point[1]),int(point[2]))
    f=point-wp.vec3(float(base[0]),float(base[1]),float(base[2]))
    value=float(0.)
    for v in range(8):
        i=v&1
        j=(v>>1)&1
        k=(v>>2)&1
        node=base+wp.vec3i(i,j,k)
        idx=(node[0]*n+node[1])*n+node[2]
        w=(float(1-i)+float(2*i-1)*f[0])*(float(1-j)+float(2*j-1)*f[1])*(float(1-k)+float(2*k-1)*f[2])
        if mass[idx]>0.:
            value+=grid[idx]/mass[idx]*w
    values[p]=value


def source_deformation(mpm, grid_vertices):
    """Read source per-vertex visualization values at grid-index coordinates.

    Like source update_J, use current particle positions/F with the last P2G
    mass grid. Physics buffers are not modified. Vertices must have all eight
    interpolation neighbors in bounds; undefined source edge reads are rejected.
    """
    points=np.asarray(grid_vertices,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Expected finite grid vertices (N,3)')
    if np.any(points<0) or np.any(points>=mpm.n-1):
        raise ValueError('Deformation interpolation needs eight in-bounds grid nodes')
    if not len(points):return np.empty(0,np.float32)
    grid=wp.zeros(mpm.n**3,dtype=float,device=mpm.device)
    vertices=wp.array(points,dtype=wp.vec3,device=mpm.device)
    values=wp.zeros(len(points),dtype=float,device=mpm.device)
    wp.launch(scatter_determinants,len(mpm.x),[mpm.x,mpm.F,grid,mpm.n],device=mpm.device)
    wp.launch(interpolate,len(points),[grid,mpm.grid_m,vertices,values,mpm.n],device=mpm.device)
    return values.numpy()
