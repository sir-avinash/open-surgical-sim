"""Warp port of SurRoL Dev MPM/mpm3d.py P2G / Boundary / G2P.

Copyright (c) 2021 Med-AIR@CUHK, MIT; see licenses/surrol-MIT.txt.
Port: quadratic B-spline APIC, compressible Neo-Hookean stress, dense grid,
source material/default timestep and sticky prescribed collider velocity.
Moving rigid collision fields are provided by softbody.collision.
Two-way force transfer is disabled in the pinned source and is not enabled here.
"""
import numpy as np
import warp as wp

@wp.func
def weight(f: float, o: int):
    result = 0.75-(f-1.0)*(f-1.0)
    if o == 0: result = 0.5*(1.5-f)*(1.5-f)
    if o == 2: result = 0.5*(f-0.5)*(f-0.5)
    return result

@wp.kernel
def p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
        C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33),
        momentum: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
        force: wp.array(dtype=wp.vec3), n: int, dt: float,
        pmass: float, vol: float, mu: float, lam: float):
    p=wp.tid()
    invdx=float(n)
    xp=x[p]*invdx
    base=wp.vec3i(int(xp[0]-0.5),int(xp[1]-0.5),int(xp[2]-0.5))
    fx=xp-wp.vec3(float(base[0]),float(base[1]),float(base[2]))
    identity=wp.identity(n=3,dtype=float)
    fp=(identity+dt*C[p])*F[p]
    F[p]=fp
    # Source SVD product is abs(det(F)); no plastic projection is applied.
    J=wp.abs(wp.determinant(fp))
    stress=mu*(fp*wp.transpose(fp)-identity)+identity*lam*wp.log(wp.max(J,1.e-12))
    stress=stress*(-dt*vol*4.0*invdx*invdx)
    affine=stress+pmass*C[p]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node=base+wp.vec3i(i,j,k)
                if node[0]>=0 and node[0]<n and node[1]>=0 and node[1]<n and node[2]>=0 and node[2]<n:
                    w=weight(fx[0],i)*weight(fx[1],j)*weight(fx[2],k)
                    dpos=(wp.vec3(float(i),float(j),float(k))-fx)/invdx
                    idx=(node[0]*n+node[1])*n+node[2]
                    wp.atomic_add(momentum,idx,w*(pmass*v[p]+affine*dpos))
                    wp.atomic_add(mass,idx,w*pmass)
                    wp.atomic_add(force,idx,0.1*w*(stress*dpos)/dt)

@wp.kernel
def boundary(momentum: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
             sdf: wp.array(dtype=float), collider_velocity: wp.array(dtype=wp.vec3),
             n: int, dt: float, gravity: float, threshold: float):
    idx=wp.tid()
    v=momentum[idx]
    if mass[idx]>0.0:
        v=v/mass[idx]+wp.vec3(0.0,0.0,-dt*gravity)
        if sdf[idx]<threshold:
            v=collider_velocity[idx]
    node=wp.vec3i(idx//(n*n),(idx//n)%n,idx%n)
    for axis in range(3):
        if (node[axis]<3 and v[axis]<0.0) or (node[axis]>n-3 and v[axis]>0.0):
            v[axis]=0.0
    if node[2]<=3:
        v[0]=v[0]*0.1
        v[1]=v[1]*0.1
    momentum[idx]=v

@wp.kernel
def g2p(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
        C: wp.array(dtype=wp.mat33), grid: wp.array(dtype=wp.vec3), n: int, dt: float):
    p=wp.tid()
    invdx=float(n)
    xp=x[p]*invdx
    base=wp.vec3i(int(xp[0]-0.5),int(xp[1]-0.5),int(xp[2]-0.5))
    fx=xp-wp.vec3(float(base[0]),float(base[1]),float(base[2]))
    velocity=wp.vec3(0.0)
    affine=wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node=base+wp.vec3i(i,j,k)
                if node[0]>=0 and node[0]<n and node[1]>=0 and node[1]<n and node[2]>=0 and node[2]<n:
                    w=weight(fx[0],i)*weight(fx[1],j)*weight(fx[2],k)
                    idx=(node[0]*n+node[1])*n+node[2]
                    gv=grid[idx]
                    d=wp.vec3(float(i),float(j),float(k))-fx
                    velocity+=w*gv
                    affine+=4.0*w*wp.outer(gv,d)*invdx
    v[p]=velocity
    x[p]=x[p]+dt*velocity
    C[p]=affine

class SurrolMPM:
    """Normalized unit-domain solver. World scale is supplied by the coupling layer."""
    def __init__(self, positions, *, grid_size=64, young=8000., poisson=.2,
                 density=1000., dt=5e-4, gravity=9.8, device='cpu'):
        if (isinstance(grid_size, (bool, np.bool_)) or not isinstance(grid_size, (int, np.integer))
                or grid_size<8 or not np.isfinite([young, poisson, density, dt, gravity]).all()
                or young<=0 or density<=0 or not (-1<poisson<.5) or dt<=0):
            raise ValueError('Invalid MPM parameters')
        positions=np.asarray(positions,dtype=np.float32)
        if positions.ndim!=2 or positions.shape[1]!=3 or len(positions)==0 or not np.isfinite(positions).all():
            raise ValueError('Expected finite particle positions (N,3)')
        if np.any(positions<2/grid_size) or np.any(positions>1-2/grid_size):
            raise ValueError('Particles must start within the grid interpolation margin')
        from surgical_sim.warp_cache import warp_cache_dir
        wp.config.kernel_cache_dir = warp_cache_dir()
        self.n=grid_size;self.dt=dt;self.gravity=gravity;self.device=device
        self.vol=(.5/grid_size)**3;self.mass=self.vol*density
        self.mu=young/(2*(1+poisson));self.lam=young*poisson/((1+poisson)*(1-2*poisson))
        self.x=wp.array(positions,dtype=wp.vec3,device=device)
        self.v=wp.zeros(len(positions),dtype=wp.vec3,device=device)
        self.C=wp.zeros(len(positions),dtype=wp.mat33,device=device)
        self.F=wp.array(np.tile(np.eye(3,dtype=np.float32),(len(positions),1,1)),dtype=wp.mat33,device=device)
        self.grid_v=wp.zeros(grid_size**3,dtype=wp.vec3,device=device)
        self.grid_m=wp.zeros(grid_size**3,dtype=float,device=device)
        self.grid_force=wp.zeros(grid_size**3,dtype=wp.vec3,device=device)
        self.sdf=wp.full(grid_size**3,1.e6,dtype=float,device=device)
        self.collider_velocity=wp.zeros(grid_size**3,dtype=wp.vec3,device=device)

    @classmethod
    def from_source(cls, model=None, *, count=24000, seed=None, **kwargs):
        """Initialize the source cube or a numeric model with source defaults."""
        from .initialization import source_particles
        return cls(source_particles(model, count=count, seed=seed), **kwargs)

    def reset(self, positions):
        """Start a new episode with the existing allocation and material settings.

        Particle count is fixed. Collision fields are invalidated so a stale
        rigid snapshot cannot act on the new episode; refresh before stepping.
        """
        positions=np.asarray(positions,dtype=np.float32)
        if positions.shape != (len(self.x),3) or not np.isfinite(positions).all():
            raise ValueError('Reset requires the same number of finite (N,3) particles')
        if np.any(positions<2/self.n) or np.any(positions>1-2/self.n):
            raise ValueError('Particles must start within the grid interpolation margin')
        self.x.assign(positions)
        self.v.zero_();self.C.zero_()
        self.F.assign(np.tile(np.eye(3,dtype=np.float32),(len(positions),1,1)))
        self.grid_v.zero_();self.grid_m.zero_();self.grid_force.zero_()
        self.sdf.fill_(1.e6);self.collider_velocity.zero_()

    def step(self, substeps=25, threshold=.05):
        # Reject malformed commands before clearing force or advancing particles.
        if (isinstance(substeps, (bool, np.bool_)) or not isinstance(substeps, (int, np.integer))
                or substeps < 0 or not np.isfinite(threshold)):
            raise ValueError('Expected a nonnegative integer substep count and finite threshold')
        # Source clears external_forces once per frame, then accumulates P2G
        # stress contributions across its substeps (rigid feedback is disabled).
        self.grid_force.zero_()
        for _ in range(substeps):
            self.grid_v.zero_();self.grid_m.zero_()
            wp.launch(p2g,len(self.x),[self.x,self.v,self.C,self.F,self.grid_v,self.grid_m,self.grid_force,
                                      self.n,self.dt,self.mass,self.vol,self.mu,self.lam],device=self.device)
            wp.launch(boundary,self.n**3,[self.grid_v,self.grid_m,self.sdf,self.collider_velocity,
                                          self.n,self.dt,self.gravity,threshold],device=self.device)
            wp.launch(g2p,len(self.x),[self.x,self.v,self.C,self.grid_v,self.n,self.dt],device=self.device)

    def positions(self):
        return self.x.numpy()
