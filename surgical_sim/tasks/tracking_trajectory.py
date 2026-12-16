"""SurRoL main periodic B-spline target trajectory (MIT)."""
import numpy as np
from scipy import interpolate


class TrackingTrajectory:
    X_BOUNDARY_OFFSETS=(-.1,.1)
    def __init__(self, workspace_limits, num_points=2000, seed=1024, rng=None):
        self.workspace_limits=np.asarray(workspace_limits).copy()
        self._seed=seed
        self.rng=np.random.RandomState() if rng is None else rng
        self.xi=self.yi=self.pts=None
        self._step=0
        self.generate_trajectory(num_points)

    def generate_trajectory(self, num_points):
        w=self.workspace_limits
        # Upstream temporarily seeds the global generator for the FIRST curve,
        # then restores it. Later regenerations consume the ordinary scene RNG.
        rng=np.random.RandomState(self._seed) if self.xi is None and self.yi is None else self.rng
        bx=rng.uniform(*(w[0].mean()+offset*np.ptp(w[0]) for offset in self.X_BOUNDARY_OFFSETS))
        by=rng.uniform(w[1].mean()-.1*np.ptp(w[1]),w[1].mean()+.1*np.ptp(w[1]))
        ul=rng.uniform((w[0,0],by),(bx,w[1,1]),size=(3,2));ul=ul[ul[:,1].argsort()[::-1]]
        bl=rng.uniform((w[0,0],w[1,0]),(bx,by),size=(3,2));bl=bl[bl[:,1].argsort()[::-1]]
        br=rng.uniform((bx,w[1,0]),(w[0,1],by),size=(3,2));br=br[br[:,0].argsort()]
        ur=rng.uniform((bx,by),(w[0,1],w[1,1]),size=(3,2));ur=ur[ur[:,0].argsort()[::-1]]
        self.pts=np.concatenate([ul,bl,br,ur,ul[0].reshape(1,2)])
        spline,_=interpolate.splprep(x=[self.pts[:,0],self.pts[:,1]],s=0,per=True)
        self.xi,self.yi=interpolate.splev(np.linspace(0,1,num_points),spline)
        self._step=self.rng.randint(len(self.xi))

    def step(self):
        self._step=(self._step+1)%len(self.xi)
        return [self.xi[self._step],self.yi[self._step]]

    def get_step(self):return self._step
    def set_step(self, step):self._step=step
    def reset(self):self._step=0
    def seed(self, seed):self._seed=seed
