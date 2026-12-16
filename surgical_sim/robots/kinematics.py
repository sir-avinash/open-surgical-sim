"""Independent URDF kinematics for source-fidelity checks and Cartesian control."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

class UrdfKinematics:
    def __init__(self,path,scale=1.,base_pose=None):
        tree=ET.parse(path).getroot()
        self.scale=scale
        self.base=np.eye(4) if base_pose is None else np.asarray(base_pose,float).copy()
        self.joints=[]
        children=set()
        for j in tree.findall('joint'):
            origin=j.find('origin');t=np.eye(4)
            if origin is not None:
                t[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')*scale
                t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
            axis=j.find('axis');a=np.array([1.,0.,0.]) if axis is None else np.fromstring(axis.get('xyz'),sep=' ')
            norm=np.linalg.norm(a)
            if norm>0:a/=norm
            elif j.get('type')!='fixed':raise ValueError(f'Zero joint axis: {j.get("name")}')
            lim=j.find('limit');kind=j.get('type');factor=scale if kind=='prismatic' else 1.
            lo=float(lim.get('lower','-inf'))*factor if lim is not None else -np.inf
            hi=float(lim.get('upper','inf'))*factor if lim is not None else np.inf
            child=j.find('child').get('link');children.add(child)
            self.joints.append(dict(name=j.get('name'),kind=kind,parent=j.find('parent').get('link'),child=child,origin=t,axis=a,lower=lo,upper=hi))
        roots=set(l.get('name') for l in tree.findall('link'))-children
        if len(roots)!=1:raise ValueError('Expected a connected URDF tree')
        self.root=roots.pop()

    def forward(self,positions):
        poses={self.root:self.base.copy()};pending=self.joints.copy()
        while pending:
            ready=[j for j in pending if j['parent'] in poses]
            if not ready:raise ValueError('Disconnected/cyclic URDF')
            for j in ready:
                motion=np.eye(4);q=positions.get(j['name'],0.)
                if j['kind']=='prismatic':motion[:3,3]=j['axis']*q
                elif j['kind'] in ('revolute','continuous'):motion[:3,:3]=Rotation.from_rotvec(j['axis']*q).as_matrix()
                elif j['kind']!='fixed':raise NotImplementedError(j['kind'])
                poses[j['child']]=poses[j['parent']]@j['origin']@motion
                pending.remove(j)
        return poses

    def inverse(self,link,target,active,initial=None,position_only=False):
        specs={j['name']:j for j in self.joints}
        lo=np.array([specs[n]['lower'] for n in active]);hi=np.array([specs[n]['upper'] for n in active])
        q0=np.zeros(len(active)) if initial is None else np.asarray(initial,float)
        q0=np.clip(q0,lo+1e-8,hi-1e-8)
        target=np.asarray(target,float)
        def residual(q):
            actual=self.forward(dict(zip(active,q)))[link]
            if position_only:return (actual[:3,3]-target[:3,3])/self.scale
            return np.r_[(actual[:3,3]-target[:3,3])/self.scale,
                         Rotation.from_matrix(target[:3,:3].T@actual[:3,:3]).as_rotvec()*.1]
        def solve(seed):
            result=least_squares(residual,seed,bounds=(lo,hi),max_nfev=200,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            actual=self.forward(dict(zip(active,result.x)))[link]
            pe=float(np.linalg.norm(actual[:3,3]-target[:3,3]))
            re=float(np.linalg.norm(Rotation.from_matrix(target[:3,:3].T@actual[:3,:3]).as_rotvec()))
            return {'positions':dict(zip(active,result.x)), 'position_error':pe,'rotation_error':re,
                    'success':bool(result.success and pe<1e-4*self.scale and (position_only or re<1e-3))}
        result=solve(q0)
        if result['success']:return result
        # A measured revolute coordinate near its bound can trap the local
        # solve although an equivalent seed one revolution away is feasible.
        # Retry only legal periodic seeds; successful ordinary solves are kept.
        for i,name in enumerate(active):
            if specs[name]['kind'] not in ('revolute','continuous') or hi[i]-lo[i]<2*np.pi:
                continue
            for shift in (-2*np.pi,2*np.pi):
                seed=q0.copy();seed[i]+=shift
                if not lo[i]+1e-8<=seed[i]<=hi[i]-1e-8:continue
                alternative=solve(seed)
                if alternative['success']:return alternative
        return result
