"""Experimental coupled motor/unilateral-contact velocity rows.

Cone/contact-basis formulas derive from Bullet 3.2.7 (licenses/bullet-zlib.txt).
This is an altered Python/Warp implementation, not the original Bullet solver.

This primitive reproduces isolated Bullet iteration behavior and is used by
the experimental CoupledContactMotor. It does not construct contact frames,
joint limits or warm starts. Rows operate on impulses; no pose is changed here.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MotorContactSolution:
    impulse: np.ndarray
    force: np.ndarray
    row_velocity_error: np.ndarray
    iterations: int
    peak_correction_squared: float


def solve_motor_contact_rows(inverse_effective_mass,velocity_error,dt,motor_limits,*,
                             iterations=50,residual_threshold=1e-7,
                             friction_normals=(),friction_coefficients=(),friction_pairs=(),spinning_count=0):
    """Solve W = J M^-1 J.T, ordered motors, normals, then friction rows.

Motor impulses are bounded by +/- motor_limits * dt. Normal impulses are
nonnegative. velocity_error = J v_free - desired_row_velocity. Normal targets
must include the caller's contact stabilization/separation policy. Opposed
motor/contact rows may be inconsistent; the finite iteration count matters and
is deliberately preserved instead of claiming convergence of a feasible QP.
The initial bounded block can also include force-limited attachment rows.
Each final friction row references a normal row by absolute index and is
bounded by +/- mu * that row's current normal impulse. Multiple tangents per
normal use independent bounds unless adjacent rows are named in friction_pairs.
Paired rows use Bullet's simultaneous candidate update and circular cone projection.
The first spinning_count friction rows are unpaired angular rows; as in the
source multibody loop, they retain their previous iteration impulse when the
normal load is zero. Spin rows precede lateral cone rows.
    """
    W,error,limits,normals,coefficients,normal_end=prepare_motor_contact_rows(
        inverse_effective_mass,velocity_error,dt,motor_limits,iterations=iterations,
        residual_threshold=residual_threshold,friction_normals=friction_normals,
        friction_coefficients=friction_coefficients)
    diagonal=np.diag(W);motor_count=len(limits);bounds=limits*dt;impulse=np.zeros_like(error)
    partners=prepare_friction_pairs(friction_pairs,normals,coefficients,normal_end,len(error))
    validate_spinning_rows(spinning_count,normal_end,partners)
    for iteration in range(1,iterations+1):
        peak=0.
        motors=range(motor_count-1,-1,-1) if iteration%2 else range(motor_count)
        for row in (*motors,*range(motor_count,len(error))):
            if partners[row]==-2:continue
            if normal_end<=row<normal_end+spinning_count and impulse[normals[row-normal_end]]<=0:continue
            old=impulse[row]
            value=old-(W[row]@impulse+error[row])/diagonal[row]
            if partners[row]>=0:
                other=partners[row];old_other=impulse[other]
                value_other=old_other-(W[other]@impulse+error[other])/diagonal[other]
                bound=coefficients[row-normal_end]*impulse[normals[row-normal_end]]
                magnitude=np.hypot(value,value_other)
                if magnitude>bound and magnitude>0:
                    value*=bound/magnitude;value_other*=bound/magnitude
                impulse[row]=value;impulse[other]=value_other
                # Bullet's paired cone row returns the SUM of the two signed
                # velocity corrections for its stopping residual.
                peak=max(peak,abs((value-old)*diagonal[row]+(value_other-old_other)*diagonal[other]))
                continue
            if row<motor_count:impulse[row]=min(bounds[row],max(-bounds[row],value))
            elif row<normal_end:impulse[row]=max(0.,value)
            else:
                f=row-normal_end;bound=coefficients[f]*impulse[normals[f]]
                impulse[row]=min(bound,max(-bound,value))
            peak=max(peak,abs(impulse[row]-old)*diagonal[row])
        if peak**2<=residual_threshold:break
    return MotorContactSolution(impulse,impulse/dt,W@impulse+error,iteration,peak**2)


def validate_spinning_rows(count,normal_end,partners):
    """Source multibody spin rows precede lateral rows and skip zero load."""
    if not isinstance(count,int) or not 0<=count<=len(partners)-normal_end:
        raise ValueError('Invalid spinning row count')
    if np.any(partners[normal_end:normal_end+count]!=-1):
        raise ValueError('Spinning rows cannot belong to a lateral cone pair')


def prepare_friction_pairs(pairs,normals,coefficients,normal_end,count):
    partners=np.full(count,-1,dtype=np.int32)
    pairs=np.asarray(pairs)
    if pairs.size==0:return partners
    if pairs.ndim!=2 or pairs.shape[1]!=2 or not np.issubdtype(pairs.dtype,np.integer):
        raise ValueError('Expected pairs of friction row indices')
    for a,b in pairs:
        if a<normal_end or b!=a+1 or b>=count or partners[a]!=-1 or partners[b]!=-1:
            raise ValueError('Cone rows must be unique adjacent friction rows')
        if normals[a-normal_end]!=normals[b-normal_end] or coefficients[a-normal_end]!=coefficients[b-normal_end]:
            raise ValueError('Cone rows must share a normal and isotropic friction coefficient')
        partners[a]=b;partners[b]=-2
    return partners


def prepare_motor_contact_rows(inverse_effective_mass,velocity_error,dt,motor_limits,*,
                               iterations=50,residual_threshold=1e-7,
                               friction_normals=(),friction_coefficients=()):
    """Validate shared NumPy/Warp inputs without performing a solve."""
    W=np.asarray(inverse_effective_mass,dtype=float)
    error=np.asarray(velocity_error,dtype=float)
    limits=np.asarray(motor_limits,dtype=float)
    if error.ndim!=1 or not len(error) or W.shape!=(len(error),len(error)):
        raise ValueError('Expected a square row matrix and matching velocity vector')
    if limits.ndim!=1 or len(limits)>len(error):raise ValueError('Invalid motor limits')
    if not np.isfinite(W).all() or not np.isfinite(error).all() or not np.isfinite(limits).all():
        raise ValueError('Non-finite constraint input')
    diagonal=np.diag(W)
    if np.any(diagonal<=0) or not np.allclose(W,W.T,rtol=1e-12,atol=1e-12):
        raise ValueError('Expected positive row masses and a symmetric matrix')
    eigenvalues=np.linalg.eigvalsh(W)
    # W is symmetric: its spectral norm is the largest absolute eigenvalue.
    # Reuse this decomposition instead of running a second, full SVD.
    if eigenvalues.min() < -1e-10*max(1.,np.abs(eigenvalues).max()):
        raise ValueError('Row matrix must be positive semidefinite')
    if not np.isfinite(dt) or dt<=0 or np.any(limits<0):raise ValueError('Invalid timestep or force limit')
    if not isinstance(iterations,int) or iterations<1 or not np.isfinite(residual_threshold) or residual_threshold<0:
        raise ValueError('Invalid iteration settings')
    motor_count=len(limits)
    normals=np.asarray(friction_normals)
    coefficients=np.asarray(friction_coefficients,dtype=float)
    normal_end=len(error)-len(normals) if normals.ndim==1 else -1
    if (normals.ndim!=1 or coefficients.shape!=normals.shape or normal_end<motor_count
        or not np.isfinite(coefficients).all() or np.any(coefficients<0)
        or (len(normals) and (not np.issubdtype(normals.dtype,np.integer)
                            or np.any(normals<motor_count) or np.any(normals>=normal_end)))):
        raise ValueError('Friction rows must reference normal rows with nonnegative coefficients')
    return W,error,limits,normals.astype(np.int32),coefficients,normal_end
