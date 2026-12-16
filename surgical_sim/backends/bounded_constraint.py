"""Bounded velocity-constraint rows for force-limited attachments.

Used by the experimental BoundedWeld attachment. Bullet's fixed-constraint
maxForce limits each row,
so linear resultant force can exceed the scalar setting under diagonal load.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ConstraintSolution:
    impulse: np.ndarray
    force: np.ndarray
    iterations: int
    projected_residual: float


def solve_bounded_rows(inverse_effective_mass,velocity_error,dt,max_force=20.,*,
                       tolerance=1e-10,max_iterations=2000,bullet_compatibility=False):
    """Minimize 1/2 λᵀWλ + vᵀλ with per-row |λ| <= max_force * dt.

W = J M⁻¹ Jᵀ is supplied by the caller. v is the predicted relative velocity
minus the desired stabilization velocity. Rows may mix linear and angular
constraints; each force bound uses that row's own units. The caller must
construct COM-frame Jacobians and apply equal/opposite physical impulses.
No pose changes or contact-solver equivalence are implied by this function.
    """
    W=np.asarray(inverse_effective_mass,dtype=float)
    v=np.asarray(velocity_error,dtype=float)
    if v.ndim!=1 or not len(v) or W.shape!=(len(v),len(v)):
        raise ValueError('Expected a square row matrix and matching velocity vector')
    if not np.isfinite(W).all() or not np.isfinite(v).all():raise ValueError('Non-finite constraint input')
    if not np.isfinite(dt) or dt<=0:raise ValueError('dt must be positive')
    if not np.allclose(W,W.T,atol=1e-12,rtol=1e-12) or np.linalg.eigvalsh(W).min()<=0:
        raise ValueError('Constraint row matrix must be symmetric positive definite')
    bounds=np.broadcast_to(np.asarray(max_force,dtype=float),v.shape)*dt
    if not np.isfinite(bounds).all() or np.any(bounds<0):raise ValueError('Invalid force limit')
    if not np.isfinite(tolerance) or tolerance<=0 or max_iterations<1:raise ValueError('Invalid convergence settings')
    if bullet_compatibility:max_iterations=min(max_iterations,50)
    impulse=np.zeros_like(v);diagonal=np.diag(W)
    for iteration in range(1,max_iterations+1):
        peak_velocity_correction=0.
        rows=range(len(v)-1,-1,-1) if bullet_compatibility and iteration%2 else range(len(v))
        for row in rows:
            old=impulse[row]
            impulse[row]=np.clip(impulse[row]-(W[row]@impulse+v[row])/diagonal[row],-bounds[row],bounds[row])
            peak_velocity_correction=max(peak_velocity_correction,abs(impulse[row]-old)*diagonal[row])
        residual=float(np.max(np.abs(impulse-np.clip(impulse-(W@impulse+v)/diagonal,-bounds,bounds))))
        if (bullet_compatibility and peak_velocity_correction**2<=1e-7) or (not bullet_compatibility and residual<=tolerance):
            return ConstraintSolution(impulse.copy(),impulse/dt,iteration,residual)
    if bullet_compatibility:
        return ConstraintSolution(impulse.copy(),impulse/dt,iteration,residual)
    raise RuntimeError(f'Bounded constraint solve did not converge: residual {residual}')
