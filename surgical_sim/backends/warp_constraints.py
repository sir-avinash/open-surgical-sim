"""Batched Warp implementation of the finite-iteration coupled row solve.

Cone/contact-basis formulas derive from Bullet 3.2.7 (licenses/bullet-zlib.txt).
This is an altered Python/Warp implementation, not the original Bullet solver.

One thread owns each independent system, preserving sequential row ordering.
The kernel accepts device arrays; the convenience wrapper validates and packs
NumPy inputs and returns host results. This is not yet a GPU world simulator.
"""
import numpy as np
import warp as wp
from .motor_contact import MotorContactSolution,prepare_motor_contact_rows,prepare_friction_pairs,validate_spinning_rows


def solve_motor_contact_rows_warp(inverse_effective_mass,velocity_error,dt,motor_limits,*,
                                  iterations=50,residual_threshold=1e-7,
                                  friction_normals=(),friction_coefficients=(),friction_pairs=(),spinning_count=0,device='cpu'):
    """Single-system adapter with the NumPy reference solver's signature."""
    problem=dict(inverse_effective_mass=inverse_effective_mass,velocity_error=velocity_error,
                 motor_limits=motor_limits,friction_normals=friction_normals,
                 friction_coefficients=friction_coefficients,friction_pairs=friction_pairs,spinning_count=spinning_count)
    return solve_motor_contact_batch([problem],dt,device=device,iterations=iterations,
                                    residual_threshold=residual_threshold)[0]


@wp.kernel(enable_backward=False)
def coupled_rows_kernel(
    matrix:wp.array3d(dtype=wp.float64),error:wp.array2d(dtype=wp.float64),
    bounds:wp.array2d(dtype=wp.float64),normal_index:wp.array2d(dtype=wp.int32),
    friction:wp.array2d(dtype=wp.float64),partners:wp.array2d(dtype=wp.int32),counts:wp.array2d(dtype=wp.int32),
    max_iterations:wp.array(dtype=wp.int32),threshold:wp.float64,
    impulse:wp.array2d(dtype=wp.float64),velocity_error:wp.array2d(dtype=wp.float64),
    completed:wp.array(dtype=wp.int32),peak_squared:wp.array(dtype=wp.float64)):
    world=wp.tid()
    n=counts[world,0];bounded=counts[world,1];normal_end=counts[world,2]
    for row in range(n):impulse[world,row]=wp.float64(0.0)
    iteration=int(0)
    peak=wp.float64(0.0)
    while iteration<max_iterations[world]:
        iteration+=1
        peak=wp.float64(0.0)
        for ordinal in range(n):
            row=ordinal
            if ordinal<bounded and iteration%2==1:row=bounded-1-ordinal
            if partners[world,row]==-2:continue
            if row>=normal_end and row<normal_end+counts[world,3]:
                if impulse[world,normal_index[world,row]]<=wp.float64(0.0):continue
            residual=error[world,row]
            for column in range(n):residual+=matrix[world,row,column]*impulse[world,column]
            diagonal=matrix[world,row,row]
            old=impulse[world,row]
            value=old-residual/diagonal
            if partners[world,row]>=0:
                other=partners[world,row]
                old_other=impulse[world,other]
                residual_other=error[world,other]
                for column in range(n):residual_other+=matrix[world,other,column]*impulse[world,column]
                diagonal_other=matrix[world,other,other]
                value_other=old_other-residual_other/diagonal_other
                bound=friction[world,row]*impulse[world,normal_index[world,row]]
                magnitude=wp.sqrt(value*value+value_other*value_other)
                if magnitude>bound and magnitude>wp.float64(0.0):
                    value=value*bound/magnitude;value_other=value_other*bound/magnitude
                impulse[world,row]=value;impulse[world,other]=value_other
                peak=wp.max(peak,wp.abs((value-old)*diagonal+(value_other-old_other)*diagonal_other))
                continue
            if row<bounded:
                bound=bounds[world,row]
                value=wp.min(bound,wp.max(-bound,value))
            elif row<normal_end:value=wp.max(wp.float64(0.0),value)
            else:
                bound=friction[world,row]*impulse[world,normal_index[world,row]]
                value=wp.min(bound,wp.max(-bound,value))
            impulse[world,row]=value
            peak=wp.max(peak,wp.abs(value-old)*diagonal)
        if peak*peak<=threshold:break
    completed[world]=iteration;peak_squared[world]=peak*peak
    for row in range(n):
        residual=error[world,row]
        for column in range(n):residual+=matrix[world,row,column]*impulse[world,column]
        velocity_error[world,row]=residual


def solve_motor_contact_batch(problems,dt,*,device='cpu',iterations=50,residual_threshold=1e-7):
    """Solve independent, differently sized row systems in one Warp launch.

Each problem supplies inverse_effective_mass, velocity_error and motor_limits,
plus optional friction_normals, friction_coefficients, friction_pairs and iteration override.
All systems share dt and the residual threshold. Results preserve input order.
    """
    if not problems:raise ValueError('Expected at least one constraint system')
    prepared=[];iteration_limits=[]
    for problem in problems:
        limit=problem.get('iterations',iterations)
        prepared.append(prepare_motor_contact_rows(problem['inverse_effective_mass'],problem['velocity_error'],
            dt,problem['motor_limits'],iterations=limit,residual_threshold=residual_threshold,
            friction_normals=problem.get('friction_normals',()),friction_coefficients=problem.get('friction_coefficients',())))
        iteration_limits.append(limit)
    batch=len(prepared);width=max(len(p[1]) for p in prepared)
    matrix=np.zeros((batch,width,width));error=np.zeros((batch,width));bounds=np.zeros_like(error)
    normal_index=np.full((batch,width),-1,dtype=np.int32);friction=np.zeros_like(error)
    partners=np.full((batch,width),-1,dtype=np.int32)
    counts=np.empty((batch,4),dtype=np.int32)
    for world,(W,v,limits,normals,coefficients,normal_end) in enumerate(prepared):
        n=len(v);matrix[world,:n,:n]=W;error[world,:n]=v
        bounds[world,:len(limits)]=limits*dt
        normal_index[world,normal_end:n]=normals;friction[world,normal_end:n]=coefficients
        partners[world,:n]=prepare_friction_pairs(problems[world].get('friction_pairs',()),normals,coefficients,normal_end,n)
        spin=problems[world].get('spinning_count',0)
        validate_spinning_rows(spin,normal_end,partners[world,:n])
        counts[world]=[n,len(limits),normal_end,spin]
    inputs=[wp.array(matrix,dtype=wp.float64,device=device),wp.array(error,dtype=wp.float64,device=device),
            wp.array(bounds,dtype=wp.float64,device=device),wp.array(normal_index,dtype=wp.int32,device=device),
            wp.array(friction,dtype=wp.float64,device=device),wp.array(partners,dtype=wp.int32,device=device),wp.array(counts,dtype=wp.int32,device=device),
            wp.array(iteration_limits,dtype=wp.int32,device=device),wp.float64(residual_threshold)]
    impulse=wp.zeros((batch,width),dtype=wp.float64,device=device)
    velocity_error=wp.empty_like(impulse);completed=wp.empty(batch,dtype=wp.int32,device=device)
    peak=wp.empty(batch,dtype=wp.float64,device=device)
    wp.launch(coupled_rows_kernel,dim=batch,inputs=inputs,outputs=[impulse,velocity_error,completed,peak],device=device)
    values=impulse.numpy();velocities=velocity_error.numpy();steps=completed.numpy();peaks=peak.numpy()
    return [MotorContactSolution(values[i,:len(p[1])].copy(),values[i,:len(p[1])].copy()/dt,
            velocities[i,:len(p[1])].copy(),int(steps[i]),float(peaks[i])) for i,p in enumerate(prepared)]
