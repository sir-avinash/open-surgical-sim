"""Headless, explicitly budgeted entry point for unregistered NeedleRings variants."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load_trace(path,variant,steps):
    data=json.loads(path.read_text())
    if not isinstance(data,list) or len(data)<steps:
        raise ValueError('Trace must be a list with at least --steps rows')
    fields={'haptic':{'right':(5,),'left':(5,)},
            'full-dof':{'right_action':(4,),'left_action':(4,),
                        'right_orientation':(3,3),'left_orientation':(3,3)}}[variant]
    result=[]
    for index,row in enumerate(data[:steps]):
        if not isinstance(row,dict) or set(row)!=set(fields):
            raise ValueError(f'Trace row {index}: expected fields {sorted(fields)}')
        normalized={}
        for name,shape in fields.items():
            with np.errstate(over="ignore",invalid="ignore"):
                value=np.asarray(row[name],dtype=np.float32 if variant=="haptic" else float)
            if value.shape!=shape or not np.isfinite(value).all():
                raise ValueError(f'Trace row {index}, {name}: expected finite shape {shape}')
            if name.endswith('orientation'):
                if not np.allclose(value.T@value,np.eye(3),atol=1e-6,rtol=0) or not np.isclose(np.linalg.det(value),1,atol=1e-6,rtol=0):
                    raise ValueError(f'Trace row {index}, {name}: expected proper rotation')
            normalized[name]=value
        result.append(normalized)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=['original','haptic','full-dof'],default='original')
    parser.add_argument('--steps',type=int,required=True,help='Port rollout budget, not a source Gym horizon')
    parser.add_argument('--trace',type=Path,help='JSON list of paired device samples or matrix commands')
    parser.add_argument('--output',type=Path,required=True,help='JSON report destination')
    args=parser.parse_args(argv)
    if args.steps<1:parser.error('--steps must be positive')
    if (args.variant=='original')!=(args.trace is None):
        parser.error('Original uses its source oracle; haptic/full-dof require --trace')
    try:trace=load_trace(args.trace,args.variant,args.steps) if args.trace is not None else None
    except (OSError,ValueError,TypeError) as error:parser.error(str(error))
    report={'variant':args.variant,'horizon_source':'port rollout budget','budget':args.steps,
            'completed':False,'full_goal_complete':False,'source_parity':False,'hardware_connected':False,'rows':[]}
    if args.trace is not None:
        report['trace_sha256']=hashlib.sha256(args.trace.read_bytes()).hexdigest()
    env=None
    try:
        if args.variant=='haptic':
            from .envs.needle_rings_haptic import NeedleRingsHaptic
            current=trace[0]
            def right(buffer):buffer[:]=current['right']
            def left(buffer):buffer[:]=current['left']
            env=NeedleRingsHaptic(right,left,max_episode_steps=args.steps)
        elif args.variant=='full-dof':
            from .envs.needle_rings_full_dof import NeedleRingsFullDof
            env=NeedleRingsFullDof(max_episode_steps=args.steps)
        else:
            from .envs.needle_rings import NeedleRings
            env=NeedleRings(max_episode_steps=args.steps)
        obs=env._get_obs()
        for index in range(args.steps):
            if args.variant=='full-dof':
                current=trace[index]
                obs,reward,done,info=env.step_matrix(**current)
                command={key:value.tolist() for key,value in current.items()}
            else:
                if trace is not None:current=trace[index]
                action=env.get_oracle_action(obs)
                obs,reward,done,info=env.step(action)
                command=action.tolist()
            if not env.observation_space.contains(obs) or not np.isfinite(env.robot.state.body_qd.numpy()).all():
                raise RuntimeError('Nonfinite simulation state or invalid observation')
            report['rows'].append({'step':index+1,'command':command,'reward':float(reward),
                'success':bool(info['is_success']),'done':bool(done),
                'goal_error_task_units':float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal'])),
                'goal_error_m':float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal']))/env.SCALING,
                'observation':obs['observation'].tolist()})
        report.update(completed=True,success=report['rows'][-1]['success'])
        print(json.dumps({key:report[key] for key in ('variant','completed','success','budget','full_goal_complete')}),flush=True)
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error));raise
    finally:
        if env is not None:env.close()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
