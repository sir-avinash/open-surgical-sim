"""Explicit matrix-command replay for unregistered Pick and Place variants."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load_trace(path,variant,steps):
    if variant not in ('full-dof','haptic') or not isinstance(steps,int) or steps<1:
        raise ValueError('Expected a supported variant and positive step count')
    rows=json.loads(path.read_text())
    if not isinstance(rows,list) or len(rows)<steps:raise ValueError('Expected a list with at least --steps rows')
    fields={'action':(4,),'orientation':(3,3)}
    if variant=='haptic':fields['device_sample']=(5,)
    result=[]
    for index,row in enumerate(rows[:steps]):
        if not isinstance(row,dict) or set(row)!=set(fields):raise ValueError(f'Row {index}: expected fields {sorted(fields)}')
        normalized={}
        for name,shape in fields.items():
            with np.errstate(over='ignore',invalid='ignore'):
                value=np.asarray(row[name],dtype=np.float32 if name=='device_sample' else float)
            if value.shape!=shape or not np.isfinite(value).all():raise ValueError(f'Row {index}, {name}: expected finite {shape}')
            if name=='orientation' and (not np.allclose(value.T@value,np.eye(3),atol=1e-6,rtol=0) or not np.isclose(np.linalg.det(value),1.,atol=1e-6,rtol=0)):
                raise ValueError(f'Row {index}: expected proper rotation matrix')
            normalized[name]=value
        result.append(normalized)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('full-dof','haptic'),default='full-dof')
    parser.add_argument('--trace',type=Path,required=True)
    parser.add_argument('--steps',type=int,required=True,help='Port rollout budget, not a source Gym horizon')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.steps<1:parser.error('--steps must be positive')
    try:trace=load_trace(args.trace,args.variant,args.steps)
    except (OSError,ValueError,TypeError,OverflowError) as error:parser.error(str(error))
    report={'variant':args.variant,'seed':args.seed,'budget':args.steps,'horizon_source':'port rollout budget',
        'completed':False,'full_goal_complete':False,'source_parity':False,'hardware_connected':False,
        'trace_sha256':hashlib.sha256(args.trace.read_bytes()).hexdigest(),'rows':[],
        'input_semantics':'Explicit matrix commands; device samples are logged through the source map but never auto-converted'}
    env=None
    try:
        from .envs.pick_place_full import PickAndPlaceFullDof,PickAndPlaceHaptic
        current=trace[0]
        if args.variant=='haptic':
            def reader(buffer):buffer[:]=current['device_sample']
            env=PickAndPlaceHaptic(reader,seed=args.seed,max_episode_steps=args.steps)
        else:env=PickAndPlaceFullDof(seed=args.seed,max_episode_steps=args.steps)
        for index,current in enumerate(trace):
            mapped=env.get_oracle_action() if args.variant=='haptic' else None
            obs,reward,done,info=env.step_matrix(current['action'],current['orientation'])
            if not env.observation_space.contains(obs) or not np.isfinite(env.robot.state.body_q.numpy()).all() or not np.isfinite(env.robot.state.body_qd.numpy()).all():
                raise RuntimeError('Nonfinite simulation state or invalid observation')
            row={'step':index+1,'command':{key:value.tolist() for key,value in current.items()},
                'reward':float(reward),'success':bool(info['is_success']),'done':bool(done),
                'observation':obs['observation'].tolist(),'desired_goal':obs['desired_goal'].tolist(),
                'goal_error_task_units':float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal'])),
                'goal_error_m':float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal']))/env.SCALING,
                'activated':env.attachment.activated,'constraint':env.attachment.constraint_id}
            if mapped is not None:row['source_haptic_action']=mapped.tolist()
            report['rows'].append(row)
        report.update(completed=True,success=report['rows'][-1]['success'])
        print(json.dumps({key:report[key] for key in ('variant','completed','success','budget','full_goal_complete')}),flush=True)
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error));raise
    finally:
        if env is not None:env.close()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
