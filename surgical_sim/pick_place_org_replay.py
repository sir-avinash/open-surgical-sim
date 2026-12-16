"""Run original Pick and Place with its oracle, yaw trace or injected samples."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load_trace(path,variant,steps):
    if variant not in ('original','haptic') or not isinstance(steps,int) or steps<1:
        raise ValueError('Expected supported variant and positive step count')
    rows=json.loads(path.read_text())
    if not isinstance(rows,list) or len(rows)<steps:raise ValueError('Expected at least --steps trace rows')
    field='device_sample' if variant=='haptic' else 'action';result=[]
    for index,row in enumerate(rows[:steps]):
        if not isinstance(row,dict) or set(row)!={field}:raise ValueError(f'Row {index}: expected only {field}')
        with np.errstate(over='ignore',invalid='ignore'):
            value=np.asarray(row[field],dtype=np.float32 if variant=='haptic' else float)
        if value.shape!=(5,) or not np.isfinite(value).all():raise ValueError(f'Row {index}: expected five finite values')
        result.append(value)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('original','haptic'),default='original')
    parser.add_argument('--steps',type=int,required=True,help='Port rollout budget, not a source Gym horizon')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--trace',type=Path,help='Yaw actions or injected samples; original defaults to source oracle')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.steps<1:parser.error('--steps must be positive')
    if args.variant=='haptic' and args.trace is None:parser.error('Haptic requires --trace with device_sample rows')
    try:trace=load_trace(args.trace,args.variant,args.steps) if args.trace is not None else None
    except (OSError,ValueError,TypeError,OverflowError) as error:parser.error(str(error))
    report={'variant':args.variant,'seed':args.seed,'budget':args.steps,'horizon_source':'port rollout budget',
        'completed':False,'full_goal_complete':False,'source_parity':False,'hardware_connected':False,'rows':[],
        'input_mode':'source-oracle' if trace is None else ('device-samples' if args.variant=='haptic' else 'yaw-actions')}
    if args.trace is not None:report['trace_sha256']=hashlib.sha256(args.trace.read_bytes()).hexdigest()
    env=None
    try:
        from .envs.pick_place_org import PickAndPlace,PickAndPlaceHaptic
        current=trace[0] if trace is not None else None
        if args.variant=='haptic':
            def reader(buffer):buffer[:]=current
            env=PickAndPlaceHaptic(reader,seed=args.seed,max_episode_steps=args.steps)
        else:env=PickAndPlace(seed=args.seed,max_episode_steps=args.steps)
        obs=env._get_obs()
        for index in range(args.steps):
            if trace is not None:current=trace[index]
            action=env.get_oracle_action(obs) if trace is None or args.variant=='haptic' else current
            obs,reward,done,info=env.step(action)
            if not env.observation_space.contains(obs) or not np.isfinite(env.robot.state.body_q.numpy()).all() or not np.isfinite(env.robot.state.body_qd.numpy()).all():
                raise RuntimeError('Nonfinite simulation state or invalid observation')
            row={'step':index+1,'action':action.tolist(),'applied_action':np.clip(action,-1,1).tolist(),
                'reward':float(reward),'success':bool(info['is_success']),'done':bool(done),
                'observation':obs['observation'].tolist(),'goal_error_task_units':float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal'])),
                'goal_error_m':float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal']))/env.SCALING,
                'activated':env.attachment.activated,'constraint':env.attachment.constraint_id}
            if args.variant=='haptic':row['device_sample']=current.tolist()
            report['rows'].append(row)
        report.update(completed=True,success=report['rows'][-1]['success'])
        print(json.dumps({key:report[key] for key in ('variant','input_mode','completed','success','budget')}),flush=True)
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error));raise
    finally:
        if env is not None:env.close()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
