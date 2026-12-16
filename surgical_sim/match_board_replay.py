"""Run unregistered Match Board variants with explicit source input semantics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .pick_place_org_replay import load_trace as load_yaw_trace
from .pick_place_full_replay import load_trace as load_matrix_trace
from .tasks.match_board_interactive import VARIANTS


def load_trace(path,variant,steps):
    if variant not in VARIANTS:raise ValueError('Unknown Match Board variant')
    if variant.startswith('full-'):
        return load_matrix_trace(path,'haptic' if variant=='full-haptic' else 'full-dof',steps)
    return load_yaw_trace(path,variant,steps)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=VARIANTS,default='original')
    parser.add_argument('--trace',type=Path)
    parser.add_argument('--steps',type=int,required=True,help='Explicit port rollout budget')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.steps<1:parser.error('--steps must be positive')
    if args.variant!='original' and args.trace is None:parser.error('This variant requires an explicit --trace')
    try:trace=load_trace(args.trace,args.variant,args.steps) if args.trace is not None else None
    except (OSError,ValueError,TypeError,OverflowError) as error:parser.error(str(error))
    full=args.variant.startswith('full-');haptic='haptic' in args.variant
    report={'variant':args.variant,'seed':args.seed,'budget':args.steps,'horizon_source':'port rollout budget',
        'completed':False,'full_goal_complete':False,'source_parity':False,'hardware_connected':False,'rows':[],
        'input_mode':'source-oracle' if trace is None else ('explicit-matrix' if full else ('device-samples' if haptic else 'yaw-actions'))}
    if args.trace is not None:report['trace_sha256']=hashlib.sha256(args.trace.read_bytes()).hexdigest()
    env=None
    try:
        from .envs.match_board_interactive import MatchBoard,MatchBoardHaptic,MatchBoardFullDof,MatchBoardFullHaptic
        cls=dict(zip(VARIANTS,(MatchBoard,MatchBoardHaptic,MatchBoardFullDof,MatchBoardFullHaptic)))[args.variant]
        current=trace[0] if trace is not None else None
        def reader(buffer):buffer[:]=current['device_sample'] if full else current
        env=cls(seed=args.seed,max_episode_steps=args.steps,**({'reader':reader} if haptic else {}))
        obs=env._get_obs()
        for index in range(args.steps):
            if trace is not None:current=trace[index]
            mapped=env.get_oracle_action(obs) if haptic or trace is None else None
            if full:
                action=current['action'];obs,reward,done,info=env.step_matrix(action,current['orientation'])
                command={key:value.tolist() for key,value in current.items()}
            else:
                action=mapped if mapped is not None else current
                obs,reward,done,info=env.step(action)
                command={'action':action.tolist(),'applied_action':np.clip(action,-1,1).tolist()}
                if haptic:command['device_sample']=current.tolist()
            if not env.observation_space.contains(obs) or not np.isfinite(env.robot.state.body_q.numpy()).all() or not np.isfinite(env.robot.state.body_qd.numpy()).all():
                raise RuntimeError('Nonfinite simulation state or invalid observation')
            row={'step':index+1,'command':command,'reward':float(reward),'success':bool(info['is_success']),'done':bool(done),
                'observation':obs['observation'].tolist(),'achieved_goal':obs['achieved_goal'].tolist(),'desired_goal':obs['desired_goal'].tolist(),
                'activated':env.attachment.activated,'constraint':env.attachment.constraint_id}
            if haptic:row['source_haptic_action']=mapped.tolist()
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
