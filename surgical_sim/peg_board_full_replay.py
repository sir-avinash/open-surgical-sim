"""Explicit paired matrix replay for unregistered BiPegBoardFullDof."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .needle_rings_replay import load_trace as load_matrix_trace


def load_trace(path,steps):
    if not isinstance(steps,int) or steps<1:raise ValueError('Expected positive step count')
    return load_matrix_trace(path,'full-dof',steps)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-index',type=int,choices=(3,4),required=True)
    parser.add_argument('--trace',type=Path,required=True)
    parser.add_argument('--steps',type=int,required=True,help='Port rollout budget, not a source Gym horizon')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    try:trace=load_trace(args.trace,args.steps)
    except (OSError,ValueError,TypeError,OverflowError) as error:parser.error(str(error))
    report={'target_index':args.target_index,'budget':args.steps,'horizon_source':'port rollout budget',
        'completed':False,'full_goal_complete':False,'source_parity':False,'hardware_connected':False,
        'trace_sha256':hashlib.sha256(args.trace.read_bytes()).hexdigest(),'rows':[],
        'input_semantics':'Paired four-value actions and absolute RCM-tip rotations; no five-value oracle conversion'}
    env=None
    try:
        from .envs.peg_board_full import BiPegBoardFullDof
        env=BiPegBoardFullDof(target_index=args.target_index,max_episode_steps=args.steps)
        for index,command in enumerate(trace):
            obs,reward,done,info=env.step_matrix(**command)
            if not env.observation_space.contains(obs) or not np.isfinite(env.robot.state.body_q.numpy()).all() or not np.isfinite(env.robot.state.body_qd.numpy()).all():
                raise RuntimeError('Nonfinite simulation state or invalid observation')
            delta=obs['achieved_goal']-obs['desired_goal']
            report['rows'].append({'step':index+1,'command':{key:value.tolist() for key,value in command.items()},
                'reward':float(reward),'success':bool(info['is_success']),'done':bool(done),
                'observation':obs['observation'].tolist(),'desired_goal':obs['desired_goal'].tolist(),
                'goal_xy_error_m':float(np.linalg.norm(delta[:2])),'goal_z_error_m':float(abs(delta[2])),
                'activated':env.attachment.activated,'constraint':env.attachment.constraint_id})
        report.update(completed=True,success=report['rows'][-1]['success'])
        print(json.dumps({key:report[key] for key in ('target_index','completed','success','budget','full_goal_complete')}),flush=True)
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error));raise
    finally:
        if env is not None:env.close()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
