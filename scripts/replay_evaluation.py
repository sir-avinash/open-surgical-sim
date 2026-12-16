"""Replay saved evaluation actions and compare numerical task observations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from surgical_sim.learning.episodes import load_episodes


def replay_episode(env, data, index, seed, atol=0.):
    reset=env.reset(seed=seed);obs=reset[0] if isinstance(reset,tuple) else reset
    errors={'obs':0.,'ag':0.,'g':0.};done_matches=True
    def compare(observation, time):
        expected={'obs':data.obs[index,time],'ag':data.ag[index,time]}
        # Source replay stores desired goals after actions, not at reset.
        if time>0:expected['g']=data.g[index,time-1]
        for key,name in [('obs','observation'),('ag','achieved_goal'),('g','desired_goal')]:
            if key not in expected:continue
            actual=np.asarray(observation[name])
            if actual.shape!=expected[key].shape or not np.isfinite(actual).all():
                raise ValueError('Invalid replay observation: '+name)
            errors[key]=max(errors[key],float(np.max(np.abs(actual-expected[key]))))
    compare(obs,0)
    rewards=[];successes=[]
    for time,action in enumerate(data.actions[index]):
        result=env.step(action.copy())
        if len(result)==5:
            obs,reward,terminated,truncated,info=result;done=terminated or truncated
        else:obs,reward,done,info=result
        compare(obs,time+1)
        done_matches &= bool(done)==bool(data.dones[index,time,0])
        rewards.append(float(reward));successes.append(bool(info.get('is_success',False)))
        if done and time+1<len(data.actions[index]):raise ValueError('Environment ended before the saved episode')
    return dict(seed=seed,steps=len(rewards),success=successes[-1],return_=sum(rewards),
                first_success_step=next((i+1 for i,s in enumerate(successes) if s),None),
                max_abs_errors=errors,done_flags_match=bool(done_matches),
                passed=bool(done_matches and all(v<=atol for v in errors.values())))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--experimental',action='store_true')
    parser.add_argument('--atol',type=float,default=0.)
    args=parser.parse_args()
    if not np.isfinite(args.atol) or args.atol<0:parser.error('atol must be finite and nonnegative')
    if args.output.resolve()==args.episodes.resolve():parser.error('Report must not overwrite episodes')
    data,meta=load_episodes(args.episodes)
    from surgical_sim.envs import runtime_spec
    from surgical_sim.learning.environment import training_environment
    spec=runtime_spec(meta['task'],meta['task_source'])
    if spec is None or spec.entry_point!=meta.get('entry_point'):parser.error('Episode runtime identity mismatch')
    rollouts=meta.get('rollouts',[])
    if len(rollouts)!=len(data.actions) or any(not isinstance(r.get('seed'),int) for r in rollouts):
        parser.error('One explicit integer seed is required per episode')
    report=dict(full_goal_complete=False,environment=dict(task=meta['task'],source=meta['task_source'],entry_point=spec.entry_point),
        episodes_sha256=hashlib.sha256(args.episodes.read_bytes()).hexdigest(),atol=args.atol,rows=[],
        limitations=['Recorded actions only; no policy inference or learning.',
                     'Initial desired goal is absent from the source episode format; only post-action desired goals are compared.',
                     'Numerical replay reproducibility is not source physics or rendering parity.'])
    with training_environment(meta['task'],source=meta['task_source'],experimental=args.experimental,seed=rollouts[0]['seed']) as env:
        for i,status in enumerate(rollouts):
            row=replay_episode(env,data,i,status['seed'],args.atol)
            row['recorded_outcome_matches']=row['success']==status['success'] and row['return_']==status['return']
            row['passed'] &= row['recorded_outcome_matches']
            report['rows'].append(row)
        report['passed']=all(row['passed'] for row in report['rows'])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
