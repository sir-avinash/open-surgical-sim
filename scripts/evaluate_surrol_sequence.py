"""Evaluate a saved sequence inference bundle on explicit goal-task seeds."""
import argparse
import hashlib
import json
from pathlib import Path


class SeededReset:
    """Supply one explicit reset seed without changing pinned evaluator methods."""
    def __init__(self,env,seed):self.env=env;self.seed=seed
    def reset(self):return self.env.reset(seed=self.seed)
    def __getattr__(self,name):return getattr(self.env,name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',type=Path,required=True)
    parser.add_argument('--task',required=True)
    parser.add_argument('--source',choices=('main','dev'),required=True)
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--experimental',action='store_true')
    args=parser.parse_args()
    if args.output.resolve()==args.policy.resolve():parser.error('Report must not overwrite the policy')
    from surgical_sim.envs import runtime_spec
    from surgical_sim.learning.sequence.policy_bundle import load_policy
    from surgical_sim.learning.sequence.evaluator import SequenceEvaluator
    from surgical_sim.learning.environment import training_environment
    import torch
    import numpy as np
    torch.set_num_threads(1)
    spec=runtime_spec(args.task,args.source)
    if spec is None:parser.error('Unknown task/revision')
    model,normalization,metadata=load_policy(args.policy)
    expected=dict(task=args.task,task_source=args.source,entry_point=spec.entry_point)
    if any(metadata.get(k)!=v for k,v in expected.items()):parser.error('Policy environment identity does not match')
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    report=dict(full_goal_complete=False,environment=expected,policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        evaluation=[],stopping_rule='Pinned source evaluator: first success or environment termination, up to max_ep_len',
        limitations=['Fixed inference bundle; no training or policy selection.',
                     'First-success results are not final-horizon retention or published performance evidence.'])
    with training_environment(args.task,source=args.source,experimental=args.experimental,seed=args.seeds[0]) as env:
        for seed in args.seeds:
            evaluator=SequenceEvaluator(args.task,'cpu',*normalization,env=SeededReset(env,seed),
                target_return=metadata['target_return'],target_time_to_goal_init=metadata['target_time_to_goal_init'],
                reward_scale=metadata['reward_scale'],max_ep_len=metadata['max_ep_len'])
            try:
                with torch.no_grad():reward,steps,success=evaluator.step(model)
            finally:evaluator.close()
            if not np.isfinite(reward):raise FloatingPointError('Nonfinite evaluation return')
            report['evaluation'].append(dict(seed=seed,return_=float(reward),steps=int(steps),success=bool(success)))
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        report['weights_unchanged']=True
        report['success_count']=sum(r['success'] for r in report['evaluation'])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
