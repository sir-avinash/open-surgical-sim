"""Collect source-shaped demonstrations and train a goal-task learning agent."""
import argparse
import json
from pathlib import Path


from surgical_sim.learning.provenance import validate_demo_revision


def main():
    from surgical_sim.learning import AGENTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',default='NeedleReach-v0')
    parser.add_argument('--source',choices=('main','dev'),help='Explicit pinned task revision')
    parser.add_argument('--agent',choices=list(AGENTS),default='BC')
    parser.add_argument('--experimental',action='store_true')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cpu',help='Torch learning device; Newton articulation remains on CPU')
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--demonstrations',type=Path)
    parser.add_argument('--demo-episodes',type=int,default=3)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--capacity',type=int,default=100000)
    parser.add_argument('--update-epoch',type=int)
    parser.add_argument('--offline-steps',type=int)
    parser.add_argument('--seed-steps',type=int)
    parser.add_argument('--output',type=Path,default=Path('runs/surrol/training'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--awac-log-prob-epsilon',type=float,help='Explicit numerical adaptation: evaluate AWAC endpoint likelihood inside tanh support')
    args=parser.parse_args()
    if args.awac_log_prob_epsilon is not None and args.agent!='AWAC':parser.error('--awac-log-prob-epsilon requires AWAC')
    if args.episodes<1 or args.demo_episodes<1:parser.error('Episode counts must be positive')
    from surgical_sim.envs import runtime_spec
    spec=runtime_spec(args.task,args.source)
    if spec is None:parser.error('Unknown task for the requested source revision')
    if args.task=='ActiveTrack-v0':parser.error('ActiveTrack does not provide the goal/HER contract required by these agents')
    if spec.experimental and not args.experimental:parser.error('Use --experimental for '+args.task)
    from surgical_sim.learning.environment import training_environment
    from surgical_sim.learning import make_agent
    from surgical_sim.learning.episodes import collect_episode,concatenate_episodes,save_episodes,load_episodes
    from surgical_sim.learning.training import TrainingSession
    demo_status=[]
    if args.demonstrations is not None:
        data,metadata=load_episodes(args.demonstrations)
        validate_demo_revision(metadata,args.task,spec.source,explicit=args.source is not None)
        demo_status=metadata.get('rollouts',[])
        demo_metadata=dict(metadata)
    args.output.mkdir(parents=True,exist_ok=True)
    with training_environment(args.task,source=args.source,experimental=args.experimental,seed=args.seed) as env:
        import numpy as np
        import torch
        torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed)
        if args.demonstrations is None:
            batches=[]
            for seed in range(args.seed,args.seed+args.demo_episodes):
                episode,status=collect_episode(env,seed=seed);batches.append(episode);demo_status.append(status)
                if not status['success']:raise RuntimeError(f'Oracle demonstration did not retain success: {status}')
            data=concatenate_episodes(batches)
            from surgical_sim.tasks.catalog import catalog
            try:
                source=next(row for row in catalog() if row['id']==args.task and row['source']==spec.source)
            except FileNotFoundError:  # the optional SurRoL sources are absent: record the revision only
                source={'source':spec.source}
            demo_metadata={'task':args.task,'task_source':source['source'],
                **({'source_entry':source['source_entry']} if 'source_entry' in source else {}),
                'generator':'surgical-sim oracle','rollouts':demo_status}
        save_episodes(args.output/'demonstrations.npz',data,demo_metadata)
        overrides={key:value for key,value in [('update_epoch',args.update_epoch),('offline_steps',args.offline_steps)] if value is not None}
        if args.awac_log_prob_epsilon is not None:overrides['awac_log_prob_epsilon']=args.awac_log_prob_epsilon
        agent=make_agent(args.agent,env,device=args.device,**overrides)
        session=TrainingSession(env,agent,data,seed=args.seed,capacity=args.capacity,
            batch_size=args.batch_size,seed_steps=args.seed_steps,
            environment_identity={'task':args.task,'source':spec.source,'entry_point':spec.entry_point})
        if args.resume is not None:session.load(args.resume)
        report={'task':args.task,'task_source':spec.source,'candidate':spec.candidate,'full_goal_complete':False,'algorithm':args.agent,'seed':args.seed,'device':args.device,'source_config':dict(agent.source_config),
            'demonstrations':demo_status,'demonstration_metadata':demo_metadata,'training':[],'scope':'Single-process source algorithms; no convergence claim'}
        for _ in range(args.episodes):
            record=session.train_episode();report['training'].append(record)
            session.save(args.output/'checkpoint')
            (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            print('TRAINING_EPISODE',json.dumps(record),flush=True)
        _,evaluation=collect_episode(env,agent,seed=args.seed+10000)
        report['evaluation']=evaluation
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('TRAINING_EVALUATION',json.dumps(evaluation),flush=True)


if __name__=='__main__':main()
