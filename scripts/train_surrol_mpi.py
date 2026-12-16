"""Train source state agents with CPU Newton workers and root-only MPI updates."""
import argparse
import json
from pathlib import Path
from surgical_sim.learning.provenance import validate_demo_revision


def main():
    from mpi4py import MPI
    from surgical_sim.learning import AGENTS
    from surgical_sim.envs import runtime_spec,make
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',default='NeedleReach-v0')
    parser.add_argument('--source',choices=('main','dev'),help='Explicit pinned task revision')
    parser.add_argument('--agent',choices=list(AGENTS),default='BC')
    parser.add_argument('--experimental',action='store_true')
    parser.add_argument('--demonstrations',type=Path,required=True)
    parser.add_argument('--rounds',type=int,required=True,help='Collection rounds per worker; source counters differ for BC and RL')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--capacity',type=int,default=100000)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--update-epoch',type=int)
    parser.add_argument('--offline-steps',type=int)
    parser.add_argument('--seed-steps',type=int)
    parser.add_argument('--eval-every',type=int,default=0,help='Port schedule in collection rounds; 0 disables evaluation')
    parser.add_argument('--eval-episodes',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',type=Path,help='Collective checkpoint directory; same worker count required')
    args=parser.parse_args()
    comm=MPI.COMM_WORLD;rank=comm.Get_rank();workers=comm.Get_size()
    if workers<2:parser.error('Launch with mpiexec and at least two workers')
    if (args.output/'checkpoint').exists():parser.error('Checkpoint already exists; choose a new output directory')
    if args.rounds<1 or args.eval_every<0 or args.eval_episodes<1:parser.error('Invalid round/evaluation count')
    spec=runtime_spec(args.task,args.source)
    if spec is None or spec.requires_isaac:parser.error('Expected a non-rendered registered goal task')
    if args.task=='ActiveTrack-v0':parser.error('ActiveTrack lacks the goal/HER contract')
    if spec.experimental and not args.experimental:parser.error('Use --experimental for this task')
    import hashlib
    import numpy as np
    import torch
    from surgical_sim.learning import make_agent
    from surgical_sim.learning.episodes import load_episodes
    from surgical_sim.learning.distributed import DistributedTrainingSession
    from surgical_sim.learning.evaluation import evaluate_sampler
    from surgical_sim.learning.samplers import Sampler
    from surgical_sim.learning.checkpoint import save_checkpoint
    torch.set_num_threads(1);torch.manual_seed(args.seed+rank);np.random.seed(args.seed+rank)
    data,metadata=load_episodes(args.demonstrations)
    validate_demo_revision(metadata,args.task,spec.source,explicit=args.source is not None)
    report={'completed':False,'full_goal_complete':False,'task':args.task,'task_source':spec.source,'candidate':spec.candidate,'agent':args.agent,
        'workers':workers,'device':'cpu','rounds':[],
        'demonstrations_sha256':hashlib.sha256(args.demonstrations.read_bytes()).hexdigest(),
        'limitations':['Port round-based evaluation schedule, not original full experiment orchestration',
            'Collective resume requires the same worker count and rank mapping',
            'No convergence or full task/backend parity claim']}
    if rank==0:
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    env=eval_env=None
    try:
        env=make(args.task,source=args.source,allow_experimental=args.experimental,seed=args.seed+rank)
        if args.eval_every:
            eval_env=make(args.task,source=args.source,allow_experimental=args.experimental,seed=args.seed+10000+rank)
        overrides={key:value for key,value in [('update_epoch',args.update_epoch),('offline_steps',args.offline_steps)] if value is not None}
        agent=make_agent(args.agent,env,**overrides)
        session=DistributedTrainingSession(env,agent,data,seed=args.seed,capacity=args.capacity,
            batch_size=args.batch_size,seed_steps=args.seed_steps,
            environment_identity={'task':args.task,'source':spec.source,'entry_point':spec.entry_point})
        if args.resume is not None:session.load(args.resume)
        report['source_config']=dict(agent.source_config)
        for _ in range(args.rounds):
            record=session.train_episode()
            results=comm.gather(record,root=0)
            evaluation=None
            if args.eval_every and session.rounds%args.eval_every==0:
                metrics=evaluate_sampler(Sampler(eval_env,agent,session.horizon),args.eval_episodes,distributed=True)
                evaluation={key:float(value) for key,value in metrics.items()}
            if rank==0:
                report['rounds'].append({'round':session.rounds,'workers':results,'evaluation':evaluation})
                (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        session.save(args.output/'checkpoint')
        if rank==0:
            report['checkpoint']=str(args.output/'checkpoint')
            save_checkpoint(args.output/'rank0-agent.pt',agent,step=session.steps,
                metadata={'export_scope':'rank-zero agent only; no distributed resume','rounds':session.rounds,'workers':workers,
                    'environment':{'task':args.task,'source':spec.source,'entry_point':spec.entry_point}})
            report['completed']=True
            (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({'completed':True,'task':args.task,'task_source':spec.source,'candidate':spec.candidate,'agent':args.agent,'rounds':args.rounds,'workers':workers}),flush=True)
    finally:
        if eval_env is not None:eval_env.close()
        if env is not None:env.close()


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        from mpi4py import MPI
        traceback.print_exc();MPI.COMM_WORLD.Abort(1)
