"""Train source sequence models from numeric demonstrations and export inference."""
import argparse
import hashlib
import json
from pathlib import Path
from surgical_sim.learning.provenance import validate_demo_revision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',default='NeedleReach-v0')
    parser.add_argument('--source',choices=('main','dev'),help='Explicit pinned task revision')
    parser.add_argument('--experimental',action='store_true')
    parser.add_argument('--demonstrations',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=1)
    parser.add_argument('--dataset-repeats',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--context-length',type=int,default=100)
    parser.add_argument('--hidden-size',type=int,default=128)
    parser.add_argument('--layers',type=int,default=8)
    parser.add_argument('--heads',type=int,default=4)
    parser.add_argument('--inner-size',type=int,default=512)
    parser.add_argument('--dropout',type=float,default=.1)
    parser.add_argument('--multi-objective',action='store_true')
    parser.add_argument('--random-mask',action='store_true')
    parser.add_argument('--no-relabel',action='store_true')
    parser.add_argument('--eval-episodes',type=int,default=1)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--resume',type=Path,help='CPU iteration-boundary training checkpoint')
    parser.add_argument('--pretrained-root',type=Path)
    parser.add_argument('--pretrained-index',type=int,default=1)
    args=parser.parse_args()
    if args.resume is not None and args.pretrained_root is not None:parser.error('Choose either resume or pretrained initialization')
    if (args.output/'training.pt').exists():parser.error('Training checkpoint exists; choose a new output directory')
    if any(value<1 for value in (args.iterations,args.dataset_repeats,args.batch_size,args.context_length,args.hidden_size,args.layers,args.heads,args.inner_size)):
        parser.error('Training counts and model dimensions must be positive')
    if args.hidden_size%args.heads or not 0<=args.dropout<1:parser.error('Invalid attention heads or dropout')
    if args.context_length*5>1024:parser.error('Five-modality context exceeds source 1024-position capacity')
    if args.eval_episodes<0:parser.error('Evaluation count must be nonnegative')
    if args.random_mask and not args.multi_objective:parser.error('--random-mask requires --multi-objective')
    if args.pretrained_root is not None and (args.hidden_size,args.layers,args.heads,args.inner_size,args.dropout)!=(128,8,4,512,.1):
        parser.error('Source pretrained initialization requires the default architecture and dropout')
    from surgical_sim.envs import runtime_spec
    from surgical_sim.learning.environment import training_environment
    spec=runtime_spec(args.task,args.source)
    if spec is None:parser.error('Expected a registered goal task')
    if args.task=='ActiveTrack-v0':parser.error('ActiveTrack lacks the goal/HER contract')
    if spec.experimental and not args.experimental:parser.error('Use --experimental for this task')
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from surgical_sim.learning import environment_parameters
    from surgical_sim.learning.episodes import load_episodes
    from surgical_sim.learning.sequence.data import SequenceDataset
    from surgical_sim.learning.sequence.goal_conditioned import GoalConditionedDecisionTransformer
    from surgical_sim.learning.sequence.seq_trainer import SequenceTrainer,MultiObjectiveSequenceTrainer
    from surgical_sim.learning.sequence.policy_bundle import save_policy,load_policy
    from surgical_sim.learning.sequence.checkpoint import dataset_digest,save_training,load_training
    from surgical_sim.learning.sequence.evaluator import SequenceEvaluator
    torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    batch,metadata=load_episodes(args.demonstrations)
    validate_demo_revision(metadata,args.task,spec.source,explicit=args.source is not None)
    dataset=SequenceDataset(batch,args.context_length,with_relabel=not args.no_relabel)
    with training_environment(args.task,source=args.source,experimental=args.experimental,seed=args.seed) as env:
        report={'completed':False,'full_goal_complete':False,'device':'cpu','task':args.task,'task_source':spec.source,'candidate':spec.candidate,'iterations':[],
            'configuration':{key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},
            'demonstrations_sha256':hashlib.sha256(args.demonstrations.read_bytes()).hexdigest(),
            'limitations':['Port iteration budget and numeric input wrapper; not full original experiment orchestration',
                'CPU iteration-boundary resume; no multi-GPU or mid-iteration recovery',
                'Task performance and complete SurRoL fidelity are not established']}
        args.output.mkdir(parents=True,exist_ok=True)
        try:
            params=environment_parameters(env)
            if (batch.obs.shape[2],batch.g.shape[2],batch.actions.shape[2])!=(params['obs'],params['goal'],params['act']):
                raise ValueError('Demonstration dimensions differ from environment')
            if params['max_timesteps']>1000:raise ValueError('Task exceeds source timestep embedding capacity')
            if args.pretrained_root is None:
                model=GoalConditionedDecisionTransformer(params['obs'],params['goal'],params['act'],args.hidden_size,
                    max_length=args.context_length,max_ep_len=1000,n_layer=args.layers,n_head=args.heads,
                    n_inner=args.inner_size,activation_function='relu',n_positions=1024,
                    resid_pdrop=args.dropout,attn_pdrop=args.dropout)
                report['initialization']={'mode':'random'}
            else:
                from surgical_sim.learning.sequence.pretrained import initialize_pretrained
                model=initialize_pretrained(args.pretrained_root,args.task,args.pretrained_index,
                    params['obs'],params['goal'],params['act'],max_length=args.context_length)
                names=[name for name,_ in model.named_children() if name!='transformer']
                files=[Path('gpt_backbone')/f'gpt_{args.pretrained_index}.pth']
                files += [Path(args.task)/name/f'{args.pretrained_index}.pth' for name in names]
                report['initialization']={'mode':'source_pretrained_backbone_fresh_heads',
                    'files_sha256':{str(path):hashlib.sha256((args.pretrained_root/path).read_bytes()).hexdigest() for path in files}}
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/10000,1))
            trainer_type=MultiObjectiveSequenceTrainer if args.multi_objective else SequenceTrainer
            extra={'random_mask_reconstruction':args.random_mask} if args.multi_objective else {}
            trainer=trainer_type(model,optimizer,DataLoader(dataset,batch_size=args.batch_size,shuffle=True),
                lambda sh,ah,rh,s,a,r:torch.mean((ah-a)**2),device='cpu',scheduler=scheduler,**extra)
            report['sequences']=len(dataset)
            identity={'task':args.task,'source':spec.source,'entry_point':spec.entry_point,
                'demonstrations_sha256':report['demonstrations_sha256'],'dataset_sha256':dataset_digest(dataset),
                'configuration':{key:getattr(args,key) for key in ('dataset_repeats','batch_size','context_length',
                    'hidden_size','layers','heads','inner_size','dropout','multi_objective','random_mask','no_relabel','seed')},
                'optimizer':{'name':'AdamW','lr':1e-4,'weight_decay':1e-4,'warmup_steps':10000}}
            completed=load_training(args.resume,trainer,expected_identity=identity) if args.resume is not None else 0
            report['resumed_iteration']=completed
            if args.resume is not None:report['initialization']={'mode':'training_checkpoint','sha256':hashlib.sha256(args.resume.read_bytes()).hexdigest()}
            for index in range(completed,completed+args.iterations):
                metrics=trainer.train_iteration(args.dataset_repeats,index+1)
                if not np.isfinite(list(metrics.values())).all():raise FloatingPointError('Nonfinite sequence training metrics')
                report['iterations'].append({key:float(value) for key,value in metrics.items()})
                (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            report['completed_iterations']=completed+args.iterations
            save_training(args.output/'training.pt',trainer,iteration=report['completed_iterations'],identity=identity)
            save_policy(args.output/'policy.pt',model,dataset.pop_normalization_parameters(),metadata={'task':args.task,'task_source':spec.source,'entry_point':spec.entry_point,
                'target_return':0.,'target_time_to_goal_init':50,'reward_scale':1,'max_ep_len':params['max_timesteps']})
            model,normalization,conditioning=load_policy(args.output/'policy.pt')
            evaluator=SequenceEvaluator(args.task,'cpu',*normalization,max_ep_len=conditioning['max_ep_len'],
                target_return=0.,target_time_to_goal_init=50,reward_scale=1,env=env)
            report['evaluation']=[]
            try:
                for _ in range(args.eval_episodes):
                    with torch.no_grad():reward,length,success=evaluator.step(model)
                    if not np.isfinite(env.robot.state.body_q.numpy()).all():raise FloatingPointError('Nonfinite Newton state')
                    report['evaluation'].append({'return':float(reward),'steps':int(length),'success':bool(success)})
            finally:evaluator.close()
            report['completed']=True
            print(json.dumps({'completed':True,'task':args.task,'sequences':len(dataset),'evaluation':report['evaluation']}),flush=True)
        finally:
            (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
