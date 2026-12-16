"""Train a shared source GPT backbone across numeric task demonstrations."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demonstrations',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=10)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--multi-objective',action='store_true')
    parser.add_argument('--random-mask',action='store_true')
    parser.add_argument('--no-relabel',action='store_true')
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    if args.iterations<1 or args.batch_size<1:parser.error('Counts must be positive')
    if args.random_mask and not args.multi_objective:parser.error('--random-mask requires --multi-objective')
    import numpy as np
    import torch
    from surgical_sim.learning.episodes import load_episodes
    from surgical_sim.learning.sequence.data import SequenceDataset
    from surgical_sim.learning.sequence.pretraining import pretrain
    from surgical_sim.learning.sequence.model_loader import PretrainedModelBuilder
    from surgical_sim.learning.sequence.goal_conditioned import GoalConditionedDecisionTransformer
    from surgical_sim.learning.sequence.policy_bundle import save_policy,load_policy
    batches={};info={};inputs={}
    for path in args.demonstrations:
        batch,metadata=load_episodes(path);task=metadata.get('task')
        if not isinstance(task,str) or not task or Path(task).name!=task or task in ('.','..'):
            parser.error('Each demonstration needs a task name usable as a directory')
        if task in batches:parser.error('Supply one numerical file per task')
        if batch.actions.shape[1]>100:parser.error('Source context supports episodes of at most 100 steps')
        batches[task]=batch
        info[task]={'observation_dim':batch.obs.shape[2],'goal_dim':batch.g.shape[2],'action_dim':batch.actions.shape[2]}
        inputs[task]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'metadata':metadata,
                      'episodes':len(batch.actions),'horizon':batch.actions.shape[1]}
    if len(batches)<2:parser.error('Shared-backbone training requires at least two tasks')
    torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed)
    variant={'device':'cpu','hidden_size':128,'max_ep_len':1000,'action_tanh':True,'batch_size':args.batch_size,
             'multi_gpu':False,'multi_objective':args.multi_objective,'random_reconstruction':args.random_mask}
    normalizations={}
    def dataset_factory(task):
        dataset=SequenceDataset(batches[task],100,with_relabel=not args.no_relabel)
        normalizations[task]=dataset.pop_normalization_parameters()
        return dataset
    report={'completed':False,'full_goal_complete':False,'device':'cpu','inputs':inputs,'configuration':variant,
            'iterations_requested':args.iterations,'seed':args.seed,'relabel':not args.no_relabel,
            'limitations':['Explicit numerical task subset; not the full original ten-task pretraining experiment',
                'Split files and inference bundles omit optimizer and RNG state; no resume',
                'No learned-performance, multi-GPU or physics-parity claim']}
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        report['history']=pretrain(variant,info,dataset_factory,args.output/'checkpoints',iterations=args.iterations)
        for row in report['history']:
            if not np.isfinite(list(row['loss_mean'].values())+list(row['loss_std'].values())).all():
                raise FloatingPointError('Nonfinite multi-task training losses')
        report['policies']={}
        for task,dims in info.items():
            backbone,modules=PretrainedModelBuilder.build(str(args.output/'checkpoints'),task,args.iterations,1000,128,
                dims['observation_dim'],dims['goal_dim'],dims['action_dim'])
            model=GoalConditionedDecisionTransformer(dims['observation_dim'],dims['goal_dim'],dims['action_dim'],128,
                max_length=100,max_ep_len=1000,GPT_backbone=backbone,**modules)
            path=args.output/'policies'/f'{task}.pt'
            save_policy(path,model,normalizations[task],metadata={'task':task,'source':'Dev cb797f3 experiment_pretrain',
                'max_ep_len':batches[task].actions.shape[1],'target_return':0.,'target_time_to_goal_init':50,'reward_scale':1})
            restored,stats,_=load_policy(path)
            for key,value in model.state_dict().items():
                torch.testing.assert_close(value,restored.state_dict()[key],rtol=0,atol=0)
                if not torch.isfinite(value).all():raise FloatingPointError('Nonfinite trained model')
            for a,b in zip(stats,normalizations[task]):np.testing.assert_array_equal(a,b)
            report['policies'][task]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'reload_exact':True}
        report['completed']=True
        print(json.dumps({'completed':True,'tasks':list(info),'history':report['history']}),flush=True)
    finally:(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
