"""Evaluate a saved state-agent checkpoint on explicit Newton task seeds."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--task',required=True)
    parser.add_argument('--source',choices=('main','dev'),required=True)
    parser.add_argument('--experimental',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--video-dir',type=Path,help='Record one Isaac MP4 per evaluation seed')
    parser.add_argument('--episodes-output',type=Path,help='Save numeric observations, goals and actions for fixed-policy replay analysis')
    args=parser.parse_args()
    if args.episodes_output is not None:
        if args.episodes_output.exists():parser.error('Episode output already exists')
        if args.episodes_output.resolve()==args.output.resolve():parser.error('Episode and report outputs must differ')
    if args.video_dir is not None:
        if len(set(args.seeds))!=len(args.seeds):parser.error('Video recording requires unique seeds')
        for seed in args.seeds:
            if (args.video_dir/f'seed-{seed}.mp4').exists():parser.error('Video output already exists')
    import torch
    from surgical_sim.envs import runtime_spec
    from surgical_sim.learning import make_agent
    from surgical_sim.learning.checkpoint import FORMAT,load_checkpoint
    from surgical_sim.learning.environment import training_environment
    from surgical_sim.learning.episodes import collect_episode
    torch.set_num_threads(1)
    spec=runtime_spec(args.task,args.source)
    if spec is None:parser.error('Unknown task/revision')
    identity={'task':args.task,'source':args.source,'entry_point':spec.entry_point}
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if state.get('format')!=FORMAT:parser.error('Unsupported checkpoint format')
    if state.get('metadata',{}).get('environment')!=identity:
        parser.error('Checkpoint environment identity does not match')
    from surgical_sim.learning.checkpoint import factory_configuration
    try:factory_name,config=factory_configuration(state)
    except ValueError as error:parser.error(str(error))
    report={'full_goal_complete':False,'environment':identity,'algorithm':state['algorithm'],
            'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'training_steps':state['step'],'seeds':args.seeds,'evaluation':[],
            'scope':'Fixed checkpoint, explicit evaluation seeds; no published performance claim'}
    episodes=[]
    with training_environment(args.task,source=args.source,experimental=args.experimental,seed=args.seeds[0],render=args.video_dir is not None) as env:
        agent=make_agent(factory_name,env,device='cpu',**config)
        load_checkpoint(args.checkpoint,agent,restore_rng=False,expected_environment=identity)
        before={k:v.detach().clone() for k,v in agent.state_dict().items()}
        for seed in args.seeds:
            if args.video_dir is None:
                episode,status=collect_episode(env,agent,seed=seed,noise=False)
            else:
                from contextlib import ExitStack
                from surgical_sim.rendering.factory import create_view
                from surgical_sim.rendering.video import RgbVideo
                from surgical_sim.tasks.timing import action_frame_rate
                fps=action_frame_rate(args.task)
                with ExitStack() as cleanup:
                    video=RgbVideo(args.video_dir/f'seed-{seed}.mp4',fps=fps)
                    cleanup.callback(video.close,commit=False)
                    view=None
                    def capture(frame):
                        nonlocal view
                        if view is None:
                            view=create_view(env);cleanup.callback(view.close)
                        video.write(view.capture()['rgb'])
                    episode,status=collect_episode(env,agent,seed=seed,noise=False,on_frame=capture)
                    video.close()
                    status['video']={'path':str(video.path),'frames':video.frames,'fps':fps}
            if args.episodes_output is not None:episodes.append(episode)
            report['evaluation'].append(status);print(json.dumps(status),flush=True)
        for key,value in agent.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
        report['weights_unchanged']=True
        report['success_count']=sum(row['success'] for row in report['evaluation'])
        report['success_rate']=report['success_count']/len(args.seeds)
        if args.episodes_output is not None:
            from surgical_sim.learning.episodes import concatenate_episodes,save_episodes
            save_episodes(args.episodes_output,concatenate_episodes(episodes),dict(
                task=args.task,task_source=args.source,entry_point=spec.entry_point,
                generator='fixed checkpoint evaluation',checkpoint_sha256=report['checkpoint_sha256'],
                rollouts=report['evaluation'],noise=False))
            report['episodes']={'path':str(args.episodes_output),
                'sha256':hashlib.sha256(args.episodes_output.read_bytes()).hexdigest()}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
