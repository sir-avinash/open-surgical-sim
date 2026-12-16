"""Small command surface; legacy robot remains available without changing its API."""
import argparse
import json
import sys

def _start_rollout_app():
    from pathlib import Path
    import isaacsim
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':256,'height':256},
        experience=str(Path(isaacsim.__file__).parent/'apps/isaacsim.exp.base.python.kit'))
    import omni.usd
    from pxr import UsdGeom,UsdLux
    stage=omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    UsdLux.DomeLight.Define(stage,'/RolloutLight').CreateIntensityAttr(1000)
    return app

def main():
    parser = argparse.ArgumentParser(prog='surgical-sim')
    commands=['assets', 'tasks', 'tissue', 'rollout', 'needle-rings', 'pick-place-full', 'peg-board-full', 'pick-place-org', 'peg-board-org', 'match-board']
    parser.add_argument('command', choices=commands)
    argv = sys.argv[1:]
    # Each command owns its flags, including --help. Keep top-level help
    # available while allowing nested parsers to describe their own options.
    if argv and argv[0] in commands:
        args = parser.parse_args(argv[:1])
        remaining = argv[1:]
    else:
        args, remaining = parser.parse_known_args(argv)
    if args.command == 'assets':
        argparse.ArgumentParser(prog='surgical-sim assets').parse_args(remaining)
        from .assets import verify, inventory
        report={}
        for source in ('main','dev'):
            verification=verify(source)
            report[source]={'verification':verification,
                'models':inventory(source) if verification['passed'] else [],
                'inventory_skipped':not verification['passed']}
        print(json.dumps(report,indent=2))
        if not all(row['verification']['passed'] for row in report.values()):
            raise SystemExit(1)
    elif args.command == 'tasks':
        from .tasks.catalog import catalog,family_catalog
        task_parser=argparse.ArgumentParser(prog='surgical-sim tasks')
        task_parser.add_argument('--families',action='store_true',help='Map all 14 published task families to pinned source classes')
        opts=task_parser.parse_args(remaining)
        try:
            print(json.dumps(family_catalog() if opts.families else catalog(), indent=2))
        except FileNotFoundError:
            # The source catalog reads the optional SurRoL reference; without it list the runtimes themselves.
            from .envs import RUNTIMES,DEV_RUNTIMES
            print('SurRoL reference sources not found; listing registered runtimes only.',file=sys.stderr)
            print(json.dumps([{'id':key,'source':spec.source,'experimental':spec.experimental,
                               'requires_isaac':spec.requires_isaac,'max_episode_steps':spec.max_episode_steps}
                              for table in (RUNTIMES,DEV_RUNTIMES) for key,spec in table.items()],indent=2))
    elif args.command == 'tissue':
        from .dev_tissue_app import main as tissue
        tissue(remaining)
    elif args.command == 'needle-rings':
        from .needle_rings_replay import main as replay
        replay(remaining)
    elif args.command == 'pick-place-full':
        from .pick_place_full_replay import main as replay
        replay(remaining)
    elif args.command == 'peg-board-full':
        from .peg_board_full_replay import main as replay
        replay(remaining)
    elif args.command == 'match-board':
        from .match_board_replay import main as replay
        replay(remaining)
    elif args.command == 'peg-board-org':
        from .peg_board_org_replay import main as replay_main
        replay_main(remaining)
    elif args.command == 'pick-place-org':
        from .pick_place_org_replay import main as replay
        replay(remaining)
    elif args.command == 'rollout':
        rollout=argparse.ArgumentParser(prog='surgical-sim rollout')
        rollout.add_argument('task',nargs='?',default='NeedleReach-v0')
        rollout.add_argument('--source',choices=('main','dev'),help='Explicit pinned task revision')
        rollout.add_argument('--reset',action='store_true',help='Run seeded reset before actions, including source settling')
        rollout.add_argument('--full-horizon',action='store_true',help='Continue after first success and check final success')
        rollout.add_argument('--experimental',action='store_true')
        rollout.add_argument('--seed',type=int,default=0)
        rollout.add_argument('--trajectory-seed',type=int)
        rollout.add_argument('--video',help='Save an MP4 rollout using the optional task camera; requires Isaac and ffmpeg')
        opts=rollout.parse_args(remaining)
        from .envs import make,runtime_spec
        from .tasks.oracle import oracle_action
        spec=runtime_spec(opts.task,opts.source)
        if spec is None:rollout.error('Unknown runtime task: '+opts.task)
        if spec.experimental and not opts.experimental:rollout.error('Use --experimental for '+opts.task)
        if opts.trajectory_seed is not None and opts.task!='ActiveTrack-v0':
            rollout.error('--trajectory-seed applies to ActiveTrack-v0')
        app=None;env=None;view=None;video=None;exit_code=0
        try:
            if opts.video:
                from .tasks.timing import action_frame_rate
                from .rendering.video import RgbVideo
                fps=action_frame_rate(opts.task)
                video=RgbVideo(opts.video,fps=fps)
            if spec.requires_isaac or video is not None:
                app=_start_rollout_app()
            kwargs={'seed':opts.seed,'allow_experimental':opts.experimental}
            if opts.source is not None:kwargs['source']=opts.source
            if opts.task=='ActiveTrack-v0':
                kwargs['trajectory_seed']=opts.seed if opts.trajectory_seed is None else opts.trajectory_seed
            env=make(opts.task,**kwargs)
            obs=env.reset(seed=opts.seed) if opts.reset else env._get_obs()
            if video is not None:
                from .rendering.factory import create_view
                view=create_view(env)
                video.write(view.capture()['rgb'])
            first_success=None
            for step in range(env.max_episode_steps):
                obs,reward,done,info=env.step(oracle_action(env,obs))
                if video is not None:video.write(view.capture()['rgb'])
                if info.get('is_success',False) and first_success is None:first_success=step+1
                if done or (first_success is not None and not opts.full_horizon):break
            if video is not None:video.close()
            passed=bool(info.get('is_success',done and not info.get('target_lost',False)))
            print(json.dumps({'task':opts.task,'seed':opts.seed,'implementation':spec.implementation,
                'source':spec.source,'candidate':spec.candidate,'reset_before_rollout':opts.reset,
                'full_horizon_requested':opts.full_horizon,'horizon_completed':step+1==env.max_episode_steps,
                'first_success_step':first_success,'success':passed,'steps':step+1,'reward':float(reward),
                **({'video':str(video.path),'video_frames':video.frames,'video_fps':float(video.fps)} if video is not None else {})}),flush=True)
            if not passed:raise SystemExit(1)
        except SystemExit as error:
            # An unsuccessful task is a reported outcome, not a runtime crash.
            exit_code=error.code if isinstance(error.code,int) else (0 if error.code is None else 1)
            raise
        except BaseException:
            if app is not None:
                import traceback
                traceback.print_exc()
            exit_code=1
            raise
        finally:
            from contextlib import ExitStack
            with ExitStack() as cleanup:
                if app is not None:cleanup.callback(app.close,exit_code=exit_code)
                if env is not None:cleanup.callback(env.close)
                if view is not None:cleanup.callback(view.close)
                if video is not None:cleanup.callback(video.close,commit=False)

if __name__ == '__main__':
    main()
