"""Run the experimental Dev manual tissue scene in Isaac Sim 6.0.1.

Interactive: q/e, a/d, z/x translate; c closes (release opens); r resets the
needle and t resets tissue. Close the window to exit. Headless mode executes a
short scripted input sequence for repeatable integration verification.
"""
from pathlib import Path
import argparse
import json
import traceback


def main(argv=None):
    parser=argparse.ArgumentParser(prog="surgical-sim tissue",description=__doc__)
    parser.add_argument('--interactive',action='store_true')
    parser.add_argument('--seed',type=int,default=0,help='Reproducible layout and particle seed (default: 0)')
    parser.add_argument('--video',action='store_true',help='Stream every frame to output/rollout.mp4 at the source 80 Hz')
    parser.add_argument('--frames',type=int,default=None)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cuda:0')
    parser.add_argument('--deformation-colors',action='store_true')
    parser.add_argument('--camera',choices=['source','inspection'],default='source')
    parser.add_argument('--output',type=Path,default=Path('runs/surrol/dev-tissue-app'))
    args=parser.parse_args(argv)
    if not 0<=args.seed<2**32:parser.error('--seed must be in [0, 2**32)')
    if args.frames is None:args.frames=0 if args.interactive else 12
    if args.frames<0 or not args.interactive and args.frames==0:parser.error('Headless mode requires a positive frame count')
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ('report.json','error.txt'):(args.output/name).unlink(missing_ok=True)
    from isaacsim import SimulationApp
    import isaacsim
    app=SimulationApp({'headless':not args.interactive,'width':768,'height':768},
        experience=str(Path(isaacsim.__file__).parent/'apps/isaacsim.exp.base.python.kit'))
    code=0
    try:run(app,args)
    except Exception:
        (args.output/'error.txt').write_text(traceback.format_exc())
        traceback.print_exc();code=1
    finally:app.close(exit_code=code)


def run(app,args):
    import numpy as np
    import omni.usd
    from pxr import UsdGeom,UsdLux,Gf
    from PIL import Image
    from surgical_sim.envs.dev_manual_tissue import DevManualTissue
    from surgical_sim.input.dev_tissue import tissue_input
    from surgical_sim.input.isaac_keyboard import IsaacTissueKeyboard
    from surgical_sim.rendering.newton_scene import NewtonUsdScene
    from surgical_sim.rendering.tissue import TissueUsdMesh
    from surgical_sim.rendering.isaac_camera import IsaacEcmCamera
    from surgical_sim.softbody.dev_camera import DevScreenshotCamera
    seed=getattr(args,'seed',0)
    env=DevManualTissue(seed=seed,device=args.device)
    keyboard=None;camera=None;rigid=None;tissue=None;video=None
    try:
        if args.video:
            from surgical_sim.rendering.video import RgbVideo
            video=RgbVideo(args.output/'rollout.mp4',fps=80)
        stage=omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
        rigid=NewtonUsdScene(stage,env.robot.model)
        for index,opacity in env.robot.model.surrol_shape_opacity.items():
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(rigid.shape_paths[index]))
            np.testing.assert_allclose(mesh.GetDisplayColorAttr().Get()[0],env.robot.model.shape_color.numpy()[index],atol=1e-7)
            np.testing.assert_allclose(mesh.GetDisplayOpacityAttr().Get(),[opacity],atol=1e-7)
        tissue=TissueUsdMesh(stage)
        UsdLux.DomeLight.Define(stage,'/Light').CreateIntensityAttr(1000)
        source_camera=DevScreenshotCamera.from_tissue_base(env.layout.tissue_base)
        options=({'width':source_camera.width,'height':source_camera.height,
                  'vertical_fov':source_camera.vertical_fov,'clipping':(source_camera.near,source_camera.far)}
                 if args.camera=='source' else {'width':512,'height':512})
        camera=IsaacEcmCamera(stage,path='/DevCamera',**options)
        camera.register_object(tissue.root,7)
        for i in (1,2):rigid.register_body(camera,env.robot.bodies[f'psm_tool_gripper{i}_link'],8)
        rigid.register_body(camera,env.needle_bodies['baseLink'],9)
        if args.camera=='source':
            view,projection=source_camera.matrices()
            camera.transform.Set(Gf.Matrix4d(np.linalg.inv(view).T.tolist()))
            # Compare authored USD optics/transforms, including row/column convention.
            usd_camera=camera.camera.GetCamera(0)
            frustum=usd_camera.frustum
            np.testing.assert_allclose(np.array(frustum.ComputeViewMatrix()).T,view,atol=2e-6)
            np.testing.assert_allclose(np.array(frustum.ComputeProjectionMatrix()).T,projection,atol=2e-6)
        else:
            center=(env.layout.tissue_base+[.25,.35,.075]+env.layout.initial_wrist_position)/2
            eye=center+[.6,-.6,.5]
            camera.transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        if args.interactive:
            from omni.kit.viewport.utility import get_active_viewport
            viewport=get_active_viewport()
            if viewport is None:raise RuntimeError('Interactive mode requires an active viewport')
            viewport.camera_path='/DevCamera'
            keyboard=IsaacTissueKeyboard(track_window_focus=True)
        env.loop.sync_tissue=lambda:tissue.sync(env.tissue,base=env.layout.tissue_base,deformation_colors=args.deformation_colors)
        env.loop.sync_rigid=lambda:rigid.sync(env.robot.state)
        frame=0;captures=[];minimum_J=float('inf')
        while app.is_running() and (args.frames==0 or frame<args.frames):
            app.update()
            command=keyboard.poll() if keyboard is not None else tissue_input(
                down=('z',) if frame<6 else ('c',),triggered=('r',) if frame==0 else ())
            env.frame(command)
            positions=env.tissue.positions();poses=env.robot.state.body_q.numpy().copy()
            F=env.tissue.F.numpy()
            assert np.isfinite(positions).all() and np.isfinite(poses).all() and np.isfinite(F).all()
            minimum_J=min(minimum_J,float(np.linalg.det(F).min()))
            if video is not None or frame==0 or args.frames>0 and frame==args.frames-1:
                image=camera.capture()
                np.testing.assert_array_equal(env.tissue.positions(),positions)
                np.testing.assert_array_equal(env.robot.state.body_q.numpy(),poses)
                counts={str(i):int((image['mask']==i).sum()) for i in (7,8,9)}
                # Off-screen motion is valid during interactive recording.
                # Keep the scripted integration check's endpoint requirements.
                if not args.interactive and (frame==0 or frame==args.frames-1):
                    assert counts['7']>100 and counts['8']>0,counts
                assert np.isfinite(image['depth'][image['mask']>=0]).all()
                if video is not None:video.write(image['rgb'])
                if frame==0 or args.frames>0 and frame==args.frames-1:
                    Image.fromarray(image['rgb']).save(args.output/f'frame-{frame}.png')
                captures.append({'frame':frame,'pixels':counts})
            frame+=1
        if video is not None:video.close()
        report={'passed':frame>0,'full_goal_complete':False,'task_parity':False,'isaacsim':'6.0.1',
            'interactive':args.interactive,'seed':seed,'device':args.device,'deformation_colors':args.deformation_colors,
            'camera':args.camera,'resolution':[camera.width,camera.height],
            'source_projection_verified':args.camera=='source',
            'primitive_rgba_verified':len(env.robot.model.surrol_shape_opacity),
            'video':None if video is None else {'path':str(video.path),'frames':video.frames,'fps':video.fps},
            'frames':frame,'particles':len(env.tissue.x),'body_count':env.robot.model.body_count,
            'completed_requested_frames':args.frames==0 or frame==args.frames,
            'min_J':minimum_J if frame else None,'captures':captures,'render_preserves_state':True,
            'limitations':['Camera geometry does not establish photometric parity','Native controller/contact parity pending',
                'Source textures and baked deformation texture not reproduced','OS keyboard events and editor-widget focus still require GUI validation']}
        if not args.interactive:assert frame==args.frames
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('DEV_TISSUE_APP_RESULT',json.dumps(report),flush=True)
    finally:
        from contextlib import ExitStack
        with ExitStack() as cleanup:
            cleanup.callback(env.close)
            if rigid is not None:cleanup.callback(rigid.close)
            if tissue is not None:cleanup.callback(tissue.close)
            if camera is not None:cleanup.callback(camera.close)
            if keyboard is not None:cleanup.callback(keyboard.close)
            if video is not None:cleanup.callback(video.close,commit=False)



if __name__=='__main__':main()
