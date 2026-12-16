"""Isaac Sim 6.0.1 preview of a recorded Newton task stage."""
from pathlib import Path
import argparse
import traceback
import json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',type=Path,default=Path('runs/surrol/needle-reach/trajectory.usda'))
    parser.add_argument('--output',type=Path,default=Path('runs/surrol/needle-reach/preview.png'))
    args=parser.parse_args()
    from isaacsim import SimulationApp
    import isaacsim
    app=SimulationApp({'headless':True,'width':960,'height':720,'extra_args':['--/app/useFabricSceneDelegate=false']},experience=str(Path(isaacsim.__file__).parent/'apps/isaacsim.exp.base.python.kit'))
    code=0
    try:
        import omni.usd,omni.timeline,carb.settings
        from pxr import UsdGeom,UsdLux,Gf
        from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
        omni.usd.get_context().open_stage(str(args.stage.resolve()))
        for _ in range(10):app.update()
        stage=omni.usd.get_context().get_stage()
        carb.settings.get_settings().set('/app/viewport/grid/enabled',False)
        # Hide unused debug instancers; their missing positions are not scene geometry.
        for path in ['/root/model/inertia_boxes','/root/model/joints']:
            if stage.GetPrimAtPath(path):stage.RemovePrim(path)
        UsdLux.DomeLight.Define(stage,'/TaskDome').CreateIntensityAttr(750)
        cam=UsdGeom.Camera.Define(stage,'/TaskCamera');cam.ClearXformOpOrder()
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(3.4,-.85,4.35),Gf.Vec3d(2.72,0,3.48),Gf.Vec3d(0,0,1)).GetInverse())
        cam.CreateClippingRangeAttr((.001,100));cam.CreateFocalLengthAttr(38)
        viewport=get_active_viewport();viewport.camera_path='/TaskCamera'
        timeline=omni.timeline.get_timeline_interface()
        timeline.set_current_time(stage.GetEndTimeCode()/stage.GetTimeCodesPerSecond())
        for _ in range(45):app.update()
        capture_viewport_to_file(viewport,str(args.output.resolve()))
        for _ in range(20):app.update()
        assert args.output.is_file()
        args.output.with_suffix('.json').write_text(json.dumps({'passed':True,'stage':str(args.stage),'isaacsim':'6.0.1'}))
    except Exception:
        traceback.print_exc();code=1
    finally:app.close()
    raise SystemExit(code)
if __name__=='__main__':main()
