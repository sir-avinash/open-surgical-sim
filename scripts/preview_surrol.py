"""Render the Newton-integrated SurRoL PSM in Isaac Sim 6.0.1."""
import json
import traceback
from pathlib import Path

def main():
    from isaacsim import SimulationApp
    import isaacsim
    out=Path('runs/surrol');out.mkdir(parents=True,exist_ok=True)
    app=SimulationApp({'headless':True,'width':960,'height':720,'extra_args':['--/app/useFabricSceneDelegate=false']},experience=str(Path(isaacsim.__file__).parent/'apps/isaacsim.exp.base.python.kit'))
    code=0
    try:
        import omni.usd
        import newton.viewer
        from pxr import UsdGeom,UsdLux,Gf
        from surgical_sim.backends.newton_robot import NewtonRobot
        robot=NewtonRobot('psm')
        robot.command({'psm_yaw_joint':.25,'psm_pitch_end_joint':.25,'psm_main_insertion_joint':.12,'psm_tool_gripper1_joint':-.3})
        for _ in range(240):robot.step()
        viewer=newton.viewer.ViewerUSD(str(out/'psm.usda'),num_frames=1)
        viewer.set_model(robot.model)
        viewer.begin_frame(0.)
        viewer.log_state(robot.state)
        viewer.end_frame()
        viewer.close()
        omni.usd.get_context().open_stage(str(out/'psm.usda'))
        for _ in range(15):app.update()
        stage=omni.usd.get_context().get_stage()
        import carb.settings
        carb.settings.get_settings().set('/app/viewport/grid/enabled',False)
        light=UsdLux.DomeLight.Define(stage,'/Dome');light.CreateIntensityAttr(650)
        distant=UsdLux.DistantLight.Define(stage,'/Key');distant.CreateIntensityAttr(2500)
        UsdGeom.Xformable(distant).ClearXformOpOrder()
        UsdGeom.Xformable(distant).AddRotateXYZOp().Set((25,-30,35))
        cam=UsdGeom.Camera.Define(stage,'/Overview')
        eye=Gf.Vec3d(1.9,2.1,1.2);target=Gf.Vec3d(0,.18,-.02)
        transform=Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse()
        cam.ClearXformOpOrder()
        cam.AddTransformOp().Set(transform);cam.CreateClippingRangeAttr((.001,100));cam.CreateFocalLengthAttr(38)
        from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
        viewport=get_active_viewport();viewport.camera_path='/Overview'
        for _ in range(45):app.update()
        capture_viewport_to_file(viewport,str(out/'psm.png'))
        for _ in range(30):app.update()
        stage.GetRootLayer().Save()
        (out/'render.json').write_text(json.dumps({'passed':(out/'psm.png').exists(),'isaacsim':'6.0.1','robot':'SurRoL main PSM','poses':'Newton-integrated'},indent=2))
    except Exception:
        (out/'render.json').write_text(json.dumps({'passed':False,'error':traceback.format_exc()},indent=2));traceback.print_exc();code=1
    finally:app.close()
    raise SystemExit(code)
if __name__=='__main__':main()
