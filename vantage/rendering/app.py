"""Start a headless Isaac Sim application for recording and rendering (the Isaac Sim import happens only when called)."""


def start_app(width=256, height=256):
    """Return a running headless `SimulationApp` with a Z-up stage in metres and a dome light.

    Isaac Sim asks you to accept the NVIDIA Omniverse EULA; export OMNI_KIT_ACCEPT_EULA=YES yourself once you have
    read and accepted it. Physics and rendering modules must be imported after this call.
    """
    from pathlib import Path
    import isaacsim
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'width': width, 'height': height},
                        experience=str(Path(isaacsim.__file__).parent / 'apps/isaacsim.exp.base.python.kit'))
    import omni.usd
    from pxr import UsdGeom, UsdLux
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdLux.DomeLight.Define(stage, '/RolloutLight').CreateIntensityAttr(1000)
    return app
