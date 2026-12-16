# Teleoperation studio

A browser app for building a scene (instrument, scope, assets, material) and teleoperating it with contact and force feedback.

![Studio overview](media/studio-overview.png)

## Run

```bash
pip install -e '.[studio]'
bash scripts/studio_ctl.sh start      # http://localhost:7860, supervised: restarts when the code changes
bash scripts/studio_ctl.sh status | logs | restart | stop
python scripts/run_studio.py          # foreground, no supervisor
```

`studio_ctl.sh` reads `SIM_PYTHON` (default `python3`), `STUDIO_PORT` (default 7860) and `STUDIO_WATCH=0` (run without the restarting supervisor).
`curl http://localhost:7860/studio/status` returns the session state as JSON (`"status":"idle"` until a scene is built).
`scripts/run_studio.py` also takes `--host` (use `0.0.0.0` only if you want the teleoperation reachable from the network), `--port`,
`--device` (Warp device of the deformable solver) and `--no-initial-scene`.

Needs an NVIDIA GPU (Warp MPM). State and logs live in `runs/studio/` (git-ignored). The package map entry is
`surgical_sim.studio` (`session.StudioSession` runs the physics thread, `rig.Rig` builds the scene, `server.create_app` is the Gradio/FastAPI app).

## Choosing the scene

The Scene tab picks a preset, the instrument (dVRK needle driver or a probe), one or two arms, the scope (ECM 0 deg, 30 deg, wide,
overhead) and up to six assets. Each asset has a material (rigid, gel, tissue, rubber, plastic dough, tearable tissue), a position and an
optional anchor that pins one end. Press **Build / apply scene**. Rigid assets are Newton/MuJoCo bodies; deformable ones are MLS-MPM particles
(Neo-Hookean, per-material stiffness, plasticity for dough, damage-based tearing for tearable tissue).

## Controls (click the viewer, `H` shows them)

Keyboard, mouse drag and gamepad all drive the selected arm. `W/A/S/D` move relative to the camera, `R/F` raise and lower, `Space` closes the
jaw (grip), `Tab` switches arm, `V` swaps to the endoscope view, arrow keys move the scope.

## Feel

- Contacts and per-instrument forces appear in the HUD and as arrows in the scene; gamepad rumble or phone vibration follow the force. A
  browser has no real haptic device.
- **Tool compliance** (Teleop options): the instrument yields by `force x compliance`, so pressing harder into stiff tissue makes the tool
  stop short of your target. 0 is rigid.
- Two-way coupling pushes tissue forces back on the instrument.

## Limits

- Tearing is continuum damage on a background grid, not fracture mechanics; very thin soft tissue can fracture numerically.
- Forces are simulation newtons in the repository's 5x scaled world, not calibrated to real tissue.
- Grip is friction against a pad enclosing the jaws, not a modelled jaw contact.
- The deformable domain is 0.56 m wide. Scenes above about 150k particles run slower than real time.
