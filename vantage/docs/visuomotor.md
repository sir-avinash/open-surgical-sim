# Vision-only controller (NeedleRings)

`vantage.visuomotor` is a classical, non-learned controller that reproduces the NeedleRings motion from camera images instead of simulator
state. It uses OpenCV, NumPy and SciPy only. It is a look-and-move controller: it takes images on about 17 of 250 steps and servos on the
robot's own kinematics in between; it is not frame-rate visual servoing.

![Controller view beside the detected ring, needle and tool frames](media/visuomotor_ring8.gif)

*Left: the clean left camera image. Right: the same image with the detected ball, ring and axis, needle arc (red dot = sharp end), arc centre,
tool frames and stage name. Ring 8, seed 0, at the native 10 frames per second, reduced to 5 in the GIF; not sped up.*

## Input contract

The controller may use only:

1. RGB images from a calibrated, fixed stereo pair (`vantage.visuomotor.rig.stereo_rig()`: 1440x1080, 30 degree vertical field of view,
   45 degree elevation, 24 mm real baseline, parallel axes), requested only when it sets `want_images`;
2. its own tools' measured yaw-link poses and jaw angles;
3. fixed prior knowledge of object and tool geometry (`vantage.visuomotor.priors`).

It receives no object poses, goal, contact flags, depth, segmentation or weld state. Its output per step is a 10-vector (jaw command and a
pose target per arm) in the same action space as the oracle, plus its stage name, status and `want_images`.

The controller runs in its own process (`vantage/scripts/vm_controller_worker.py`), started with `python -I`, with an audit hook that refuses
simulator and `vantage` imports, file access outside the Python installation and the package, sockets and subprocesses.
`ControllerProcess` in `vantage.scripts.vm_client` is the parent side. The tests check the sandbox and that the package imports only
NumPy, SciPy and OpenCV.

**Every run is weld-assisted**: the grasp weld is simulator physics and is unchanged. The perception also benefits from the presentation
materials (black table, saturated ring and ball colours, polished needle drawn three times thicker than its collision wire) and from perfect
calibration and encoders.

## Run it

Needs Isaac Sim and a GPU (it renders a stereo pair).

```bash
python -m vantage visuomotor --seeds 200-211 --out result.json                       # centre ring
python -m vantage visuomotor --seeds 0 --out result.json --video v.mp4 --record rec  # video and the observation stream
python -m vantage visuomotor --seeds 300-302 --env-kw '{"target_ring": 7}' --out result.json
```

`vm_run` is the only place ground truth is read: it scores each run with the unchanged NeedleRingsRegraspV3 predicate and additionally
requires the wire to have been through the target ring, zero tool-tool contact and zero needle-ring penetration. `--record` writes the
exact observation stream; replaying it through a fresh controller process reproduces every command, because the commands are a function
of the stream alone. The test suite checks this on every run with a short synthetic stream it builds itself (a red ball drawn through the
stereo rig, jittered tool poses; no simulator), and `VM_STREAM=rec/seed0 python -m unittest discover -s vantage/tests -p test_visuomotor.py`
replays a real recording as well.

## What was measured

Measured privately with this controller version: 11 of 12 fresh centre-ring seeds succeeded (the oracle succeeded on the same 12 under
the same criteria); an injected missed pick was recovered by re-picking. On the other target rings (seeds 300-302, three per ring, not a rate)
the oracle succeeded 3/3 on each of rings 7, 9, 10, 11 and 12, while the controller found 3/3 on rings 9, 11 and 7 (after a fallback ring
detector), 1/3 on ring 12 and 0/3 on ring 10 (ring not found or lost after threading). The one failing centre-ring episode of the current controller (seed 200) lost its grip during the sweep. Of the far-row failures, one stalled after threading
and one lost the needle before the right regrasp. A possible cause is that the oracle advances only when the weld-held needle has caught up with the tool
(a gate this controller lacks, since it has no frame-rate estimate of the lag); that explanation was not tested.

Known limits: the rendering is clean (no smoke, glare, blood or lens distortion), calibration and encoders are perfect, the stereo baseline is
about five times a clinical endoscope's, the rings are measured once and assumed static, and a dropped needle ends the episode. The
controller was not run on the viewpoint-varied dataset images.

## What the tests cover

`vantage/tests/test_visuomotor.py`: the import and sandbox contract, a blind controller (black images) stopping without acting, the stereo
rig (projection, rays, triangulation, disparity), the needle arc priors, ball detection, colour rules, needle fitting from a synthetic mask
(under 1 mm real, 3 degrees), arc presence scoring, held-needle transforms, grasp frames and the controller's interface, and the replay of an observation stream through a fresh controller process (a synthetic stream always, a real
recording with `VM_STREAM`). Not covered: a full episode (needs Isaac Sim) and ring detection on rendered frames.
