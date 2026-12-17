# Tasks

Seven tasks ship with `vantage`. Each is a Gymnasium-style environment built on `surgical_sim`, driven by a closed-loop scripted oracle, and
registered in `vantage.tasks.registry` under a short name.

| name | class | arms | what happens |
| --- | --- | --- | --- |
| `peg` | `PegTransfer` with a strict grip | 1 | lift a block off its peg, carry it, seat it on the target peg, release, retreat |
| `bipeg` | `BiPegTransferFar` | 2 | pick a block with one arm, hand it to the other arm, seat it on a peg that only the second arm can reach |
| `needlepick` | `NeedlePickCentre` | 1 | pinch the blunt end of a curved needle, lift it, carry it to the centre of the camera image with the sharp tip up |
| `regrasp` | `NeedleRegraspBluntTipUp` | 2 | hand a needle from one tool to the other, which turns it 90 degrees until the tip points up |
| `pickplace` | `PickAndPlace` with a strict grip | 1 | pick two objects in turn and set them in their pots |
| `rings` | `NeedleRingsRegraspV3` | 2 | grasp a needle, thread it through a chosen ring, hand it over twice, pull it out and present it tip-up |
| `grape` | `GrapePeel` | 2 | peel one pre-cut skin strip off a soft grape held on a skewer (needs a CUDA device) |

Rigid tasks run on CPU physics (Newton with the native MuJoCo solver). Only the video recorders need Isaac Sim, and `grape` additionally
steps its soft body with Newton's VBD solver on a CUDA device.

## Status

Numbers below were measured privately on the oracle episodes of these tasks; this repository ships the code and tests, not the raw runs.
"Causality" says what physically holds and moves the object. A weld-assisted grasp means a force-capped weld between the tool and the object
forms while both jaws touch it and drops when contact is lost; the jaws are in contact, but the weld, not friction, carries the load.

| task | oracle gate (own seeds) | on randomised seeds, development 1000-1011 / fresh 3000-3011 (friction, mass, lights, tool start; measured with the oracle harness options that keep the oracles in range, switched on) | causality | known limits |
| --- | --- | --- | --- | --- |
| `peg` | strict Rule C 24/24 seeds | 12/12, 12/12 | weld-assisted, strict gated weld, cap 10 | a few seeds release the block 1 mm above its seat |
| `bipeg` | 11/12 (one seed aborts at the handover confirmation gate) | 9/12, 11/12 (failures at the handover confirmation at friction scales of 1.2 and above, at the receiver weld, and in the strict causality check) | weld-assisted, cap 10; the receiver weld is not guaranteed to form before the giver's ends (3 of 12 seeds) | 20/24 on the 24 randomised seeds: below the 90% gate |
| `needlepick` | 36/36 (flat, arched and random needle poses, 12 each) | 12/12, 12/12 (a needle that slips out before the weld forms is grasped again) | weld-assisted, cap 20 | none measured |
| `regrasp` | 16/16 | 12/12, 12/12 | weld-assisted, cap 20 | the success predicate flickers at one action boundary on some seeds, so a harness option ends an episode at its first success |
| `pickplace` | strict Rule C 11/12 (one seed has no two-jaw grasp) | 12/12, 11/12 (one low-friction draw fails the strict causality check in the release phase) | weld-assisted, strict gated weld, cap 10 | the lift must be slowed for low friction |
| `rings` | 24/24 centre-ring seeds; every one of the six target rings 3/3 | 12/12, 12/12 (random target ring) | weld-assisted, cap 20 | handover and end pose are the same for every target ring; the oracle failed at needle mass changes of 5% or more on the one seed tested |
| `grape` | 24/24 | 10/12, 10/12 (the soft body diverged in the other two; contained and flagged) | **proxy / hidden actuator by the audit rule**: scripted anchor snaps hold the flap, the seam is released by a scripted tip-gated rule, and there is no flap-jaw collision | the soft body diverges in about one draw in six (6 of 36 over three seed blocks, at stiffness and damping products from 0.36 to 2.2; contained and flagged, not fixed): below the 90% gate |

"Rule C" is the strict success rule described in [oracles-and-validation.md](oracles-and-validation.md). Success for `needlepick`,
`regrasp`, `rings` and `grape` is each task's own predicate.

## Run a scripted episode

```bash
python -m vantage episode --task peg --seed 0
python -m vantage episode --task rings --seed 0 --target-ring random
python -m vantage episode --task bipeg --seed 0 --strict          # Rule C: judged after release and retreat
python -m vantage episode --task pickplace --seeds 0-3 --out result.json
```

Each seed prints one JSON line:

```json
{"task": "needlepick", "title": "NeedlePickCentre", "seed": 0, "steps": 50, "first_success_step": 50, "success": true, "causality": "weld-assisted (cap 20)"}
```

Run times on one CPU core are roughly 20-50 s (`needlepick`, `regrasp`, `peg`, `pickplace`), 100 s (`bipeg`) and several minutes (`rings`).
The first run of a session compiles Warp kernels; set `SURGICAL_SIM_WARP_CACHE` to keep them. The tasks need the downloaded SurRoL task
assets (`python -m scripts.fetch_surrol_assets`, see the simulator's getting-started guide).

## Use a task from Python

```python
from vantage.tasks.registry import make_task

run = make_task('needlepick', seed=0)      # run.env, run.policy, run.max_steps, run.finished
obs = run.reset()
for step in range(run.max_steps):
    obs, reward, done, info = run.env.step(run.policy(obs))
    if info['is_success'] or done:
        break
print(step + 1, info['is_success'])
run.env.close()
```

`make_task(name, seed, strict=True, cap=10., target_ring=None)`: for `peg`, `bipeg` and `pickplace`, `strict=False` builds the stock
environment instead of the gated weld; `target_ring` (`rings` only) is `None`, a ring id from 7 to 12, or `'random'`. The classes can also be
built directly, for example `NeedleRingsRegraspV3(seed, target_ring='random')` from `vantage.tasks.needle_rings_regrasp_v3`.

## Record a video

Recorders start a headless Isaac Sim, run the oracle twice (first without rendering, to fit one fixed camera around the whole episode, then
with rendering) and write an MP4 at one frame per control step. They need a GPU; export `OMNI_KIT_ACCEPT_EULA=YES` after accepting NVIDIA's
licence, and preload NCCL as `scripts/run_surrol.sh` does. If `import torch` fails with an NCCL symbol error, run with `PYTHONNOUSERSITE=1`
(user-site packages can shadow the CUDA wheels).

```bash
python -m vantage.scripts.record_peg_gentle --seed 0 --video peg.mp4
python -m vantage.scripts.record_bipeg_gentle --seed 0 --video bipeg.mp4 --montage bipeg.png
python -m vantage.scripts.record_pick_place_gentle --seed 0 --video pickplace.mp4
python -m vantage.scripts.record_needle_pick_centre --pose flat --seed 0 --video needlepick.mp4 --montage needlepick.png
python -m vantage.scripts.record_needle_regrasp_blunt_tipup --seed 0 --out regrasp.mp4 --marks marks.json
python -m vantage.scripts.record_grape_peel --seed 0 --video grape.mp4
```

NeedleRings with a chosen target ring is recorded in three steps (a framing pass shared by all episodes, one recording per ring, then a
2x2 grid that refuses to include a failed episode):

```bash
python -m vantage.scripts.record_needle_rings_targets points --seeds 0,1,2,5 --out pts.npy
python -m vantage.scripts.record_needle_rings_targets record --seed 0 --camera-points pts.npy --frames frames0 --report r0.json
python -m vantage.scripts.record_needle_rings_targets grid --dirs frames0,frames1,frames2,frames5 --reports r0.json,r1.json,r2.json,r5.json --out grid.mp4 --still still.png
```

Turn a video into a README-sized GIF (two-pass palette; `--speed` above 1 plays faster and should be stated wherever the GIF is shown):

```bash
python -m vantage gif peg.mp4 peg.gif --start 2 --duration 7 --width 400 --fps 5
```

## Per-task notes

**peg.** The stock oracle opens the jaws above the target peg and lets the block fall; `GentlePegOracle` carries the block over the peg,
lowers it, releases only when the simulator says it is seated, leans it away from the jaw that would sweep the peg, opens the jaws
without moving, and retreats straight up. The grip is `strict_grip.make_peg`.

**bipeg.** `BiPegTransferFar` picks as target the peg farthest from the giving arm, outside that arm's workspace, so a handover is required; its jaw command is continuous, so the oracle can open the jaws only as far as needed. The oracle confirms two jaws on the
block before the giver opens. The strict grip forms a weld only after both jaws have touched at three consecutive action boundaries.

**needlepick.** No goal marker: the goal is the point on the camera's optical axis 44 mm above the pad. The needle starts flat, standing
on its tips (`arched`), or random per seed (`NeedlePickCentre(seed, pose='flat'|'arched'|'random')`). Success needs the needle held, 36 mm above the
pad, within 25 px of the image centre and within 15 degrees of tip-up for four consecutive steps.

**regrasp.** Tool 1 hands the needle over, tool 2 rolls it 90 degrees about the jaw axis. Success: held by tool 2, steady, tip within 10
degrees of vertical for five actions (`TIP_UP_MAX_DEG`, `HOLD_STEPS`).

**pickplace.** The strict grip lets an object attach only while both jaws touch it; success is both objects resting in their pots. The lift command is 0.6 by default
(`GentlePickAndPlaceOracle.LIFT_VZ`); lowering it to 0.3 keeps objects in the jaws at low friction.

**rings.** The target ring is marked by a red ball placed above it. Rings 7-9 are blue, 10-12 yellow. `target_ring='random'` draws the ring from
its own seeded stream so a seed's needle jitter is unchanged. The grasps are weld-assisted: the weld forms only while both jaws of a tool
touch the wire. Rings 7 and 10 use a via point for the receiving tool to keep the tools 3 mm apart.

**grape.** The grape is a tetrahedral soft body on a skewer; the skin strip is a pre-cut cloth patch held by breakable welds (a weld breaks when
an edge to a free neighbour exceeds 1.25 times its rest length). The simulator cannot tear skin: the seam is released by a scripted rule that
requires the tool tip to be inside the skin within 6 mm of the seam. The tab is held by pinning flap particles to the jaw tip. These
are the reasons the task is rated as a proxy, not a physical peel.
