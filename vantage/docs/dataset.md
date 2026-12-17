# Viewpoint-variation dataset

The dataset pipeline turns the oracle episodes of the seven tasks into multi-view image data with exact labels: one physics rollout per
episode, then K = 10 fixed cameras rendered from that same stored trajectory, with physical, visual and camera randomization drawn per
episode. Frames are 256x256 RGB at 10 Hz (the oracles decide at 5 Hz, so each command covers two frames); every episode has
`T = 2 * actions + 1` frames.

![Seven tasks by ten viewpoints at one time step](media/dataset_grid_ep0_t10.png)

*One episode of each task seen from its ten cameras at one time step (10% of the timeline of the grid video, 6.7 s). The last two columns (outlined) are
drawn from the held-out viewpoint region. Labels at the left give the strict success flag of that episode: here the BiPeg episode failed.*

![Multi-view grid video](media/dataset_grid_ep0.gif)

*The same grid in motion: seconds 2 to 12 of the 67-second grid video, 6 frames per second instead of the native 10, not sped up.*

## Files

| file | contents |
| --- | --- |
| `{task}.h5` | one file per task: flat time axis `N`, episodes delimited by `ep_offset` / `ep_len`, images and labels |
| `{task}_eval.h5` | test-split episodes only: depth per camera (float16 metres, 0 where infinite), manipulated-object positions |
| `index.parquet` | one row per (task, episode, camera, start frame) with split, held-out flag and the number of future frames |
| `splits.json` | per task the episode table (source file, seed, split, length, held-out cameras) and the held-out camera descriptors |
| `decomp/{task}/pixels_cam{k}.npy` | uint8 channels-first copy of every camera column, memory-mapped by the loader; `meta.json` lists the shapes |

## Conventions

* Time 10 Hz; `timestamp` starts at 0 in every episode and has 0.1 s spacing; `progress = t / (ep_len - 1)`.
* Lengths are millimetres at real instrument scale (simulator length / 5 x 1000). The world frame is the simulator's (z up).
* Rotations are quaternions `x y z w`; rotation deltas are rotation vectors in degrees.
* Camera frame: OpenCV (x right, y down, z forward). `cam_world_from_cam` is the 4x4 camera-to-world matrix with translation in real mm.
  Intrinsics `[[f, 0, 128], [0, f, 128], [0, 0, 1]]` in pixels with `f = 128 / tan(vfov / 2)`.
* A tool is one PSM arm; its pose is its `tool_tip_link` frame. Tasks have one tool (peg, needlepick, pickplace) or two (bipeg, regrasp,
  rings, grape); loaders pad to the largest tool count and return a `tool_mask`.

## `{task}.h5` columns (N frames, E episodes, K cameras, n tools, J = 6 arm joints)

| dataset | shape, dtype | meaning |
| --- | --- | --- |
| `pixels_cam{k}` | (N, 256, 256, 3) uint8, gzip level 1, one frame per chunk | RGB of camera k; row i is the same physical instant in every camera |
| `ep_offset`, `ep_len` | (E,) | episode boundaries on the flat axis |
| `timestamp`, `progress` | (N,) float32 | seconds from the episode start, fraction of the episode |
| `success` | (N,) bool | the task's own predicate at the latest action boundary |
| `tool_pose_world` | (N, n, 7) float64 | tip pose in the world frame (mm, quaternion) |
| `tool_pose_cam{k}` | (N, n, 7) float64 | the same pose in camera k's frame |
| `gripper_state`, `gripper_target` | (N, n) float32 | measured jaw opening and commanded target, degrees |
| `action_world`, `action_cam{k}`, `action` | (N, 7n) float64 | per tool `[dx dy dz (mm), rx ry rz (rotation vector, degrees), gripper target]`: the true pose change from frame t to t+1 in the world / camera-k frame; `action` is a hard link to `action_cam0`; zero on the last frame |
| `action_valid` | (N,) bool | false on the last frame of each episode |
| `action_exec` | (N, 5n) float32 | the oracle's raw command, repeated on its two frames |
| `tool_joints`, `tool_jac` | (N, n, 6), (N, n, 6, 6) | measured arm joints (rad) and the world-frame Jacobian of `[position mm, rotation degrees]`, used by the load-time noise |
| `noise_joint_offset`, `noise_joint_jitter`, `noise_cam_offset`, `noise_cam_jitter` | per episode / per frame | stored draws (degrees): offsets uniform in +-0.5, jitter normal with std 0.175 truncated at 0.35 |
| `cam_intrinsics`, `cam_world_from_cam`, `cam_descriptor`, `cam_heldout` | (E, K, ...) | per-episode fixed cameras; descriptor = `[azimuth deg, elevation deg, distance mm, vfov deg, azimuth relative to the task's reference view, held-out flag]` |
| `ep_task_id`, `ep_seed`, `ep_scale`, `ep_split` | (E,) | registry index, environment seed, sim/real length scale, 0 train / 1 val / 2 test |
| `ep_target_ring` | (E,) int16 | NeedleRings target ring id (7 to 12), -1 for the other tasks |
| `ep_success_strict`, `ep_success_first_t` | (E,) | strict success (below) and the first frame at which the task predicate held (-1 never) |
| `ep_causality_flag`, `ep_oracle` | (E,) bytes | what holds the objects (never empty) and the oracle class |
| `ep_rand_json`, `ep_meta_json` | (E,) variable-length utf-8 | the realised randomization draw; timing, strict-meter numbers, failure causes |
| `action_stats/{mean,std}_{cam,world}` | (7n,) | statistics over the train split's valid actions; std floored at 1e-3 |

The file also carries attributes `task`, `n_tools`, `n_cams`, `n_joints`, `fps` and `schema`. Task registry order (`ep_task_id`):
peg, bipeg, needlepick, regrasp, pickplace, rings, grape (`vantage.dataset.config.TASKS`).

**Strict success.** For peg, bipeg and pickplace it is Rule C ([oracles-and-validation.md](oracles-and-validation.md)). For the other four
tasks it is the task predicate. Failed episodes are kept and flagged. The causality flag is stored per episode: six tasks are
weld-assisted (caps 10 or 20) and `grape` is `HIDDEN_ACTUATOR_BY_RULE`; see `vantage.dataset.config.CAUSALITY`.

## Randomization

Drawn per episode from `default_rng([salt, seed, draw_id, task])`, never from the environment's own generator, so a task seed keeps
its meaning. All numbers are in `vantage/dataset/config.py`.

| factor | range |
| --- | --- |
| effective sliding-friction scale of every contact pair (rigid tasks) | log-uniform 0.7 to 1.4 (each geom is scaled by the square root: the contact solver multiplies the two geoms' values) |
| mass and inertia scale of the manipulated objects (not the rings needle) | uniform 0.8 to 1.25 |
| grape stiffness scale / damping scale | log-uniform 0.7 to 1.4 / 0.5 to 2 |
| tool start | two physically executed pre-roll actions, each axis uniform in +-0.4 action units (up to 8 mm real in total) |
| key light | azimuth 0-360, elevation 35-80 degrees, power x0.6-1.6, colour temperature 3500-7500 K; ambient dome x0.5-1.5 per wave |
| table surface and texture | black, gray, teal or navy with seeded jitter; none / checker / noise texture |
| pale objects | random hue and saturation with luminance kept; tools stay dark steel |
| target ring (NeedleRings) | `target_ring='random'`: seeded choice among the six rings, logged per episode (`ep_target_ring`, `ep_meta_json`); the handover and the end pose of the oracle are the same for every target ring (known limit), only the needle's passage differs |
| cameras | per task a region of the descriptor (azimuth relative to the task's reference view, elevation, vertical fov, back-off): azimuth +-90 degrees (needlepick 30 to 210, regrasp 90 to 270), elevation 20 to 75 (pickplace and rings 20 to 65), fov 28 to 68, back-off 1.0 to 1.4 times the closest distance that keeps the whole episode in frame, extended where an arm is in the way |

Camera rules: the eye keeps 100 mm from the PSM links and 30 mm from any other shape; the view segment keeps 6 mm from non-arm shapes;
the tracked-point box covers at least 4% of the image; needle wires must project to at least 1.2 px; every camera of an episode differs from the others by at least 0.5 degrees of
fov and 0.12 in the normalised descriptor, so no two cameras share intrinsics or extrinsics. The eight training cameras of an episode are stratified: azimuth, elevation and fov are each
split into eight strata and every camera takes one stratum per axis, so the spread of an episode does not depend on luck (a stratum that no admissible camera can realise is redrawn
from the whole region after 30 tries and logged as `stratum_fallback`). Six held-out viewpoint descriptors per task are chosen by farthest-point selection in the task's
region before any generation, inside the region inset by half the held-out radius so that no jitter needs clipping; the last two camera slots of every episode are drawn near two
distinct ones (`cam_heldout`). For NeedleRings every camera must also keep the red target ball in frame and clear of the arm chains in 90% of the sampled frames, and the framing covers all six rings
(padding only the target ring would let the viewpoint reveal it).

Appearance rules: the key light is redrawn until a reference card is exposed. Object contrast is judged on rendered pixels (below), not on albedo.

**Contrast rule (V2).** A probe render with instance ids measures, for every critical object (everything but the static scene, the tools and the table or board), the CIELAB distance (CIE76, D65) between
its mean colour and that of each neighbour id in a 4 px ring around its mask (one pixel gap, tool pixels excluded). A neighbour group passes with a distance of at least 15 or a ratio of
(linear luminance + 0.01) of at least 1.5. A clone is accepted when every critical object passes in 95% of its measurable samples (mask of at least 20 px) over four probe frames and all ten cameras; otherwise the table surface and the
recoloured roles are redrawn (deterministic from the seed, at most eight redraws) and the clone is rebuilt. The check V2 applies the same measure to the marker pass and requires 90%.
The truncated distribution is reported by `validate-rules` (redraw counts per episode).

**Friction.** The solver's contact friction is the product of the two geoms' sliding friction, capped at 10. Scaling every geom by `s` therefore acts as `s^2`; the generator scales every geom by `sqrt(s)`, and
R1 compares the squared geom ratio with the drawn scale.

## Registered criteria (second dataset round)

The criteria below were written down before the data they judge were generated and are not changed afterwards; a deviation is reported next to its result.

| check | criterion |
| --- | --- |
| C1 viewpoint spread, per task over its cameras of all episodes | azimuth >= 120, elevation >= 30, vertical fov >= 25 degrees (distance spread is reported, not judged) |
| C2, G3, L2, P1, R1, R3, R4 | as in `config.THRESHOLDS`; R1 compares the squared geom friction ratio with the drawn scale |
| R2 coverage of each randomization range >= 0.6 | judged on the full dataset only (two draws cannot cover a range) |
| S1 strict oracle success >= 0.90 per task | per task over 12 seeds; Wilson 95% intervals reported; failed episodes stay in the data, flagged |
| V2 pixel contrast | every critical object in >= 0.90 of its visible marker-pass samples (rule above); generation accepts a clone at 0.95 over four probe frames |
| V3 target ball (NeedleRings) | the red ball is visible in >= 0.85 of the marker-pass frames of every camera (mask >= max(8 px, 0.5 x its projected disc)); a probe render replaces cameras that lose it |
| T1 target ring | at least four distinct rings among the NeedleRings episodes of a dataset of eight or more episodes |
| F4 | no two views of a group share intrinsics or extrinsics (unchanged) |
| F5 | registered form (peak worker RSS < 1.5 GiB) with the amended overhead criterion reported next to it (unchanged) |
| G1 | median <= 1.0 px and 95th percentile <= 2.5 px per camera with >= 5 unoccluded marker matches (unchanged) |

Thin objects (needle wires, whose mask keeps less than a quarter of its pixels after a one-pixel erosion) are judged by the half of their pixels farthest from the neighbour colour, because the anti-aliased mean of a wire understates its contrast.

## Generate

The tools read and write under `$VANTAGE_DATA_ROOT` (default `./data`): `generate` writes `raw/`, `assemble` reads `raw/episodes/*` and writes `ds/`,
`synthetic` writes `synthetic/`, `grid` writes `grid/`, and the validators read `ds/` or `raw/`. Every default can be overridden with `--out` / `--dataset-dir` / `--raw`.

Needs Isaac Sim for the render stage (one process renders one "wave": episode `e` of every requested task, ten cameras each, in one stage).
Export `OMNI_KIT_ACCEPT_EULA=YES` after accepting NVIDIA's licence and preload NCCL as `scripts/run_surrol.sh` does.

```bash
python -m vantage generate --ep 0 --out raw --seed-base 2000 --fixes default --scene-rules --markers          # one wave, all seven tasks
python -m vantage generate --ep 0 --tasks peg,needlepick --out raw_det --physics-only --fixes default --seed-base 2000   # CPU: physics and labels only
python -m vantage assemble --out ds --task peg=raw/episodes/peg --task bipeg=raw/episodes/bipeg \
    --task needlepick=raw/episodes/needlepick --task regrasp=raw/episodes/regrasp --task pickplace=raw/episodes/pickplace \
    --task rings=raw/episodes/rings --task grape=raw/episodes/grape                                              # h5 + index + splits + decomp/
```

Episode `e` uses seed `seed_base + e`; episodes 0-7 are train, 8-9 val, 10-11 test (`config.SPLIT`). `--fixes default` turns on the harness
options that were needed to keep the oracles inside their working range under randomization (slower lifts for pickplace and needlepick,
a closed-loop wrist trim and stop-at-first-success for regrasp, a closed-loop tear for grape, a handover stall rule for bipeg, containment of
diverged grape rollouts); `--fixes none` runs the oracles unchanged. A render stage needs about 4 GB of GPU memory per process and renders
roughly 10 images per second per process on one GPU; `generate_toy_dataset.gpu_gate` limits the number of concurrent render stages.

### A dataset without a simulator

```bash
python -m vantage synthetic --out syn --keep-episodes syn_eps     # two tasks, ten episodes, analytic kinematics, no physics or rendering
```

The synthetic data have the real file layout and are what the loader tests use; pixel content is a gradient with a per-frame signature.

## Read

```python
import numpy as np
from vantage.dataset.loader import VantageDataset, make_loader, KeySampler, PhotometricAug, crop_with_intrinsics

ds = VantageDataset('syn', tasks=['SynthTwo'], split='train', W=10, context=4, views=2, noise=False)
item = ds.get(ds.draw_key(np.random.default_rng(0)))
print(item['future'].shape, item['action_cam'].shape, item['intrinsics'].shape)     # (2, 10, 3, 256, 256) (2, 10, 14) (2, 3, 3)

loader = make_loader(ds, batch_size=8, num_samples=64, num_workers=2)               # low-memory path: frames read straight into shared memory
batch = next(iter(loader))
batch = PhotometricAug().apply_to_batch(batch)                                      # brightness, contrast, saturation, gamma, noise; no flips
```

* **Sampling unit** `(task, episode, camera, start t)`, drawn task-first (uniform over tasks), then episode, camera and `t`. `require_full`
  (default True) keeps only starts that have all `W` future frames; with False, starts go up to `ep_len - 2` and the item carries a
  validity mask (`future_valid`, `action_valid`); frames past the end repeat the last frame and are masked.
* **Item**: `context` (C frames, with `context_pad` where frame 0 was repeated), `future` (W frames), `intrinsics`, `cam_world_from_cam`,
  `cam_descriptor`, `tool_pose_cam` / `tool_pose_world` at the context frames, the normalised `action_cam` chunk and `action_world`,
  `timestamps`, `progress`, `gripper_state`, `tool_mask`. `views=M` stacks M cameras of the same (episode, t) with per-camera labels
  and one world action chunk.
* **Splits**: `train`, `val`, `test_ep` (test episodes, training cameras), `test_cam` (train and val episodes, held-out cameras),
  `test_ep_cam`, and `all` for debugging.
* **Noise**: `noise=True` applies the stored draws to the state labels only (joints, tool pose through the stored Jacobian, camera
  orientation about its optical centre); pixels and action targets stay clean, and the clean labels remain available as `*_clean`.
* **Crops** keep labels consistent: `crop_with_intrinsics` moves the principal point (and the focal length when resizing).
* `to_trajectory_dataset` adapts one camera to LeWAM's `TrajectoryDataset`; it needs a checkout of
  [LeWAM](https://github.com/MinghaoFu/lewam) and `LEWAM_ROOT` pointing at it, and raises an explanatory error otherwise.

## Validate

```bash
python -m vantage validate --dataset-dir ds --episodes-dir raw/episodes --skip-bench --out format.json      # F1-F12: storage, labels, loader
python -m vantage validate-raw --raw raw --raw-det raw_det --markers-dir raw/markers --out checks.json       # viewpoints, randomization, determinism, success, contrast
python -m vantage validate-geometry --dataset-dir raw --out geometry.json                                     # camera labels against rendered tool-tip markers
python -m vantage validate-rules --raw raw --out rules.json                                                   # clearance, contrast and exposure rules
python -m vantage grid --dataset-dir ds --out-dir grid --ep 0                                                 # the grid video, stills and contact sheets
```

`validate` covers: F1 round trip of pixels and labels, F2 camera labels and cumulative replay of stored actions, F3 window clamping, F4
multi-view groups, F5 loader throughput and memory (minutes; `--skip-bench` leaves it out), F6 LeWAM adapter (skipped without `LEWAM_ROOT`),
F7 decompressed copy, F8 index, F9 load-time noise, F10 sampler, F11 augmentation and crops, F12 split leakage. `--synthetic` enables the
analytic-kinematics part of F9 for a dataset made by `python -m vantage synthetic`. The marker renders for `validate-geometry` come from
`generate --markers` (an emissive sphere 3.2 mm ahead of each tool tip, rendered every 5th frame for episodes of 100 frames or more and at a shorter stride below that (`config.marker_stride`: at least about 20 marker frames, every frame under 40), never in dataset frames).

`validate-geometry` judges a camera's tool-tip reprojection (G1: median at most 1.0 px, 95th percentile at most 2.5 px) only when the camera has at
least 5 unoccluded marker matches (`config.G1_MIN_MATCHES`); the thresholds are unchanged. If no camera has that many, G1 reports the verdict
`insufficient_samples` with `pass: null` instead of a fail or a pass. That happened on a 21-frame run when markers were written every 5th frame:
5 marker frames per camera leave at most 5 matches per tool, and occlusion removes some (in a 5-frame truncation of real marker renders 27 of 40
cameras fell below 5 matches, against 3 of 40 on the full 22 to 34 marker frames). Short episodes now get a shorter stride.

## What was measured

Measured privately on a 56-episode confirmation run (8 waves of fresh seeds 2000-2011 x 7 tasks x 10 cameras = 141,900 images; this
repository ships no data):

* Oracle success under randomization (strict flag, 12 seeds per task, measured with `--fixes default`, i.e. the harness options on; with n = 12 every 95% interval is wide, 0.47-1.00 or more): peg 12/12,
  bipeg 10/12, needlepick 9/12, regrasp 12/12, pickplace 12/12, rings 10/12, grape 12/12. **Three tasks stay below the 90% gate.**
  Failures: bipeg at the handover confirmation; needlepick lift stalls at friction scales of 0.75-0.79 and one episode beyond the horizon;
  rings at the lowest friction draws. The grape soft body diverged on two of the 12 development seeds (contained: the episode is truncated and flagged,
  not fixed).
* Storage and loader checks F1-F3 and F6-F12 pass; F4 fails on 10 of 1000 groups (two held-out cameras of three pickplace episodes share a
  clamped field of view); F5 meets its throughput expectation (1662 and 1936 samples/s at four workers) and passes its memory criterion only
  in the amended form (overhead above the batch payload): for 4 views x 50 frames the streaming loader holds 0.37 GiB above its 1.27 GiB
  batch payload, where the default loader needs 4.97 GiB per worker.
* Geometry: tool-tip reprojection median at most 1.0 px in 95.9% of the cameras that had at least five unoccluded marker matches (those are
  90.2% of all cameras), p95 within 2.5 px in 88.2% of them, worst camera median 1.89 px; triangulation from at least three cameras 0.94 mm median
  (worst file). The registered per-camera rule is not met everywhere.
* Known weaknesses: contrast of fixed-colour objects (rings, the target ball and some pick-and-place objects) against randomized tables is not
  guaranteed; the ambient light is one value per wave; cameras can still sit against an ECM link (only up to 160 vertices per arm link are
  tested); the regrasp row is the hardest to see (a 1.2-1.6 px wire); optical flow is not produced; physics runs sequentially inside a
  wave and the weld-assisted and proxy flags above apply to every episode.

## A small real run through the whole pipeline

To check the tools together on real renders, one run used all seven tasks, episodes 0 (train split) and 10 (test split), four cameras each
(two training cameras and the two held-out slots), seed base 2000, with the harness options on:

```bash
python -m vantage generate --ep 0  --k 4 --out raw --seed-base 2000 --fixes default --scene-rules --markers
python -m vantage generate --ep 10 --k 4 --out raw --seed-base 2000 --fixes default --scene-rules --markers      # a second process, at the same time
python -m vantage generate --ep 0  --k 4 --out raw_det --physics-only --fixes default --seed-base 2000          # determinism re-run
python -m vantage assemble --out ds --task peg=raw/episodes/peg ...                                          # as above
python -m vantage validate-raw --raw raw --raw-det raw_det --markers-dir raw/markers --out checks.json
python -m vantage validate-geometry --dataset-dir raw --out geometry.json
python -m vantage validate-rules --raw raw --out rules.json
LEWAM_ROOT=<LeWAM checkout> python -m vantage validate --dataset-dir ds --episodes-dir raw/episodes --out format.json
```

It produced 14 episodes (1,579 frames in the episode-0 wave and 1,867 in the episode-10 wave, 13,784 images; wave of episode 0: 831 s with 204 s of rendering at 31 images/s, wave of
episode 10: 1,164 s with 385 s at 19 images/s while the other wave rendered), 4.3 GB of raw files and a 3.7 GB dataset with its decompressed copy.
Two episodes per task are not a rate: every verdict below is a statement about these 14 episodes, and the checks that need a spread of draws or a
validation episode are expected to fail or to report empty splits.

| check | verdict | numbers |
| --- | --- | --- |
| P1 plumbing, L2 fixed cameras, C2 box fraction, G3 labels in frame, R1 readback, R3 distinct draws | pass | |
| R4 determinism (physics-only re-run of episode 0) | pass | world labels bitwise equal for all seven tasks |
| S1 strict success per task (needs 2 of 2) | fail | peg, needlepick, regrasp, pickplace, rings, grape 2/2; bipeg 1/2 (episode 0 aborted at the handover confirmation, the failure the status table lists) |
| C1 viewpoint spread (azimuth 60, elevation 20, field of view 10 degrees) | fail | four cameras cannot always span it: regrasp elevation 11.9, pickplace azimuth 47.0 and field of view 8.1 degrees |
| R2 coverage of each randomization range (60%) | fail | two draws cover 1% to 77% of a range |
| V2 contrast of recoloured and fixed-colour objects (90% of visible frames) | fail | fixed-colour bipeg and rings objects against the drawn table, as listed under known weaknesses |
| validate-rules (eye, view segment, chain clearance, needle width, contrast, exposure) | pass | all seven rules |
| G1 tool-tip reprojection | fail | 53 of 56 cameras had at least 5 matches; median at most 1.0 px in 51 of 53, 95th percentile at most 2.5 px in 49 of 53; worst camera 1.42 and 4.06 px |
| G2 triangulation (3.0 mm) | pass | worst file median 0.72 mm |
| G3 tool in view (0.95) | pass | 1.0 |
| F1-F3, F6-F12 | pass | F6 (LeWAM adapter, two cameras, both frame sources) ran against a LeWAM checkout |
| F4 multi-view groups | fail | 70 of 1000 groups: the two held-out cameras of the pickplace episode 0 share the clamped 35 degree field of view, so two views have identical intrinsics |
| F5 loader (registered thresholds) | fail | streaming loader 1,960 samples/s with 4 workers (at least 150 expected) but 1.56 GiB peak worker memory against the registered 1.5 GiB; with the amendment (memory above the batch payload) 0.30 GiB, which passes; the default loader needs 2.33 GiB above its payload and does not |

The throughput of F5 is an upper bound for a dataset this small, which the page cache holds. The run also found three defects in the tools, now
fixed: F7 raised on a dataset with fewer than 200 frames, F12 raised when the dataset has no validation episode (and any raising check lost the
whole report), and the grid tool raised on its default contact-sheet episodes. Noted but not changed: the noise table texture is not seamless
at the left edge, because the cubic resize that builds it mirrors at the border.
