# Oracles and validation

The oracles are closed-loop scripts that read simulator state and command the tools through the same action interface a learned policy
would use. This page explains what the strict checks mean, what each one can and cannot show, and how to run them.

## Weld-assisted grasps and the strict grip

The simulator holds objects with a force-capped weld (`BoundedWeld`) that forms once the jaws have touched an object. In the stock
environments the weld stays until no jaw touches at all, and it is tested once per 48-tick action, so a weld rather than the jaws can carry
the object. `vantage.tasks.strict_grip` gates the weld on every physics tick:

* it forms only when **both** jaws of the gripping arm are in strict contact with the object (contact distance at most 0.2 mm real, the engine's
  collision margin) and the jaw command is closing;
* it drops (and its cap becomes zero) when either jaw has had no strict contact for `GRACE = 3` ticks in a row;
* a cap of zero creates no weld at all (jaw friction only).

`make_peg`, `make_bipeg` and `make_pickplace` build the three rigid tasks with this gate (`cap=10` by default). Measured privately,
caps of 10 and 20 gave identical outcomes (Peg 24/24 at cap 10; BiPeg and PickAndPlace 11/12 at both), so 10 is the lowest cap that works among
the values tried (20, 10, 5, 2, 0; nothing between 5 and 10 was tested). Caps of 5 and below dropped objects or failed the meter on some seeds, and a
cap of 0 (friction only) held the object on only part of the seeds. All the shipped grasps therefore remain **weld-assisted**; the
strict grip only guarantees that the jaws are touching the object while the weld acts.

## Rule C: success after release

For `peg`, `bipeg` and `pickplace` the episode continues after the oracle's release and retreat, and success is judged on the last four
actions: no weld active, no instrument contact on the object, the env success predicate true, the object steady (24-tick windowed speed
below the smaller of the task limit and the meter threshold, angular speed below its limit) and seated (peg within 0.6 mm of its seat, bipeg
within 0.7 mm, pickplace resting on its plate within 2 mm). BiPeg additionally needs the handover to have been confirmed and the oracle to
have reached `done`. Run it with `python -m vantage episode --task peg --strict` or call `vantage.validation.rigid_strict.run_episode`.

The driver also records a carry-drop check (fewer than both jaws on the object for 24 consecutive ticks while the oracle still holds
it) and release metrics (height and speed at release, tool-versus-environment penetration during the retreat).

The judgement itself is `vantage.validation.rule_c`: pure functions over the per-action and per-tick traces (`rule_c`, `action_ok`,
`carry_loss_runs`, `retreat_penetration`), unit-tested with crafted traces at each threshold. Release height and speed are recorded, not
gated: only the seated height after the release enters the verdict. The same split holds for the task predicates (`centre_ok`,
`handover_ok`, `v3_ok`, `strip_ok`) and the weld-formation decisions of the strict grips (`may_form`, `bipeg_forms`, `gate_height`); the
oracle phase machines are tested with scripted stub observations.

## The causality meter

`vantage.validation.causality_meter.Meter` hooks the robot's step and, for every non-instrument body and every physics tick, records its speed,
the contact force from any instrument, the geometric gap to the nearest instrument geometry, active welds and body-body contacts. `summarize`
then classifies every moving tick:

| class | meaning |
| --- | --- |
| `GRIP_CAUSED_weld` | an instrument touches the body and a weld is active |
| `GRIP_CAUSED` | an instrument touches the body, no weld |
| `WELD_ONLY` | a weld moves the body with no instrument contact (counted as uncaused) |
| `CHAINED` | no direct contact, but touching a caused body or within the settle window (47 ticks) of a cause |
| `UNCAUSED` | none of the above |

Speed thresholds are five times the largest resting-body speed measured over 50 idle ticks, per task (`THRESHOLDS`). An episode passes the meter
when `UNCAUSED + WELD_ONLY` is zero. A pass says that no object moved without an instrument touching it; it does not say the jaws, rather
than a weld, carried it.

## Contact and penetration meters

* `vantage.validation.contact_meter.ContactMeter`: per tick, the contact depth between tool geometry and support surfaces (table, tray, pad,
  ground) from the engine's contact list, and the geometric clearance of the lowest vertex of every tool shape above the support top. Depths
  are in simulator units; real size is sim / 5.
* `vantage.validation.bipeg_meter`: signed distances between tool parts and the block, pegs, board and the other arm, using a GJK
  `convex_distance` where the engine's own distance query returns zero for non-touching boxes.
* `vantage.validation.penetration_meter`: `sd_box`, the signed distance from points to a jaw collision box, used by the GrapePeel meter.
* `vantage.validation.camera_checks`: the angle between each tool's shaft or jaw axis and the camera's viewing direction; an oracle
  demonstration passes when no tool points more than 90 degrees toward the viewer.

## NeedleRings strict checks

`python -m vantage.scripts.check_needle_rings_targets --ring 9 --seeds 0,1,2 --out out.json` runs episodes with a chosen target ring (`--ring
random` uses the seeded choice) and passes an episode only when the success predicate holds **and** the ball and goal sit on the requested ring,
the needle passed through that ring's opening, contact depth is zero for tool-tool, needle-ring, tool-ring and tool-table pairs, analytic
needle-ring penetration is zero, tool clearance is at least 3 mm real and tip-up is within 10 degrees. The task's own predicate has no passage
or contact term, so use this check, not the predicate alone, when you claim a threading success.

## Oracle gate

The gate used for every task is "run the oracle on a set of seeds, count successes under the task's predicate (Rule C for the three rigid
tasks), and report failures with their cause". Use `python -m vantage episode --task T --seeds 0-11 --out gate.json` to reproduce it on the CPU
(`grape` needs CUDA). Treat counts from a dozen seeds as coarse: a perfect 12/12 only excludes a true success rate below about 76%
at 95% confidence.

## Tests

```bash
python -m unittest discover -s vantage/tests            # fast CPU suite
VANTAGE_SLOW=1 python -m unittest discover -s vantage/tests -p test_episode_smoke.py     # one oracle episode per task (minutes)
```

The slow tests run one seed-0 oracle episode per task (CPU, GrapePeel needs CUDA) and a Rule C run of `peg` and `pickplace`.
