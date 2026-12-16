"""NeedleRings v3 with a chosen target ring: run episodes and apply the strict criteria on top of the env's success predicate.

usage: python -m vantage.scripts.check_needle_rings_targets --ring 9 --seeds 0,1,2 --out out.json      (--ring random uses the seeded choice)
Strict pass = env success AND the red ball / goal sit on the requested ring AND the needle passed through that ring's opening AND
zero tool-tool, needle-ring (any of the 6 rings), tool-ring and tool-table contact depth AND zero analytic needle-ring penetration AND
tool-to-tool clearance >= 3 mm real AND tip-up within 10 deg. (The v3 success predicate alone has no passage or contact term.)
The grasps are weld-assisted: a bounded weld (stock cap 20) forms only while both jaws touch the needle.
"""
import argparse, json, time
import numpy as np

ZERO_CONTACT = ('tool1-tool2', 'needle-ring', 'ring-tool1', 'ring-tool2', 'table-tool1', 'table-tool2')


def verdict(env, success):
    """Strict criteria for the episode `env` has just run."""
    from vantage.tasks.needle_rings_regrasp import RING_IDS, TIP_UP_MAX_DEG
    rep = env.episode_report(); ring = env.target_ring_id()
    ball = env.robot.state.body_q.numpy()[next(iter(env.source_bodies[3].values()))][:3]
    depth = {k: rep['penetration_contact_sim'].get(k, {}).get('max_depth', 0.) for k in ZERO_CONTACT}
    checks = {'success_predicate': bool(success),
              'ball_on_target': bool(np.allclose(ball[:2], RING_IDS[ring], atol=1e-4) and np.allclose(env.goal[:2], RING_IDS[ring], atol=1e-4)),
              'passed_through_target': rep['first_passed_step'] is not None,
              'no_forbidden_contact': all(v == 0. for v in depth.values()),
              'no_needle_ring_penetration': rep['needle_ring_penetration_analytic_sim'] == 0.,
              'tool_clearance_ge_3mm': rep['tool_clearance_sim']['min_mm_real'] >= 3.,
              'tip_up_le_10deg': rep['final']['tip_up_deg'] <= TIP_UP_MAX_DEG}
    return {'ring': ring, 'strict_pass': all(checks.values()), 'checks': checks, 'first_success_step': env.elapsed_steps if success else None,   # v3 predicate; the report's field is the inherited v1 regrasp predicate
           
            'first_passed_step': rep['first_passed_step'], 'min_tool_clearance_mm_real': rep['tool_clearance_sim']['min_mm_real'],
            'tip_up_deg': rep['final']['tip_up_deg'], 'contact_depth_sim': depth,
            'needle_tool_depth_sim': [rep['penetration_contact_sim'].get(f'needle-tool{i}', {}).get('max_depth', 0.) for i in (1, 2)],
            'ball_position': [float(x) for x in ball], 'final_phase': rep['oracle_phase']}


def episode(env, seed):
    obs = env.reset(seed=seed); success = False
    for _ in range(env.max_episode_steps):
        obs, _, done, info = env.step(env.get_oracle_action(obs))
        success = bool(info['is_success'])
        if success or done or env._oracle.phase == 'v3fail': break
    return verdict(env, success)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ring', required=True, help="7..12, 'random' or 'default'"); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--out', required=True)
    o = ap.parse_args()
    from vantage.tasks.needle_rings_regrasp_v3 import NeedleRingsRegraspV3
    target = None if o.ring == 'default' else o.ring if o.ring == 'random' else int(o.ring)
    rows = []
    for seed in map(int, o.seeds.split(',')):
        t0 = time.time(); env = NeedleRingsRegraspV3(seed, target_ring=target)
        row = {'seed': seed, **episode(env, seed), 'seconds': round(time.time() - t0, 1)}; env.close(); rows.append(row)
        json.dump(rows, open(o.out, 'w'), indent=1)
        print('RESULT', row['ring'], seed, row['strict_pass'], row['first_success_step'], round(row['min_tool_clearance_mm_real'], 3), flush=True)


if __name__ == '__main__':
    main()
