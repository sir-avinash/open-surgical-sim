"""Record actual Newton-integrated task states to an Isaac-readable USD stage."""
from pathlib import Path
import json
from surgical_sim.envs.needle_reach import NeedleReach
from newton.viewer import ViewerUSD

def main():
    out=Path('runs/surrol/needle-reach');out.mkdir(parents=True,exist_ok=True)
    env=NeedleReach(seed=0);obs=env._get_obs()
    viewer=ViewerUSD(str(out/'trajectory.usda'),fps=5,num_frames=51)
    viewer.set_model(env.robot.model)
    trajectory=[]
    for frame in range(51):
        viewer.begin_frame(frame*.2);viewer.log_state(env.robot.state);viewer.end_frame()
        trajectory.append({'frame':frame,'tip':obs['achieved_goal'].tolist(),'goal':obs['desired_goal'].tolist(),
                           'success':bool(env._is_success(obs['achieved_goal'],obs['desired_goal']))})
        if trajectory[-1]['success'] or frame==50:break
        obs,_,done,_=env.step(env.get_oracle_action(obs))
        if done:break
    viewer.close()
    (out/'recording.json').write_text(json.dumps({'success':trajectory[-1]['success'],'trajectory':trajectory},indent=2)+'\n')
    assert trajectory[-1]['success']
    env.close()
if __name__=='__main__':main()
