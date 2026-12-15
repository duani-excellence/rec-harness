"""External control: execute the original public run_episode, and compare every sampled state."""
from recoverability.native.long_horizon.episode import run_episode
from tower_lab import HERE, CFG,records,read,sha,save
from pathlib import Path
import json
from time import perf_counter

def main():
    dest=HERE/'native_control'
    if dest.exists():raise FileExistsError(dest)
    control=run_episode('ordered_tower',11031,'baseline',CFG,dest)
    row=read(HERE/'runs/pilot/p00/result.json')
    path=dest/'trajectories'/control['episode_id']
    physics=records(path/'physics.jsonl.gz')
    def commands(p):
        return [{k:v for k,v in json.loads(s).items() if k!='id'} for s in p.read_text().splitlines()]
    left=commands(path/'actions.jsonl')
    right=commands(HERE/'runs/pilot/p00/trajectories/trial/actions.jsonl')
    assert left==right and sha(physics)==row['physics']
    assert control['metrics']==row['score']['metrics'] and control['success']==row['score']['success']
    save(dest/'native_equivalence.json',dict(episode=control['episode_id'],success=control['success'],
        total_physical_samples=len(physics),actions=control['actions'],physics_hash=sha(physics),commands_hash=sha(left),
        identical_call_arguments_and_receipts=True,identical_physical_samples=True,identical_score=True,extra_physical_rollouts=1,
        duration=control['wall_seconds'],simulation_seconds=control['simulation_seconds']))
if __name__=='__main__':main()
