"""Online tracking with an on-disk, recoverable numeric history."""
import json
import os
from pathlib import Path
_ACTIVE=None
class Tracker:
    def __init__(self,out,name,recipe):
        global _ACTIVE
        import swanlab
        self.swanlab=swanlab
        self.out=out
        base="https://github.com/Liyikang626/llm_project/blob/"+recipe["commit"]+"/experiments/rope_swa/global_half_alibi_01b/"
        recipe.update(config_link=base+"config.json",launch_link=base+"launch.sbatch")
        self.run=swanlab.init(workspace="liyikang24",project="llm_from_scratch",name=name+"_global-half_"+os.environ["SLURM_JOB_ID"],
            mode="online",on_online_error="offline",config=recipe,log_dir=str(out/"swanlog"))
        (out/"swanlab.json").write_text(json.dumps({"run_id":str(getattr(self.run,"id",None)),"url":str(getattr(self.run,"url",None)),"name":name,"job_id":os.environ["SLURM_JOB_ID"]}))
        _ACTIVE=self
    def log(self,metrics,step):
        clean={k:v for k,v in metrics.items() if isinstance(v,(int,float))}
        self.swanlab.log(clean,step=step)
    def finish(self):
        global _ACTIVE
        self.swanlab.finish()
        _ACTIVE=None
def fail_run():
    if _ACTIVE is not None:
        try:
            _ACTIVE.swanlab.log({"summary/completed":0,"summary/failed":1})
            _ACTIVE.swanlab.finish()
        except Exception:
            pass
