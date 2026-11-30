"""Run measured phases only after their upstream, pre-specified selection is complete."""
from pathlib import Path
import subprocess, sys, os
ROOT=Path(__file__).resolve().parent
env=os.environ.copy()
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    env[k]="1"
temp=ROOT/"runtime_tmp";temp.mkdir(exist_ok=True);env["TMPDIR"]=str(temp)
def run(args):
    print("Starting",*args,flush=True)
    subprocess.run([sys.executable,"-u",*args],cwd=ROOT,env=env,check=True)
if __name__=="__main__":
    if not (ROOT/"design/nomination.json").exists():
        run(["pilot.py"])
    run(["measured.py","measured"])
    run(["analysis.py","primary"])
    run(["measured.py","budget"])
    run(["shop.py"])
    run(["ablations.py"])
    run(["matched.py","run"])
    run(["repeat_control.py"])
    run(["postprocess.py"])
    print("Experiments, statistical tables and physical replays completed",flush=True)
