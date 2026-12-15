"""Test the native example in fresh processes, including two refused restarts."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(args, root):
    driver = Path(__file__).resolve().with_name("native_pair.py")
    command = [sys.executable,"-I","-B",str(driver),"--database",str(args.database.resolve()),
               "--runtime",str(args.runtime.resolve())]
    if args.petsc:
        command = ["mpiexec","-n","2",*command,"--petsc"]

    def execute(action, case, refuse=False):
        path = root/case
        cmd = [*command,action,"--output",str(path)]
        run = subprocess.run(cmd,cwd=root,timeout=90,capture_output=True,text=True)
        if refuse:
            require(run.returncode != 0 and "Damaged, incompatible or unexpected parent" in run.stderr,
                    "Missing expected refusal. "+run.stderr)
            return
        require(run.returncode == 0,run.stderr)
        result = json.loads(run.stdout)
        require(result["action"] == action and result["clock_s"] == (86400 if action=="start" else 172800),
                "Wrong clock or action")
        head, previous = json.loads((path/"HEAD.json").read_bytes())
        entry = json.loads((path/head["id"]/"manifest.json").read_bytes())
        prev = json.loads((path/previous["id"]/"manifest.json").read_bytes())
        require(head["id"] == result["head"] and entry["parent"] == previous["id"]
                and prev["clock_s"] + 86400 == entry["clock_s"] == result["clock_s"], "Broken history")
        return result

    first = execute("start","split")
    shutil.copytree(root/"split",root/"corrupt")
    bad = root/"corrupt"
    raw = bad/first["head"]/"engine.raw"
    raw.write_bytes(raw.read_bytes()[:-1])
    old = (bad/"HEAD.json").read_bytes()
    execute("resume","corrupt",True)
    require(old == (bad/"HEAD.json").read_bytes(), "Replaced damaged parent")
    resumed = execute("resume","split")
    require(first["head"] == json.loads((root/"split/HEAD.json").read_bytes())[1]["id"], "Wrong day-one parent")
    reopened = execute("verify","split")
    require(resumed == dict(reopened,action="resume",equations=resumed["equations"]), "Reopen changed result")
    execute("resume","split",True)
    control = execute("continuous","control")
    require(control["model"] == first["model"] == resumed["model"], "Mixed models")
    max_diff = {}
    for name in ("concentration_mol_L","calcite_mol","pH"):
        a,b = [np.array([r[name] for r in run["cells"]]) for run in (control,resumed)]
        np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-25)
        max_diff[name] = float(np.max(np.abs(a-b)))
    for run, stock, ph in [(first,1.6043518179441864e-7,9.9183),(resumed,1.4825836165967422e-7,9.91944)]:
        mobile,film = run["cells"]
        require(mobile["calcite_mol"] == 0, "Unexpected mobile solid")
        np.testing.assert_allclose(film["calcite_mol"], stock,rtol=1.e-8,atol=1.e-25)
        np.testing.assert_allclose(film["pH"],ph,rtol=0.,atol=.0001)
    return dict(model=resumed["model"],clock_s=[0,86400,172800],max_abs_restart_delta=max_diff,
                final_cells=resumed["cells"],refused=["corrupt_latest","duplicate_resume"],
                closed_change={k:resumed["final"][k]-v for k,v in resumed["initial"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database","runtime"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--petsc",action="store_true")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    with TemporaryDirectory() as work:
        print(json.dumps(check(args,Path(work)),allow_nan=False,indent=2))


if __name__ == "__main__":
    main()
