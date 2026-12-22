"""One-command run. No changes to git, dependencies or the reference results."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--fast', action='store_true', help='Use libsumo for headless runs only')
parser.add_argument('--smoke-only', action='store_true', help='Only run the small test')
parser.add_argument('--from-step', choices=['smoke', 'collect','train','evaluate','report','audit'],default='smoke')
parser.add_argument('--reference-only', action='store_true', help='Recalculate results from the included trip logs')
args=parser.parse_args()
if args.smoke_only and args.from_step!='smoke':
    parser.error('--smoke-only conflicts with --from-step')
os.environ['PYTHONUTF8']='1'
os.environ['PYTHONUNBUFFERED']='1'
start=time.monotonic()
def launch(tag,*parts):
    print('\n--- '+tag+' ---',flush=True)
    command=[sys.executable,*parts]
    print(subprocess.list2cmdline(command),flush=True)
    subprocess.run(command,check=True,cwd=ROOT)

if args.reference_only:
    launch('Verify the saved data and recompute from raw trip records','audit.py','reference_run/full')
    raise SystemExit(0)

steps=['smoke','collect','train','evaluate','report','audit']
selected=steps[steps.index(args.from_step):]
if args.smoke_only:
    selected=['smoke']
current=selected[0]
try:
    for current in selected:
        if current=='audit':
            launch('Recalculate per-vehicle results and create the GitHub report','audit.py','runs/full')
            continue
        suffix=['--fast'] if args.fast and current in ['smoke','collect','evaluate'] else []
        if current=='smoke':
            launch('Small end-to-end test','run.py','smoke',*suffix)
            launch('Check small test','verify.py','runs/smoke')
        else:
            launch('Full study - '+current,'run.py',current,'--profile','full',*suffix)
except (KeyboardInterrupt, subprocess.CalledProcessError):
    print('Stopped at '+current+'. Read the first error. After correcting it, from your repo root run:',flush=True)
    print('python experiment/finish.py --from-step '+current+(' --fast' if args.fast else ''),flush=True)
    raise SystemExit(1)
print('Elapsed: %.1f seconds' % (time.monotonic()-start))
if args.smoke_only:
    print('SMOKE PASS. For the full run use python experiment/finish.py --from-step collect')
else:
    print('FULL RUN VERIFIED. Review experiment/results/full/RESULTS.md and figures/.')
