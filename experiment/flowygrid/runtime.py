"""Use the active SUMO installation."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from importlib import metadata


def configure_sumo():
    exe = 'sumo.exe' if os.name == 'nt' else 'sumo'
    # Prefer the native installation the caller has already configured.
    candidates = []
    if os.environ.get('SUMO_HOME'):
        candidates.append(Path(os.environ['SUMO_HOME'].strip('"')))
    binary = shutil.which('sumo')
    if binary:
        candidates.append(Path(binary).resolve().parents[1])
    for home in candidates:
        if (home / 'bin' / exe).is_file() and (home / 'tools').is_dir():
            break
    else:
        try:
            import sumo
            home = Path(sumo.SUMO_HOME)
        except ImportError as exc:
            raise SystemExit('Cannot locate SUMO. Set SUMO_HOME to the folder containing bin and tools, or install eclipse-sumo.') from exc
    os.environ['SUMO_HOME'] = str(home)
    os.environ['PATH'] = str(home / 'bin') + os.pathsep + os.environ.get('PATH', '')
    tools = str(home / 'tools')
    if tools not in sys.path:
        sys.path.append(tools)
    return home


def describe(fast):
    home = configure_sumo()
    import sumolib
    binary = sumolib.checkBinary("sumo")
    result = subprocess.run([binary,'--version'], capture_output=True, text=True, check=True)
    lines = [platform.system(), 'Python '+platform.python_version(),
             'Backend '+('libsumo' if fast else 'TraCI'),
             'Installed SUMO '+result.stdout.splitlines()[0]]
    for name in ['numpy','torch','stable-baselines3','sumo-rl','gymnasium',
                 'pettingzoo','traci','sumolib','libsumo','pandas','matplotlib']:
        try:
            lines.append(name + '==' + metadata.version(name))
        except metadata.PackageNotFoundError:
            pass
    return '\n'.join(lines) + '\n'
