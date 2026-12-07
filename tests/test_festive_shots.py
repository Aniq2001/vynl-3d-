"""tools/festive_shots.py leaves at once after its pictures: no shutdown code runs (the graphics libraries' unloading
sometimes faulted on a hidden desktop after the last picture was saved)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_quit_leaves_with_the_code_and_runs_no_shutdown():
    code = ("import atexit, sys; sys.path.insert(0, 'tools'); import festive_shots; "
            "atexit.register(lambda: print('SHUTDOWN RAN', flush=True)); print('saved', flush=True); "
            "festive_shots._quit(3)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 3
    assert "saved" in done.stdout and "SHUTDOWN RAN" not in done.stdout
