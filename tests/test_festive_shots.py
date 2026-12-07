"""tools/festive_shots.py ends through Python's own shutdown, as the app's self-test does: forcing the exit (os._exit,
TerminateProcess) faulted on a hidden desktop while the graphics libraries unloaded, after the last picture."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_the_tool_ends_through_pythons_own_shutdown():
    code = ("import atexit, sys; sys.path.insert(0, 'tools'); import festive_shots; "
            "festive_shots.main = lambda out: 0; "
            "atexit.register(lambda: print('SHUTDOWN RAN', flush=True)); "
            "festive_shots.run(['festive_shots.py', 'out'])")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "SHUTDOWN RAN" in done.stdout


def test_the_tool_explains_itself_without_a_folder():
    done = subprocess.run([sys.executable, "tools/festive_shots.py"], cwd=ROOT, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 2 and "OUT_FOLDER" in done.stdout
