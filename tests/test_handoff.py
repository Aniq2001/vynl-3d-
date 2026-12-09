"""The hand-off: a second start of PostTerra (a file dropped on its icon) passes its files to the PostTerra that is
already open, over a local socket named for this Windows user and profile, instead of starting another copy.

The sender always runs in a child process (as a real second start does) while the test runs the listener's event
loop: a blocking sender in the listener's own thread would never get its answer."""
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from postterra_sketchmapper import handoff

REPO = Path(__file__).resolve().parents[1]

SEND = "import json, sys\nfrom postterra_sketchmapper import handoff\nprint(handoff.send(json.loads(sys.argv[1]), sys.argv[2]))"
RAW = """import sys
from PySide6 import QtNetwork
s = QtNetwork.QLocalSocket()
s.connectToServer(sys.argv[2])
assert s.waitForConnected(1000)
s.write(eval(sys.argv[1]))
s.flush()
s.waitForBytesWritten(2000)
got = s.waitForReadyRead(1500) and bytes(s.readAll())
print(repr(got or b""))"""


def _child(qapp, code, *args, timeout=30.0):
    """Run *code* in a child Python while this process's events run; (exit code, its printed line)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-c", code, *args], cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    end = time.monotonic() + timeout
    while p.poll() is None and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.005)
    if p.poll() is None:
        p.kill()
    out, err = p.communicate()
    for _ in range(20):  # what the listener hands on comes a moment after its answer
        qapp.processEvents()
        time.sleep(0.005)
    return p.returncode, out.decode("utf-8").strip() or err.decode("utf-8", "replace")[-400:]


def _listener(tmp_path, got):
    lis = handoff.Listener(handoff.server_name(str(tmp_path)), got.append)
    assert lis.start() is True
    return lis


def _send(qapp, paths, name):
    return _child(qapp, SEND, json.dumps([str(p) for p in paths]), name)


def test_files_handed_over_arrive_in_order_with_any_name(qapp, tmp_path):
    a = tmp_path / "a.skp"
    cafe = tmp_path / "Kerusi ruang tamu (1) — café.skp"
    for p in (a, cafe):
        p.write_bytes(b"x")
    got = []
    lis = _listener(tmp_path, got)
    try:
        code, printed = _send(qapp, [a, cafe], handoff.server_name(str(tmp_path)))
        assert code == 0 and printed == "True", printed
        assert got == [[str(a), str(cafe)]]
    finally:
        lis.close()


def test_a_busy_open_postterra_still_takes_the_files(qapp, tmp_path):
    """An open PostTerra busy for a few seconds (a big file, its own start) answers late: the second start waits
    for it instead of loading a second copy."""
    chair = tmp_path / "chair.skp"
    chair.write_bytes(b"x")
    got = []
    lis = _listener(tmp_path, got)
    try:
        p = subprocess.Popen([sys.executable, "-c", SEND, json.dumps([str(chair)]), handoff.server_name(str(tmp_path))],
                             cwd=str(REPO), env=dict(os.environ, PYTHONIOENCODING="utf-8"), stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        time.sleep(3.0)  # busy: no events run here for 3 s
        end = time.monotonic() + 30
        while p.poll() is None and time.monotonic() < end:
            qapp.processEvents()
            time.sleep(0.005)
        out, err = p.communicate(timeout=5)
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.005)
        assert out.decode().strip() == "True", err.decode("utf-8", "replace")[-400:]
        assert got == [[str(chair)]]
    finally:
        lis.close()


def test_nobody_listening_gives_up_quickly(tmp_path):
    f = tmp_path / "chair.skp"
    f.write_bytes(b"x")
    t = time.perf_counter()
    assert handoff.send([str(f)], handoff.server_name(str(tmp_path))) is False
    assert time.perf_counter() - t < 1.5


def test_files_that_no_longer_exist_are_refused(qapp, tmp_path):
    got = []
    lis = _listener(tmp_path, got)
    try:
        code, printed = _send(qapp, [tmp_path / "gone.skp"], handoff.server_name(str(tmp_path)))
        assert code == 0 and printed == "False", printed
        assert got == []
    finally:
        lis.close()


def test_junk_and_an_endless_line_are_ignored_and_it_keeps_listening(qapp, tmp_path):
    name = handoff.server_name(str(tmp_path))
    got = []
    lis = _listener(tmp_path, got)
    try:
        for junk in ('b"not json\\n"', 'b"{\\"a\\": 1}\\n"', f'b"x" * {handoff.MAX_MESSAGE + 1}',
                     'b' + repr(json.dumps(["x"] * (handoff.MAX_PATHS + 1)) + "\n")):
            code, printed = _child(qapp, RAW, junk, name)
            assert code == 0 and printed == "b''", f"{junk[:30]}: {printed}"
        assert got == []
        f = tmp_path / "chair.skp"
        f.write_bytes(b"x")
        code, printed = _send(qapp, [f], name)
        assert printed == "True" and got == [[str(f)]]
    finally:
        lis.close()


def test_a_second_listener_on_the_same_name_does_not_start(qapp, tmp_path):
    first = handoff.Listener(handoff.server_name(str(tmp_path)), lambda paths: None)
    second = handoff.Listener(handoff.server_name(str(tmp_path)), lambda paths: None)
    try:
        assert first.start() is True and second.start() is False
    finally:
        first.close()
        second.close()


def test_the_name_is_per_profile_and_hides_the_user_name(tmp_path, monkeypatch):
    assert handoff.server_name("a") != handoff.server_name("b")
    assert getpass.getuser().lower() not in handoff.server_name("a").lower()
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    assert handoff.server_name() == handoff.server_name(str(tmp_path))


def test_start_up_files_are_absolute_and_existing_and_never_for_the_self_test(tmp_path):
    chair = tmp_path / "chair.skp"
    chair.write_bytes(b"x")
    assert handoff.file_args(["x", "chair.skp", "--graphics=low", "gone.skp"], cwd=str(tmp_path)) == [str(chair)]
    assert handoff.file_args(["x", "--selftest", str(chair)]) == []
    assert handoff.hand_over(["postterra_sketchmapper"]) is False, "no files: start as usual"


SECOND_START = """import json, runpy, sys, types
stub = types.ModuleType("postterra_sketchmapper.gui")  # if the hand-off fails, no app starts in the test
stub.main = lambda *a, **k: 3
sys.modules["postterra_sketchmapper.gui"] = stub
sys.argv = ["postterra_sketchmapper", sys.argv[1]]
code = None
try:
    runpy.run_module("postterra_sketchmapper", run_name="__main__", alter_sys=True)
except SystemExit as e:
    code = e.code
print(json.dumps({"code": code, "widgets": "PySide6.QtWidgets" in sys.modules, "pyvista": "pyvista" in sys.modules}))"""


def test_a_second_start_hands_its_file_over_without_loading_the_app(qapp, tmp_path, monkeypatch):
    profile = tmp_path / "home"
    profile.mkdir()
    chair = tmp_path / "chair.skp"
    chair.write_bytes(b"x")
    got = []
    lis = handoff.Listener(handoff.server_name(str(profile)), got.append)
    assert lis.start() is True
    monkeypatch.setenv("POSTTERRA_HOME", str(profile))  # the child is a start for this profile
    try:
        code, printed = _child(qapp, SECOND_START, str(chair))
        assert code == 0, printed
        assert json.loads(printed.splitlines()[-1]) == {"code": 0, "widgets": False, "pyvista": False}
        assert got == [[str(chair)]]
    finally:
        lis.close()
