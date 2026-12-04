"""postterra_sketchmapper/launcher.py: the helper behind the launcher page. A stand-in program plays the app."""
import http.client
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from postterra_sketchmapper import launcher as L

# writes its arguments to argv.json next to the log, then exits with the code in EXIT (default 0)
FAKE_APP = ("import json, os, sys, pathlib; "
            "pathlib.Path(os.environ['FAKE_OUT']).write_text(json.dumps(sys.argv[1:])); "
            "code = int(os.environ.get('FAKE_EXIT', '0')); "
            "print('Traceback: boom') if code else None; "
            "sys.exit(code)")


@pytest.fixture
def helper(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_OUT", str(tmp_path / "argv.json"))
    launcher = L.Launcher(work_dir=tmp_path / "work", app_prefix=[sys.executable, "-c", FAKE_APP])
    server = L.make_server(launcher, 0)
    thread = threading.Thread(target=L.serve, args=(server,), daemon=True)
    thread.start()
    yield launcher, server, tmp_path
    launcher.stop_event.set()
    thread.join(5)


def call(server, method, path, body=None, token=None, host=None, origin=None, launcher=None):
    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if token is not None:
        headers["X-PostTerra-Token"] = token
    if origin:
        headers["Origin"] = origin
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    raw = r.read()
    conn.close()
    ctype = r.getheader("Content-Type", "")
    return r.status, (json.loads(raw) if ctype.startswith("application/json") else raw)


def wait_for(cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_the_page_is_served_without_a_token_but_holds_no_secrets(helper):
    launcher, server, _ = helper
    code, html = call(server, "GET", "/")

    assert code == 200 and b"PostTerra SketchMapper Launcher" in html
    assert launcher.token.encode() not in html


def test_api_needs_the_token(helper):
    launcher, server, _ = helper
    assert call(server, "GET", "/api/status")[0] == 403
    assert call(server, "GET", "/api/status", token="wrong")[0] == 403
    assert call(server, "POST", "/api/launch", {}, token="wrong")[0] == 403
    assert call(server, "GET", "/api/status", token=launcher.token)[0] == 200


def test_other_websites_and_host_names_are_refused(helper):
    launcher, server, _ = helper
    port = server.server_address[1]
    t = launcher.token

    assert call(server, "GET", "/api/status", token=t, host=f"evil.example:{port}")[0] == 403  # DNS rebinding
    assert call(server, "GET", "/", host=f"evil.example:{port}")[0] == 403
    assert call(server, "POST", "/api/launch", {}, token=t, origin="https://evil.example")[0] == 403
    assert call(server, "GET", "/api/status", token=t, origin=f"http://127.0.0.1:{port}")[0] == 200


def test_status_lists_setup_demos_tasks_and_sync(helper):
    launcher, server, _ = helper
    code, s = call(server, "GET", "/api/status", token=launcher.token)

    assert code == 200
    assert s["setup"]["ok"] and s["setup"]["count"] == len(L.REQUIRED)
    assert [d["kind"] for d in s["demos"]] == ["las", "bin", "obj"]
    assert set(s["tasks"]) == {"selftest", "tests", "install"}
    assert s["app"] == {"running": 0, "runs": []}
    assert s["recent"] == []  # fresh settings folder
    assert s["version"] is None or len(s["version"]["commit"]) >= 7


def test_start_opens_the_app_and_reports_when_it_closes(helper):
    launcher, server, tmp = helper
    code, r = call(server, "POST", "/api/launch", {}, token=launcher.token)

    assert code == 200 and r["ok"]
    assert wait_for(lambda: not launcher.status()["app"]["runs"][0]["running"])
    run = launcher.status()["app"]["runs"][0]
    assert run["exit_code"] == 0 and "log" not in run
    assert json.loads((tmp / "argv.json").read_text()) == []


def test_open_a_file_asks_the_app_to_show_its_open_dialog(helper):
    launcher, server, tmp = helper
    call(server, "POST", "/api/launch", {"open": True}, token=launcher.token)

    assert wait_for(lambda: (tmp / "argv.json").exists() and (tmp / "argv.json").read_text().strip())  # written, not just made
    assert json.loads((tmp / "argv.json").read_text()) == ["--open"]


def test_a_crash_is_shown_with_its_output(helper, monkeypatch):
    launcher, server, _ = helper
    monkeypatch.setenv("FAKE_EXIT", "3")
    call(server, "POST", "/api/launch", {}, token=launcher.token)

    assert wait_for(lambda: launcher.status()["app"]["runs"][0]["exit_code"] == 3)
    assert any("boom" in line for line in launcher.status()["app"]["runs"][0]["log"])


def test_only_recent_files_can_be_opened(helper, tmp_path):
    launcher, server, tmp = helper
    from postterra_sketchmapper.ui import store

    las = tmp / "site.obj"
    las.write_bytes(b"x")
    other = tmp / "other.obj"
    other.write_bytes(b"x")
    store.add_recent_file(str(las))

    code, s = call(server, "GET", "/api/status", token=launcher.token)
    assert [f["name"] for f in s["recent"]] == ["site.obj"] and s["recent"][0]["kind"] == "OBJ model"

    code, r = call(server, "POST", "/api/launch", {"file": str(other)}, token=launcher.token)
    assert code == 400 and "recent" in r["error"]

    code, r = call(server, "POST", "/api/launch", {"file": str(las)}, token=launcher.token)
    assert code == 200
    assert wait_for(lambda: (tmp / "argv.json").exists() and (tmp / "argv.json").read_text().strip())  # written, not just made
    assert json.loads((tmp / "argv.json").read_text()) == [str(las)]


def test_unknown_jobs_are_refused(helper):
    launcher, server, _ = helper
    assert call(server, "POST", "/api/run", {"task": "format-disk"}, token=launcher.token)[0] == 400
    assert call(server, "POST", "/api/launch", {"demo": "nope"}, token=launcher.token)[0] == 400
    assert call(server, "POST", "/api/nothing", {}, token=launcher.token)[0] == 404


def test_a_check_runs_and_reports_its_result(helper, monkeypatch):
    launcher, server, _ = helper
    launcher.python = sys.executable
    # stand in for pytest: print a summary like it does
    orig = L.Launcher._run_task

    def fake(self, name, cmd):
        orig(self, name, [sys.executable, "-c", "print('....'); print('=== 5 passed in 0.1s ===')"])

    monkeypatch.setattr(L.Launcher, "_run_task", fake)
    code, _ = call(server, "POST", "/api/run", {"task": "tests"}, token=launcher.token)

    assert code == 200
    assert wait_for(lambda: launcher.tasks["tests"].state != "running")
    t = launcher.tasks["tests"]
    assert t.state == "passed" and t.summary == "5 passed in 0.1s"


def test_closing_the_page_stops_the_helper(helper, monkeypatch):
    launcher, server, _ = helper
    monkeypatch.setattr(L, "BYE_GRACE_S", 0.2)
    port = server.server_address[1]

    assert call(server, "POST", f"/api/bye?t={launcher.token}", {})[0] == 200
    assert wait_for(lambda: launcher.stop_event.is_set(), 5)
    with pytest.raises(OSError):
        http.client.HTTPConnection("127.0.0.1", port, timeout=1).request("GET", "/")


def test_a_reload_after_goodbye_keeps_it_running(helper, monkeypatch):
    launcher, server, _ = helper
    monkeypatch.setattr(L, "BYE_GRACE_S", 0.5)
    call(server, "POST", f"/api/bye?t={launcher.token}", {})
    call(server, "GET", "/api/status", token=launcher.token)  # the reloaded page

    time.sleep(1)
    assert not launcher.stop_event.is_set()


def test_github_links_never_include_names_or_tokens():
    assert L.github_web_url("https://github.com/Anthony03s/postterra-sketchmapper.git") == "https://github.com/Anthony03s/postterra-sketchmapper"
    assert L.github_web_url("https://w412157-hub@github.com/w412157-hub/postterra-sketchmapper.git") == \
        "https://github.com/w412157-hub/postterra-sketchmapper"
    assert L.github_web_url("https://user:ghp_secret@github.com/a/b.git") == "https://github.com/a/b"
    assert L.github_web_url("git@github.com:a/b.git") == "https://github.com/a/b"
    assert L.github_web_url("https://evil.example/a/b") is None


def test_sync_state_comes_from_the_autosync_log(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "autosync.log").write_text(
        "2026-12-03 08:49:39  committed postterra_sketchmapper/gui.py; pushed\n"
        "2026-12-03 11:58:02  error: git fetch -q origin failed: HTTP2 framing\n")

    s = L.sync_info(tmp_path)

    assert s["enabled"] and not s["paused"]
    assert s["last_ok"] == {"time": "2026-12-03 08:49:39", "message": "committed postterra_sketchmapper/gui.py; pushed"}
    assert s["last_error"]["time"] == "2026-12-03 11:58:02"
    (tmp_path / "GITHUB-SYNC-PAUSED.txt").write_text("paused because ...")
    assert L.sync_info(tmp_path)["paused"] and L.sync_info(tmp_path)["note"] == "paused because ..."


def test_pytest_summary_line():
    assert L.pytest_summary(["....", "114 passed, 1 warning in 31.20s"]) == "114 passed, 1 warning in 31.20s"
    assert L.pytest_summary(["= 2 failed, 112 passed in 30s ="]) == "2 failed, 112 passed in 30s"
    assert L.pytest_summary(["nothing here"]) == ""


def test_the_page_file_and_starter_exist():
    assert L.PAGE.is_file()
    bat = Path(L.REPO, "PostTerra SketchMapper Launcher.bat").read_text()
    assert "postterra_sketchmapper.launcher" in bat
