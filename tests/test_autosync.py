"""tools/autosync.py: commit + pull + push everything, safely. Uses throwaway local repositories."""
import subprocess

import pytest

from tools import autosync


def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def clone(remote, path):
    git(remote.parent, "clone", "-q", str(remote), str(path))
    git(path, "config", "user.name", "Tester")
    git(path, "config", "user.email", "tester@example.com")
    return path


@pytest.fixture
def repos(tmp_path):
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    work = clone(remote, tmp_path / "work")
    (work / "app.py").write_text("print('v1')\n")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "start")
    git(work, "push", "-q", "-u", "origin", "main")
    return remote, work, tmp_path


def remote_file(remote, name):
    r = subprocess.run(["git", "--git-dir", str(remote), "show", f"main:{name}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def commit_count(remote):
    return int(git(remote, "rev-list", "--count", "main"))


def test_new_and_changed_files_reach_github(repos):
    remote, work, _ = repos
    (work / "app.py").write_text("print('v2')\n")
    (work / "new.py").write_text("x = 1\n")

    result = autosync.sync(work)

    assert result.pushed
    assert remote_file(remote, "app.py") == "print('v2')\n"
    assert remote_file(remote, "new.py") == "x = 1\n"


def test_deleted_files_are_deleted_on_github(repos):
    remote, work, _ = repos
    (work / "app.py").unlink()

    autosync.sync(work)

    assert remote_file(remote, "app.py") is None


def test_no_changes_means_no_new_commit(repos):
    remote, work, _ = repos
    before = commit_count(remote)

    result = autosync.sync(work)

    assert not result.committed and not result.pushed
    assert commit_count(remote) == before


def test_oversized_files_are_left_out_and_reported(repos):
    remote, work, _ = repos
    (work / "huge.dat").write_bytes(b"0" * 3000)
    (work / "small.py").write_text("y = 2\n")

    result = autosync.sync(work, max_mb=0.001)  # 1 kB limit for the test

    assert remote_file(remote, "huge.dat") is None
    assert remote_file(remote, "small.py") == "y = 2\n"
    assert "huge.dat" in result.skipped


def test_changes_made_on_github_are_pulled_in_first(repos):
    remote, work, tmp = repos
    other = clone(remote, tmp / "other")
    (other / "theirs.py").write_text("z = 3\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "theirs")
    git(other, "push", "-q")
    (work / "mine.py").write_text("w = 4\n")

    result = autosync.sync(work)

    assert result.pushed
    assert remote_file(remote, "theirs.py") == "z = 3\n"
    assert remote_file(remote, "mine.py") == "w = 4\n"
    assert (work / "theirs.py").read_text() == "z = 3\n"


def test_a_real_conflict_pauses_without_losing_local_work(repos):
    remote, work, tmp = repos
    other = clone(remote, tmp / "other")
    (other / "app.py").write_text("print('from github')\n")
    git(other, "commit", "-q", "-am", "theirs")
    git(other, "push", "-q")
    (work / "app.py").write_text("print('from this pc')\n")

    result = autosync.sync(work)

    assert result.conflict and not result.pushed
    assert (work / autosync.NOTE).exists()  # tells the user why syncing paused
    assert (work / "app.py").read_text() == "print('from this pc')\n"
    assert not (work / ".git" / "rebase-merge").exists() and not (work / ".git" / "rebase-apply").exists()
    assert remote_file(remote, "app.py") == "print('from github')\n"


def test_ignored_files_stay_out(repos):
    remote, work, _ = repos
    (work / ".gitignore").write_text("*.las\n")
    (work / "scan.las").write_bytes(b"LASF")

    autosync.sync(work)

    assert remote_file(remote, "scan.las") is None
    assert remote_file(remote, ".gitignore") == "*.las\n"


def add_mirror(work, tmp_path, name="copy"):
    """A second GitHub repository that only receives pushes (like the w412157-hub copy)."""
    mirror = tmp_path / f"{name}.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(mirror))
    git(work, "remote", "add", name, str(mirror))
    git(work, "config", "--add", "autosync.mirror", name)
    return mirror


def test_changes_are_also_pushed_to_the_second_github_copy(repos):
    remote, work, tmp_path = repos
    mirror = add_mirror(work, tmp_path)
    (work / "app.py").write_text("print('v2')\n")

    result = autosync.sync(work)

    assert result.pushed and "copy" in result.message
    assert remote_file(mirror, "app.py") == "print('v2')\n"
    assert git(mirror, "rev-parse", "main") == git(remote, "rev-parse", "main")


def test_the_copy_catches_up_even_when_nothing_changed_here(repos):
    remote, work, tmp_path = repos
    mirror = add_mirror(work, tmp_path)  # added after the first push: still empty

    result = autosync.sync(work)

    assert remote_file(mirror, "app.py") == "print('v1')\n"
    assert autosync.sync(work).message == "up to date"  # and no second push once it matches


def test_a_copy_with_other_commits_is_never_overwritten(repos):
    remote, work, tmp_path = repos
    mirror = add_mirror(work, tmp_path)
    autosync.sync(work)
    other = clone(mirror, tmp_path / "collaborator")
    (other / "theirs.py").write_text("y = 2\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "theirs")
    git(other, "push", "-q", "origin", "main")
    (work / "app.py").write_text("print('v3')\n")

    result = autosync.sync(work)

    assert remote_file(remote, "app.py") == "print('v3')\n"  # the main repository still gets the change
    assert remote_file(mirror, "theirs.py") == "y = 2\n"  # their commit is still there
    assert "copy" in result.message and "not updated" in result.message
    assert (work / autosync.NOTE).exists()


# ---- "Set up GitHub auto-sync.bat": switching the sync on for another PC (Aniq's copy) ----

def test_the_task_matches_this_pcs_sync(tmp_path):
    folder = tmp_path / "Aniq's Vynl 3D"  # an apostrophe and spaces must survive the quoting
    folder.mkdir()

    script = autosync.task_script(folder, python=r"C:\Py\pythonw.exe")

    assert "-TaskName 'PostTerra SketchMapper GitHub auto-sync'" in script
    assert "-RepetitionInterval (New-TimeSpan -Minutes 5)" in script and "-AtLogOn" in script
    assert "-AllowStartIfOnBatteries" in script and "-DontStopIfGoingOnBatteries" in script  # laptops too
    assert "-MultipleInstances IgnoreNew" in script and "-Force" in script
    assert "-Execute 'C:\\Py\\pythonw.exe'" in script
    quoted = str(folder.resolve()).replace("'", "''")
    assert f"-WorkingDirectory '{quoted}'" in script
    assert f"\"{quoted}\\tools\\autosync.py\" \"{quoted}\"" in script


def test_setup_lists_what_the_first_sync_will_upload(repos):
    remote, work, tmp_path = repos
    (work / "new_tool.py").write_text("x = 1\n")
    (work / "app.py").write_text("print('v2')\n")

    problems, pending = autosync.preflight(work)

    assert problems == []
    assert sorted(pending) == ["app.py", "new_tool.py"]


def test_setup_refuses_a_folder_that_is_not_a_github_copy(tmp_path):
    problems, pending = autosync.preflight(tmp_path)
    assert problems and "not a copy" in problems[0] and pending == []

    git(tmp_path, "init", "-q")
    problems, _ = autosync.preflight(tmp_path)
    assert any("no GitHub address" in p for p in problems)


def test_setup_registers_the_task_then_syncs_once(repos, monkeypatch, capsys):
    remote, work, tmp_path = repos
    (work / "app.py").write_text("print('from Aniq')\n")
    scripts = []

    def fake_powershell(script):
        scripts.append(script)
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(autosync, "_powershell", fake_powershell)

    assert autosync.install(work, ask=False)

    assert any("Register-ScheduledTask" in s for s in scripts)
    assert remote_file(remote, "app.py") == "print('from Aniq')\n"  # the first sync already pushed it
    out = capsys.readouterr().out
    assert "app.py" in out and "every 5 minutes" in out


def test_setup_stops_when_the_answer_is_no(repos, monkeypatch):
    remote, work, tmp_path = repos
    monkeypatch.setattr(autosync, "_powershell", lambda s: subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    (work / "app.py").write_text("print('v9')\n")

    assert not autosync.install(work, ask=True)
    assert remote_file(remote, "app.py") == "print('v1')\n"  # nothing uploaded


# ---- live update: the owner's PC starts the publisher after a good sync ----

REAL_POPEN = subprocess.Popen


def _record_popen(monkeypatch, fail=False, fail_first=False):
    """Replace Popen for the publisher only: git (which subprocess.run starts through Popen) still runs for real."""
    calls = []

    def fake(args, *a, **kw):
        if args and args[0] == "git":
            return REAL_POPEN(args, *a, **kw)
        calls.append((args, kw))
        if fail_first and len(calls) == 1:
            raise OSError("job forbids breakaway")
        if fail:
            raise OSError("no pythonw")
        return object()

    monkeypatch.setattr(autosync.subprocess, "Popen", fake)
    return calls


def test_publisher_started_when_switched_on(repos, monkeypatch):
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")
    calls = _record_popen(monkeypatch)
    (work / "app.py").write_text("print('v2')\n")

    res = autosync.run(work)

    assert not res.conflict and remote_file(remote, "app.py") == "print('v2')\n"
    assert len(calls) == 1
    args, kw = calls[0]
    assert args == [autosync.pythonw_path(), str(work.resolve() / "tools" / "publish_update.py"), str(work.resolve())]
    flags = kw["creationflags"]
    assert flags & autosync.NO_WINDOW == autosync.NO_WINDOW
    assert flags & getattr(subprocess, "DETACHED_PROCESS", 0) == getattr(subprocess, "DETACHED_PROCESS", 0)
    assert flags & getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) == getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    assert kw["close_fds"] is True
    assert kw["stdin"] == kw["stdout"] == kw["stderr"] == subprocess.DEVNULL


def test_publisher_not_started_by_default(repos, monkeypatch):
    remote, work, tmp_path = repos
    calls = _record_popen(monkeypatch)
    (work / "app.py").write_text("print('v2')\n")

    autosync.run(work)

    assert calls == []


def test_publisher_not_started_after_a_conflict_or_error(repos, monkeypatch):
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")
    calls = _record_popen(monkeypatch)
    monkeypatch.setattr(autosync, "sync", lambda repo: autosync.SyncResult(conflict=True, message="paused: x"))
    autosync.run(work)
    def boom(repo):
        raise RuntimeError("network down")
    monkeypatch.setattr(autosync, "sync", boom)
    autosync.run(work)

    assert calls == []


def test_publisher_started_even_when_up_to_date(repos, monkeypatch):
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")
    calls = _record_popen(monkeypatch)

    res = autosync.run(work)

    assert res.message == "up to date" and len(calls) == 1


def test_publisher_error_never_breaks_the_sync(repos, monkeypatch):
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")

    _record_popen(monkeypatch, fail=True)
    (work / "app.py").write_text("print('v2')\n")

    res = autosync.run(work)

    assert not res.message.startswith("error") and remote_file(remote, "app.py") == "print('v2')\n"
    assert "publisher" in (work / ".git" / "autosync.log").read_text(encoding="utf-8")


BREAKAWAY = 0x01000000


def test_publisher_breaks_away_from_the_schedulers_job(repos, monkeypatch):
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")
    calls = _record_popen(monkeypatch)

    autosync.run(work)

    assert len(calls) == 1
    if autosync.os.name == "nt":
        assert calls[0][1]["creationflags"] & BREAKAWAY
    assert "publisher started" in (work / ".git" / "autosync.log").read_text(encoding="utf-8")


def test_publisher_retries_without_breakaway_when_the_job_forbids_it(repos, monkeypatch):
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")
    calls = _record_popen(monkeypatch, fail_first=True)
    (work / "app.py").write_text("print('v2')\n")

    res = autosync.run(work)

    assert len(calls) == 2
    assert not calls[1][1]["creationflags"] & BREAKAWAY
    assert not res.message.startswith("error") and remote_file(remote, "app.py") == "print('v2')\n"
    assert "inside the sync's job" in (work / ".git" / "autosync.log").read_text(encoding="utf-8")


def _log_lines(work) -> list:
    return (work / ".git" / "autosync.log").read_text(encoding="utf-8").splitlines()


def test_publisher_started_is_logged_at_most_hourly_while_nothing_changes(repos, monkeypatch):
    """Every 5 minutes with nothing new: one "publisher started" line an hour, not 12 (the publisher still starts)."""
    remote, work, tmp_path = repos
    git(work, "config", "autosync.publishUpdates", "true")
    calls = _record_popen(monkeypatch)

    for _ in range(3):
        assert autosync.run(work).message == "up to date"
    assert len(calls) == 3
    assert [ln.split("  ", 1)[1] for ln in _log_lines(work)] == ["publisher started"]

    (work / "app.py").write_text("print('v2')\n")  # something happens: the next start is logged again
    autosync.run(work)
    said = [ln.split("  ", 1)[1] for ln in _log_lines(work)]
    assert said[-1] == "publisher started" and said.count("publisher started") == 2 and len(calls) == 4

    lines = _log_lines(work)  # an hour later: said again, so the log shows the publisher still runs
    stamp, _, text = lines[-1].partition("  ")
    old = autosync.dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S") - autosync.dt.timedelta(minutes=61)
    lines[-1] = f"{old:%Y-%m-%d %H:%M:%S}  {text}"
    (work / ".git" / "autosync.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    autosync.run(work)
    assert [ln.split("  ", 1)[1] for ln in _log_lines(work)].count("publisher started") == 3 and len(calls) == 5
    autosync.run(work)
    assert [ln.split("  ", 1)[1] for ln in _log_lines(work)].count("publisher started") == 3 and len(calls) == 6
