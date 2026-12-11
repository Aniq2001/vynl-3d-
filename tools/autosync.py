"""Keep GitHub up to date: commit every change in this repository, pull, then push.

Run by the "PostTerra SketchMapper GitHub auto-sync" scheduled task every few minutes:
    pythonw tools/autosync.py [path-to-repo]

Safety rules
  * files listed in .gitignore are never synced (point clouds, exports, editor settings ...)
  * files bigger than MAX_FILE_MB are skipped (GitHub refuses files over 100 MB)
  * changes made on GitHub are pulled in before pushing; if the same lines were changed on
    both sides, syncing pauses and GITHUB-SYNC-PAUSED.txt explains what to do. Nothing is lost.
  * a log is kept in .git/autosync.log
  * extra GitHub copies get every push too:  git config --add autosync.mirror <remote-name>
    A copy is never force-pushed; if someone else pushed to it, syncing to that copy pauses and the note says so.
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_MB = 50
NOTE = "GITHUB-SYNC-PAUSED.txt"
LOCK_STALE_S = 15 * 60
NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # no console flashing when run by the scheduler


@dataclass
class SyncResult:
    committed: bool = False
    pushed: bool = False
    conflict: bool = False
    skipped: list = field(default_factory=list)
    message: str = ""


class GitError(RuntimeError):
    pass


def _git(repo: Path, *args, check=True, timeout=180):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env,
                       creationflags=NO_WINDOW, timeout=timeout)
    if check and r.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
    return r


def _log(repo: Path, text: str):
    log = repo / ".git" / "autosync.log"
    lines = log.read_text(encoding="utf-8").splitlines()[-999:] if log.exists() else []
    lines.append(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {text}")
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _said_lately(repo: Path, text: str, within_s: float = 3600) -> bool:
    """The log's last line already says *text*, less than *within_s* ago (nothing else happened since)."""
    try:
        lines = (repo / ".git" / "autosync.log").read_text(encoding="utf-8").splitlines()
        stamp, _, said = lines[-1].partition("  ")
        when = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    except (OSError, IndexError, ValueError):
        return False
    return said == text and 0 <= (dt.datetime.now() - when).total_seconds() < within_s


def _write_note(repo: Path, text: str):
    exclude = repo / ".git" / "info" / "exclude"  # keep the note itself out of git
    exclude.parent.mkdir(parents=True, exist_ok=True)
    current = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
    if NOTE not in current.splitlines():
        exclude.write_text(current + ("" if current.endswith("\n") or not current else "\n") + NOTE + "\n",
                           encoding="utf-8")
    (repo / NOTE).write_text(text, encoding="utf-8")


def _busy(repo: Path) -> str | None:
    g = repo / ".git"
    for name, what in (("rebase-merge", "a rebase"), ("rebase-apply", "a rebase"), ("MERGE_HEAD", "a merge"),
                       ("CHERRY_PICK_HEAD", "a cherry-pick")):
        if (g / name).exists():
            return what
    return None


def _stage(repo: Path, max_mb: float) -> list:
    """git add -A, then unstage files that are too big. Returns the skipped paths."""
    _git(repo, "add", "-A")
    out = _git(repo, "diff", "--cached", "--name-only", "--diff-filter=AM", "-z").stdout
    skipped = []
    for path in filter(None, out.split("\0")):
        f = repo / path
        if f.is_file() and f.stat().st_size > max_mb * 1024 * 1024:
            _git(repo, "reset", "-q", "--", path)
            skipped.append(path)
    return skipped


def _summary(names: list) -> str:
    shown = ", ".join(names[:3])
    return shown + (f" (+{len(names) - 3} more)" if len(names) > 3 else "")


def sync(repo, max_mb: float = MAX_FILE_MB) -> SyncResult:
    repo = Path(repo).resolve()
    res = SyncResult()
    what = _busy(repo)
    if what:
        res.message = f"paused: {what} is in progress"
        return res

    res.skipped = _stage(repo, max_mb)
    staged = [n for n in _git(repo, "diff", "--cached", "--name-only").stdout.splitlines() if n]
    if staged:
        _git(repo, "commit", "-q", "-m", f"Auto-sync {dt.datetime.now():%Y-%m-%d %H:%M}: {_summary(staged)}")
        res.committed = True

    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch == "HEAD":
        res.message = "paused: not on a branch"
        return res
    has_upstream = _git(repo, "rev-parse", "--abbrev-ref", "@{u}", check=False).returncode == 0
    if has_upstream:
        _git(repo, "fetch", "-q", "origin")
        ahead, behind = (int(x) for x in _git(repo, "rev-list", "--left-right", "--count", "HEAD...@{u}").stdout.split())
        if behind:
            r = _git(repo, "rebase", "--autostash", "@{u}", check=False)
            if r.returncode != 0:
                _git(repo, "rebase", "--abort", check=False)
                res.conflict = True
                res.message = "paused: the same lines were changed here and on GitHub"
                _write_note(repo, (
                    "Automatic GitHub sync is paused.\n\n"
                    "The same part of a file was changed on this PC and on GitHub, so the sync did not guess\n"
                    "which version to keep. Your local work is safe and committed on this PC.\n\n"
                    "To fix it: open the Source Control panel in VS Code and run 'Pull', resolve the conflict\n"
                    "markers, commit, and push. Syncing resumes by itself afterwards and this file goes away.\n\n"
                    f"git said:\n{(r.stderr or r.stdout).strip()}\n"))
                return res
            ahead = int(_git(repo, "rev-list", "--count", "@{u}..HEAD").stdout.strip())
        if ahead:
            _git(repo, "push", "-q", "origin", f"HEAD:{branch}")
            res.pushed = True
    elif res.committed or _git(repo, "rev-list", "--count", "HEAD").stdout.strip() != "0":
        _git(repo, "push", "-q", "-u", "origin", branch)
        res.pushed = True

    (repo / NOTE).unlink(missing_ok=True)
    copied, failed = _push_mirrors(repo, branch)
    parts = []
    if res.committed:
        parts.append(f"committed {_summary(staged)}")
    if res.pushed:
        parts.append("pushed")
    if copied:
        parts.append(f"copied to {', '.join(copied)}")
    for name, why in failed:
        parts.append(f"copy {name} not updated: {why.splitlines()[-1] if why else 'unknown error'}")
    if res.skipped:
        parts.append(f"skipped (over {max_mb:g} MB): {', '.join(res.skipped)}")
    if failed:
        _write_note(repo, _mirror_note(failed))
    res.message = "; ".join(parts) or "up to date"
    return res


def _mirrors(repo: Path) -> list:
    """Extra GitHub repositories that get a copy of every push (git config --add autosync.mirror <remote>)."""
    out = _git(repo, "config", "--get-all", "autosync.mirror", check=False).stdout
    return [m.strip() for m in out.splitlines() if m.strip()]


def _push_mirrors(repo: Path, branch: str):
    """Push the branch to every copy that is behind. Never forces: commits pushed there by others are kept."""
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    copied, failed = [], []
    for name in _mirrors(repo):
        known = _git(repo, "rev-parse", "-q", "--verify", f"refs/remotes/{name}/{branch}", check=False).stdout.strip()
        if known == head:
            continue
        r = _git(repo, "push", "-q", name, f"HEAD:{branch}", check=False)
        if r.returncode == 0:
            copied.append(name)
        else:
            failed.append((name, (r.stderr or r.stdout).strip()))
    return copied, failed


def _mirror_note(failed) -> str:
    lines = ["Your main GitHub repository is up to date, but a copy could not be updated.\n"]
    for name, why in failed:
        if any(w in why for w in ("rejected", "fetch first", "non-fast-forward")):
            lines.append(f"* {name}: it has commits that are not on this PC (someone pushed to it).\n"
                         "  It was NOT overwritten. Pull those commits into this PC, or ask before replacing them.")
        else:
            lines.append(f"* {name}: {why}\n  This retries every few minutes. If it keeps happening, sign in to that\n"
                         "  GitHub account again (push once from VS Code's Source Control panel).")
    return "\n".join(lines) + "\n"


def _start_publisher(repo) -> bool:
    """Owner's PC only (git config --bool autosync.publishUpdates true): start tools/publish_update.py in the
    background and never wait for it. Any error is logged, never raised. Returns True when it was started."""
    repo = Path(repo).resolve()
    try:
        if _git(repo, "config", "--bool", "autosync.publishUpdates", check=False).stdout.strip() != "true":
            return False
        flags = NO_WINDOW | getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        cmd = [pythonw_path(), str(repo / "tools" / "publish_update.py"), str(repo)]
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000 if os.name == "nt" else 0)

        def start(extra):
            subprocess.Popen(cmd, creationflags=flags | extra, close_fds=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        try:  # leave the scheduler's job so a long publish can't block or kill the next syncs
            start(breakaway)
            how = "publisher started"
        except OSError:  # the job forbids breakaway
            start(0)
            how = "publisher started inside the sync's job"
        try:
            if not _said_lately(repo, how):  # every 5 minutes while nothing changes: once an hour is enough
                _log(repo, how)
        except Exception:
            pass
        return True
    except Exception as e:
        try:
            _log(repo, f"publisher not started: {e}")
        except Exception:
            pass
        return False


def run(repo) -> SyncResult:
    """sync() with a lock (no overlapping runs), logging and a note on errors. Never raises."""
    repo = Path(repo).resolve()
    lock = repo / ".git" / "autosync.lock"
    try:
        if lock.exists() and time.time() - lock.stat().st_mtime < LOCK_STALE_S:
            return SyncResult(message="skipped: another sync is running")
        lock.write_text(str(os.getpid()))
        try:
            res = sync(repo)
        finally:
            lock.unlink(missing_ok=True)
    except Exception as e:  # network down, signed out, ...
        res = SyncResult(message=f"error: {e}")
        _write_note(repo, "Automatic GitHub sync could not finish. It retries by itself every few minutes.\n\n"
                          f"Last error:\n{e}\n\nIf this keeps happening, you may need to sign in to GitHub again:\n"
                          "push once from VS Code's Source Control panel and accept the sign-in window.\n")
    if res.message != "up to date":
        _log(repo, res.message)
    if not res.conflict and not res.message.startswith(("error:", "skipped:", "paused:")):
        _start_publisher(repo)  # good sync (or up to date): the publisher skips an unchanged commit itself
    return res


# ---- Set up the sync on a PC (double-click "Set up GitHub auto-sync.bat", once per PC) -------------------------

TASK_NAME = "PostTerra SketchMapper GitHub auto-sync"
EVERY_MINUTES = 5


def pythonw_path() -> str:
    """The windowless Python for the scheduled task, so no console window ever flashes."""
    exe = Path(sys.executable)
    sibling = exe.with_name("pythonw.exe")
    # A Microsoft Store Python can't be started by its package path: use its WindowsApps alias instead.
    if sibling.exists() and "pythonsoftwarefoundation" not in str(exe).lower():
        return str(sibling)
    return shutil.which("pythonw") or (str(sibling) if sibling.exists() else str(exe))


def _ps_quote(text) -> str:
    return "'" + str(text).replace("'", "''") + "'"


def task_script(repo, minutes: int = EVERY_MINUTES, name: str = TASK_NAME, python: str | None = None) -> str:
    """PowerShell that registers the sync task: every few minutes and at sign-in, also on battery, never two at once."""
    repo = Path(repo).resolve()
    py = python or pythonw_path()
    args = f'"{repo / "tools" / "autosync.py"}" "{repo}"'
    return "; ".join([
        f"$a = New-ScheduledTaskAction -Execute {_ps_quote(py)} -Argument {_ps_quote(args)} -WorkingDirectory {_ps_quote(repo)}",
        f"$t1 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes {int(minutes)})",
        "$t2 = New-ScheduledTaskTrigger -AtLogOn -User ([Security.Principal.WindowsIdentity]::GetCurrent().Name)",
        "$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable"
        " -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew",
        f"Register-ScheduledTask -TaskName {_ps_quote(name)} -Action $a -Trigger $t1,$t2 -Settings $s"
        f" -Description {_ps_quote('Commits, pulls and pushes ' + str(repo) + ' to GitHub (tools/autosync.py).')}"
        " -Force | Out-Null",
    ])


def _powershell(script: str):
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                          capture_output=True, text=True, creationflags=NO_WINDOW, timeout=120)


def preflight(repo) -> tuple[list, list]:
    """Checks before switching the sync on. Returns (problems, files that the first sync will upload)."""
    repo = Path(repo).resolve()
    if not (repo / ".git").exists():
        return [f"{repo} is not a copy of the GitHub repository (it has no .git folder)."], []
    problems = []
    if _git(repo, "remote", "get-url", "origin", check=False).returncode != 0:
        problems.append("This copy has no GitHub address (no 'origin' remote).")
    elif _git(repo, "ls-remote", "-q", "origin", "HEAD", check=False, timeout=60).returncode != 0:
        problems.append("GitHub can't be reached from this PC, or you're not signed in. Push once from VS Code "
                        "(Source Control panel) or GitHub Desktop and accept the sign-in, then run this again.")
    if not _git(repo, "config", "user.name", check=False).stdout.strip():
        problems.append("Git doesn't know your name yet. Run:  git config --global user.name \"Your GitHub name\"")
    what = _busy(repo)
    if what:
        problems.append(f"Finish {what} first (VS Code's Source Control panel shows it).")
    pending = [line[3:] for line in _git(repo, "status", "--porcelain", "-uall", check=False).stdout.splitlines() if line]
    return problems, pending


def task_status(name: str = TASK_NAME) -> str | None:
    """The folder the sync task looks after on this PC, or None if it isn't set up."""
    r = _powershell(f"$t = Get-ScheduledTask -TaskName {_ps_quote(name)} -ErrorAction SilentlyContinue; "
                    "if ($t) { $t.Actions[0].WorkingDirectory }")
    folder = r.stdout.strip()
    return folder or None


def install(repo, ask: bool = True, name: str = TASK_NAME, minutes: int = EVERY_MINUTES) -> bool:
    """Check, show what will be uploaded, register the task, run the first sync. Returns True when it's on."""
    repo = Path(repo).resolve()
    print(f"GitHub auto-sync for {repo}\n")
    problems, pending = preflight(repo)
    if problems:
        print("Not switched on yet:\n" + "\n".join(f"  * {p}" for p in problems))
        return False
    if pending:
        print(f"The first sync uploads {len(pending)} changed file(s) from this PC to GitHub, for example:")
        print("\n".join(f"    {p}" for p in pending[:15]) + ("\n    ..." if len(pending) > 15 else ""))
        print("Files in .gitignore and files over 50 MB are never uploaded.\n")
    old = task_status(name)
    if old and Path(old).resolve() != repo:
        print(f"This replaces the sync for {old} (one folder per PC).\n")
    if ask and input(f"Sync this folder with GitHub every {minutes} minutes from now on? [Y/n] ").strip().lower() \
            not in ("", "y", "yes"):
        print("Nothing changed.")
        return False
    r = _powershell(task_script(repo, minutes, name))
    if r.returncode != 0:
        print("Windows refused to add the sync task:\n" + (r.stderr or r.stdout).strip())
        return False
    print(f"\nOn: this folder now commits, pulls and pushes every {minutes} minutes and when you sign in.")
    print("First sync now... " + run(repo).message)
    print(f"\nIf a sync ever pauses, {NOTE} appears in this folder and says why. Log: .git/autosync.log")
    return True


def uninstall(name: str = TASK_NAME) -> bool:
    return _powershell(f"Unregister-ScheduledTask -TaskName {_ps_quote(name)} -Confirm:$false").returncode == 0


def main(argv: list) -> int:
    flags = {a for a in argv if a.startswith("--")}
    rest = [a for a in argv if not a.startswith("--")]
    target = Path(rest[0]) if rest else Path(__file__).resolve().parent.parent
    if "--install" in flags:
        return 0 if install(target, ask="--yes" not in flags) else 1
    if "--uninstall" in flags:
        ok = uninstall()
        print("Auto-sync is off on this PC." if ok else "Auto-sync wasn't set up on this PC.")
        return 0 if ok else 1
    if "--status" in flags:
        folder = task_status()
        print(f"Auto-sync is on for {folder}" if folder else "Auto-sync is off on this PC.")
        return 0
    print(run(target).message)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
