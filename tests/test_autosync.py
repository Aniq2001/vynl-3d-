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
