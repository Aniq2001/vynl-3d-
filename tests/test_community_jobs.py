"""The intake repository's review jobs (community_service/intake/tools/community_jobs.py), run from a folder laid
out as the intake repository is (--export-checks wrote tools/presets.py and catalogue/designs.json): a good
submission passes the check and a changed or rule-breaking one fails it with the rule named; publishing writes the
preset (with its id) and its picture into the public repository and an index.json the app reads and downloads from;
a takedown removes it; a design key the catalogue doesn't know only warns; the file is fetched only from the relay."""
import hashlib
import importlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper import community as cm
from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import presets as pr

JOBS = Path(__file__).resolve().parent.parent / "community_service" / "intake" / "tools" / "community_jobs.py"
RELAY = "https://relay.example.workers.dev"


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    intake = tmp_path_factory.mktemp("intake")
    cm.export_checks(intake)
    shutil.copyfile(JOBS, intake / "tools" / "community_jobs.py")
    sys.path.insert(0, str(intake / "tools"))
    try:
        sys.modules.pop("community_jobs", None)
        sys.modules.pop("presets", None)
        yield importlib.import_module("community_jobs")
    finally:
        sys.path.remove(str(intake / "tools"))
        sys.modules.pop("community_jobs", None)
        sys.modules.pop("presets", None)


def _thumb():
    buf = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), (60, 130, 90)).save(buf, format="PNG")
    return buf.getvalue()


def _material(name="Teak"):
    img = np.zeros((16, 16, 3), np.uint8)
    img[::2] = (150, 100, 60)
    info = {"name": name, "category": "Materials", "description": "Boards.", "tags": ["wood"], "author": "Ali"}
    return pu.make_material_preset(name, img, (0.5, 1.0), info, _thumb())


def _submission(folder, pid, data):
    meta = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("preset.json"))
    sub = {k: meta[k] for k in ("name", "author", "kind", "category", "description", "tags")}
    sub.update(id=pid, file=f"{RELAY}/pending/{pid}", size=len(data), sha256=hashlib.sha256(data).hexdigest(),
               received="2026-12-07T10:00:00Z")
    path = Path(folder) / "submissions" / f"{pid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sub))
    path.with_suffix(".png").write_bytes(zipfile.ZipFile(io.BytesIO(data)).read("thumb.png"))  # as the app sends it
    return path


def _with_member(data, name, blob):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members[name] = blob
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in members.items():
            z.writestr(n, b)
    return buf.getvalue()


def test_check_passes_good_and_fails_bad_submission(jobs, tmp_path):
    data = _material()
    path = _submission(tmp_path, "teak-1a2b3c", data)
    ok, comment = jobs.check(path, lambda url: data)
    assert ok and "Check passed" in comment and "Teak" in comment and "material" in comment
    ok, comment = jobs.check(path, lambda url: data + b"x")
    assert not ok and "does not match" in comment
    bad = _with_member(data, "run.py", b"print('hi')")
    path = _submission(tmp_path, "teak-2b3c4d", bad)
    ok, comment = jobs.check(path, lambda url: bad)
    assert not ok and "Check failed" in comment and "not allowed in a preset: run.py" in comment
    sub = json.loads(path.read_text())
    good_path = _submission(tmp_path, "teak-3c4d5e", data)
    sub = json.loads(good_path.read_text())
    sub["name"] = "Something else"
    good_path.write_text(json.dumps(sub))
    ok, comment = jobs.check(good_path, lambda url: data)
    assert not ok and "name" in comment


def test_publish_writes_files_and_index(jobs, tmp_path):
    data = _material()
    public = tmp_path / "public"
    pid = jobs.publish(_submission(tmp_path, "teak-1a2b3c", data), lambda url: data, public)
    assert pid == "teak-1a2b3c"
    written = (public / "presets" / pid / f"{pid}.ptpreset").read_bytes()
    assert pr.read_preset(written, pu.catalogue())[0].meta["id"] == pid
    assert (public / "presets" / pid / "thumb.png").read_bytes() == _thumb()
    index = json.loads((public / "index.json").read_text())
    assert index["format"] == 1 and [e["id"] for e in index["presets"]] == [pid]
    entry = index["presets"][0]
    assert entry["sha256"] == hashlib.sha256(written).hexdigest() and entry["size"] == len(written)
    assert entry["file"] == f"presets/{pid}/{pid}.ptpreset" and entry["thumb"] == f"presets/{pid}/thumb.png"

    class PublicSite:  # the app downloading from the public repository
        def get(self, url, done):
            rel = url[len(cm.RAW_BASE):]
            p = public / rel
            done(p.read_bytes() if url.startswith(cm.RAW_BASE) and p.is_file() else None, False)

    c = cm.Community(PublicSite(), tmp_path / "app")
    got = []
    c.refresh(lambda entries, status: got.append((entries, status)))
    entries, status = got[0]
    assert status == "online" and [e.id for e in entries] == [pid]
    c.download(entries[0], lambda preset, status: got.append((preset, status)))
    preset, status = got[1]
    assert status == "ok" and pu.material_of(preset)[0] == "Teak"


def test_takedown_removes_and_reindexes(jobs, tmp_path):
    public = tmp_path / "public"
    teak, oak = _material("Teak"), _material("Oak")
    jobs.publish(_submission(tmp_path, "teak-1a2b3c", teak), lambda url: teak, public)
    jobs.publish(_submission(tmp_path, "oak-4d5e6f", oak), lambda url: oak, public)
    assert {e["id"] for e in json.loads((public / "index.json").read_text())["presets"]} == {"teak-1a2b3c",
                                                                                             "oak-4d5e6f"}
    jobs.takedown(public, "teak-1a2b3c")
    assert not (public / "presets" / "teak-1a2b3c").exists()
    assert [e["id"] for e in json.loads((public / "index.json").read_text())["presets"]] == ["oak-4d5e6f"]
    with pytest.raises(ValueError):
        jobs.takedown(public, "../../etc")


def test_unknown_key_only_warns_in_check(jobs, tmp_path):
    prj_data = _door_preset()
    meta = json.loads(zipfile.ZipFile(io.BytesIO(prj_data)).read("preset.json"))
    meta["design"]["key"] = "door_from_the_future"
    data = _with_member(prj_data, "preset.json", json.dumps(meta).encode())
    ok, comment = jobs.check(_submission(tmp_path, "future-door-aaaaaa", data), lambda url: data)
    assert ok and "door_from_the_future" in comment and "catalogue" in comment


def _door_preset():
    from shapely.geometry import box

    from postterra_sketchmapper import design_materials as dm
    from postterra_sketchmapper import designs as ds
    from postterra_sketchmapper.project import Project

    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 12, 8), 9.0)
    _b, _g, m = ds.place_in_wall(prj, "door_panel", b.id, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    img = np.zeros((8, 8, 3), np.uint8)
    img[::2] = (150, 100, 60)
    dm.paint_part(prj, m.id, 1, img)
    info = {"name": "Teak door", "category": "Doors", "description": "", "tags": [], "author": "Ali"}
    return pu.make_preset(prj, [], [m.id], info, _thumb())


def test_cli_fetch_only_from_the_relay(jobs):
    fetch = jobs.relay_fetcher(RELAY, "jobs-secret")
    with pytest.raises(ValueError):
        fetch("https://elsewhere.example/pending/teak-1a2b3c")
    with pytest.raises(ValueError):
        fetch(RELAY + "/pending/../../secrets")
    with pytest.raises(ValueError):
        jobs.relay_fetcher("", "jobs-secret")


def test_relay_build_files_are_never_committed():
    """SETUP step 5 runs npm install / wrangler in community_service/relay inside this auto-synced checkout: the
    dependency tree, wrangler's state and a local secrets file must be ignored by git, or the auto-sync pushes them."""
    import subprocess

    root = Path(__file__).resolve().parents[1]
    for rel in ("community_service/relay/node_modules/wrangler/package.json", "community_service/relay/.wrangler/state",
                "community_service/relay/.dev.vars"):
        r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=root)
        assert r.returncode == 0, f"{rel} is not ignored"


def test_check_fails_when_the_pull_requests_picture_is_not_the_presets_own(jobs, tmp_path):
    """The owner approves on the picture in the pull request: it must be the preset's own thumb.png, the one the
    Community tab will show (a pleasant picture in the request and another inside the file is refused)."""
    data = _material()
    path = _submission(tmp_path, "teak-4d5e6f", data)
    other = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), (200, 20, 20)).save(other, format="PNG")
    path.with_suffix(".png").write_bytes(other.getvalue())
    ok, comment = jobs.check(path, lambda url: data)
    assert not ok and "picture" in comment
    path.with_suffix(".png").unlink()
    ok, comment = jobs.check(path, lambda url: data)
    assert not ok and "picture" in comment


def test_check_saves_the_file_for_the_owner_to_open(jobs, tmp_path):
    """The check keeps the fetched file (uploaded as the check's artifact) so the owner can open it with Import
    preset file before merging and see every texture in it, not only the tile picture."""
    data = _material()
    path = _submission(tmp_path, "teak-7a8b9c", data)
    keep = tmp_path / "review" / "teak-7a8b9c.ptpreset"
    ok, comment = jobs.check(path, lambda url: data, save=keep)
    assert ok and keep.read_bytes() == data and "Import preset file" in comment


def _workflow(name):
    import yaml

    wf = yaml.safe_load((JOBS.parents[1] / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True)  # YAML reads the word on as yes
    return wf


def test_a_preset_that_passes_the_check_is_published_by_itself():
    """Anthony's choice of 2026-12-14: no approving by hand. A merge made by a workflow starts no other workflow, so
    the check's own run publishes, and then merges; the repository variable AUTO_PUBLISH = off goes back to
    approving by hand."""
    check, publish = _workflow("check.yml"), _workflow("publish.yml")
    job = check["jobs"]["publish"]
    assert job["needs"] == "check" and job["uses"] == "./.github/workflows/publish.yml"
    assert job["if"] == "vars.AUTO_PUBLISH != 'off'" and job["secrets"] == "inherit"
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert "workflow_call" in publish["on"] and publish["on"]["pull_request"]["types"] == ["closed"]
    rule = publish["jobs"]["publish"]["if"]
    assert "github.event.action != 'closed'" in rule and "merged == true" in rule and "submit/" in rule
    steps = {s.get("name"): s for s in publish["jobs"]["publish"]["steps"]}
    names = list(steps)
    merge = steps["Merge the pull request"]
    assert names.index("Publish") < names.index("Merge the pull request")
    assert merge["if"] == "github.event.action != 'closed'" and "--match-head-commit" in merge["run"]


def test_what_is_published_is_what_was_checked():
    """Both jobs take the submission from the very commit the run is about, not from whatever the branch holds by
    then, and the tools always from main."""
    for name, job in (("check.yml", "check"), ("publish.yml", "publish")):
        steps = _workflow(name)["jobs"][job]["steps"]
        take = next(s for s in steps if s.get("name") == "Take the submission from the pull request")
        assert take["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
        assert 'git show "$HEAD_SHA:submissions/$ID.json"' in take["run"] and "pr/head" not in take["run"]
        assert "pull_request.head" not in str(steps[0]["with"]["ref"])


def test_the_comment_says_whether_it_goes_out_by_itself(jobs, tmp_path):
    data = _material("Teak")
    sub = _submission(tmp_path, "teak-1a2b3c", data)
    ok, by_hand = jobs.check(sub, lambda url: data)
    assert ok and "**Merge** to publish it" in by_hand
    ok, by_itself = jobs.check(sub, lambda url: data, auto=True)
    assert ok and "Merge" not in by_itself and "published now" in by_itself
    assert "Take down preset" in by_itself and "`teak-1a2b3c`" in by_itself


def test_publish_runs_are_never_dropped():
    """Merging presets back to back: GitHub keeps only one waiting run per concurrency group and cancels the rest,
    so publish.yml has no group; runs that cross push again on top of each other (publishing is the same however
    often it runs), so every approved preset goes out."""
    import yaml

    wf = yaml.safe_load((JOBS.parents[1] / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8"))
    assert "concurrency" not in wf
    run = next(s["run"] for s in wf["jobs"]["publish"]["steps"] if s.get("name") == "Publish")
    assert "for attempt in" in run and "git -C public push" in run
    assert "git -C public fetch" in run and "reset --quiet --hard" in run
    assert run.index("reset --quiet --hard") < run.index("community_jobs.py publish") < run.index("public push")
