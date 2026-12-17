"""The review jobs of the SketchMapper community's PRIVATE intake repository (run by .github/workflows/*.yml).

    python tools/community_jobs.py check submissions/<id>.json [--out comment.md]   # on every pull request
    python tools/community_jobs.py publish submissions/<id>.json --public <dir>     # when one is merged
    python tools/community_jobs.py takedown <id> --public <dir>                     # by hand
    python tools/community_jobs.py rebuild-index --public <dir>

The checks are tools/presets.py, a byte copy of the app's own presets.py, and catalogue/designs.json says which
designs, sizes and theme fields exist; both are written by the app (python -m postterra_sketchmapper.community
--export-checks <this repository>) and never edited by hand. A preset is data only: nothing in it is ever run.
The file waiting at the relay is fetched with the JOBS_SECRET header, only from RELAY_URL."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import presets  # noqa: E402  (tools/presets.py, the app's checks)

HERE = Path(__file__).resolve().parent.parent
ID = re.compile(r"^[a-z0-9-]{1,48}$")


class CheckFailed(ValueError):
    pass


def catalogue() -> dict:
    return json.loads((HERE / "catalogue" / "designs.json").read_text(encoding="utf-8"))


def _safe_id(pid) -> str:
    if not isinstance(pid, str) or not ID.match(pid):
        raise ValueError(f"not a preset id: {pid!r}")
    return pid


def relay_fetcher(relay_url: str, secret: str):
    """fetch(url) -> bytes for files waiting at the relay; any other address is refused."""
    relay_url = str(relay_url or "").rstrip("/")
    if not relay_url.startswith("https://"):
        raise ValueError("RELAY_URL must be the relay's https:// address")

    def fetch(url: str) -> bytes:
        prefix = relay_url + "/pending/"
        if not url.startswith(prefix):
            raise ValueError(f"the file must come from the relay ({prefix}...)")
        _safe_id(url[len(prefix):])
        req = urllib.request.Request(url, headers={"X-Jobs-Secret": secret, "User-Agent": "sketchmapper-community-jobs"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read(presets.MAX_PACKED + 1)
        if len(data) > presets.MAX_PACKED:
            raise CheckFailed("the file is bigger than 8 MB")
        return data

    return fetch


def _load(submission_json, fetch_file):
    sub = json.loads(Path(submission_json).read_text(encoding="utf-8"))
    if not isinstance(sub, dict):
        raise CheckFailed("the submission is not readable")
    pid = _safe_id(sub.get("id"))
    if Path(submission_json).stem != pid:
        raise CheckFailed("the submission's file name and id differ")
    data = fetch_file(str(sub.get("file", "")))
    if len(data) != sub.get("size") or hashlib.sha256(data).hexdigest() != sub.get("sha256"):
        raise CheckFailed("the file at the relay does not match the submission (size or sha256)")
    preset, warnings = presets.read_preset(data, catalogue(), unknown_key="warn")
    for key in ("name", "kind", "category", "author"):
        if str(sub.get(key, "")) != str(preset.meta.get(key, "")):
            raise CheckFailed(f"preset.json and the submission differ in {key}")
    picture = Path(submission_json).with_suffix(".png")  # what the owner looks at in the pull request
    if not picture.is_file() or hashlib.sha256(picture.read_bytes()).digest() != hashlib.sha256(
            preset.files["thumb.png"]).digest():
        raise CheckFailed("the picture in the pull request is not the preset's own picture (thumb.png), "
                          "the one the Community tab would show")
    return sub, data, preset, warnings


def _what(preset) -> str:
    m = preset.meta
    if preset.kind == "design":
        d = m["design"]
        parts = ", ".join(d.get("parts", {})) or "none"
        sizes = ", ".join(f"{k} {v:g}" for k, v in d.get("values", {}).items())
        return f"design `{d.get('key')}` ({sizes}); painted parts: {parts}"
    if preset.kind == "component":
        c = m["component"]
        n = c.get("counts", {})
        size = " x ".join(f"{v:g}" for v in c.get("size", [])) or "?"
        return (f"component `{c.get('definition')}`, {size} m: {n.get('buildings', 0)} buildings, "
                f"{n.get('models', 0)} models, {n.get('triangles', 0):,} triangles")
    if preset.kind == "material":
        tile = m["material"].get("tile", [0, 0])
        return f"material, tiled every {tile[0]:g} x {tile[1]:g} m"
    return f"theme ({m['theme'].get('base')} base)"


def check(submission_json, fetch_file, save=None, auto=False) -> tuple[bool, str]:
    """(passed, a Markdown comment for the pull request). *save*: where to keep the checked file for the owner to
    open (the workflow uploads it as the check's artifact). *auto*: it is published as soon as it passes."""
    try:
        sub, data, preset, warnings = _load(submission_json, fetch_file)
    except (presets.PresetError, CheckFailed, ValueError, KeyError, OSError) as e:
        return False, f"**Check failed**: {e}\n\nClose this pull request (reject), or ask the sender for a new file."
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_bytes(data)
    m = preset.meta
    rows = [("Name", m["name"]), ("Kind", preset.kind), ("Category", m["category"]),
            ("Author", m.get("author") or "(no name)"), ("Size", f"{len(data) / 1024:.1f} KB"),
            ("What", _what(preset)), ("Tags", ", ".join(m.get("tags", [])) or "-"),
            ("Made with", f"SketchMapper {m.get('app_version', '?')}")]
    lines = ["**Check passed**: the file follows every rule (data only, sizes and pictures within the limits).", "",
             "| | |", "|---|---|"]
    lines += [f"| {k} | {str(v).replace('|', '/')} |" for k, v in rows]
    if m.get("description"):
        lines += ["", "> " + m["description"].replace("\n", "\n> ")]
    if warnings:
        lines += ["", "Warnings:"] + [f"- {w}" for w in warnings]
    if auto:
        lines += ["", "It is being published now (CC0). To see every texture and part, not only the picture, open the "
                  f"file itself: this run's **Artifacts** hold `{sub['id']}{presets.SUFFIX}`, for **File > Import "
                  "preset file...** in SketchMapper.",
                  "", f"If it should not be there: **Actions > Take down preset > Run workflow**, id `{sub['id']}`."]
        return True, "\n".join(lines)
    lines += ["", "Before merging, open the file itself: this run's **Artifacts** (Actions > this check) hold "
              f"`{sub['id']}{presets.SUFFIX}`. Open it in SketchMapper with **File > Import preset file...** and look "
              "at every texture and part, not only the picture.",
              "", "**Merge** to publish it (CC0), **close** to reject it."]
    return True, "\n".join(lines)


def publish(submission_json, fetch_file, public_dir, now=None) -> str:
    """Publish an approved submission into the public repository folder *public_dir*; returns its id."""
    sub, data, preset, _warnings = _load(submission_json, fetch_file)
    pid = sub["id"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members["preset.json"] = json.dumps(dict(preset.meta, id=pid), indent=1, ensure_ascii=False).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, blob in members.items():
            z.writestr(name, blob)
    final = buf.getvalue()
    presets.read_preset(final, catalogue(), unknown_key="warn")
    folder = Path(public_dir) / "presets" / pid
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{pid}{presets.SUFFIX}").write_bytes(final)
    (folder / "thumb.png").write_bytes(preset.files["thumb.png"])
    rebuild_index(public_dir, now)
    return pid


def takedown(public_dir, preset_id, now=None) -> None:
    """Take an approved preset down: its folder goes and index.json no longer lists it."""
    folder = Path(public_dir) / "presets" / _safe_id(preset_id)
    if folder.is_dir():
        shutil.rmtree(folder)
    rebuild_index(public_dir, now)


def rebuild_index(public_dir, now=None) -> dict:
    """index.json from the presets in the public repository folder (newest first)."""
    public = Path(public_dir)
    rows = []
    for folder in sorted((public / "presets").glob("*")) if (public / "presets").is_dir() else []:
        pid = folder.name
        path = folder / f"{pid}{presets.SUFFIX}"
        if not ID.match(pid) or not path.is_file():
            continue
        data = path.read_bytes()
        try:
            preset, _w = presets.read_preset(data, catalogue(), unknown_key="warn")
        except presets.PresetError as e:
            print(f"left out of the index: {pid}: {e}", file=sys.stderr)
            continue
        m = preset.meta
        rows.append({"id": pid, "kind": preset.kind, "name": m["name"], "category": m["category"],
                     "author": m.get("author", ""), "tags": m.get("tags", []), "description": m.get("description", ""),
                     "thumb": f"presets/{pid}/thumb.png", "file": f"presets/{pid}/{pid}{presets.SUFFIX}",
                     "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "created": m.get("created", "")})
    rows.sort(key=lambda r: (r["created"], r["name"].casefold()), reverse=True)
    when = now or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index = {"format": 1, "updated": when, "presets": rows}
    public.mkdir(parents=True, exist_ok=True)
    (public / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return index


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="community_jobs.py", description="SketchMapper community review jobs.")
    sub = p.add_subparsers(dest="job", required=True)
    c = sub.add_parser("check")
    c.add_argument("submission")
    c.add_argument("--out")
    c.add_argument("--save", help="keep the checked file here, for the owner to open")
    c.add_argument("--auto", action="store_true", help="say that it is published as soon as it passes")
    u = sub.add_parser("publish")
    u.add_argument("submission")
    u.add_argument("--public", required=True)
    t = sub.add_parser("takedown")
    t.add_argument("id")
    t.add_argument("--public", required=True)
    r = sub.add_parser("rebuild-index")
    r.add_argument("--public", required=True)
    args = p.parse_args(argv)
    if args.job in ("check", "publish"):
        fetch = relay_fetcher(os.environ.get("RELAY_URL", ""), os.environ.get("JOBS_SECRET", ""))
    if args.job == "check":
        ok, comment = check(args.submission, fetch, save=args.save, auto=args.auto)
        if args.out:
            Path(args.out).write_text(comment + "\n", encoding="utf-8")
        else:
            print(comment)
        return 0 if ok else 1
    if args.job == "publish":
        print(publish(args.submission, fetch, args.public))
    elif args.job == "takedown":
        takedown(args.public, args.id)
    else:
        rebuild_index(args.public)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
