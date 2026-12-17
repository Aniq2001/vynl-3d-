"""The PostTerra feedback dashboard (server/feedback_dashboard): the Google side's own tests (Node), the one file the
owner pastes is up to date, the page loads nothing from outside, and in a real browser (headless Edge or Chrome:
nothing on the screen) report text shows as text, never as page code."""
import html
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DASH = ROOT / "server" / "feedback_dashboard"


def _build():
    spec = importlib.util.spec_from_file_location("feedback_dashboard_build", DASH / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _browser():
    for name in ("chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",  # first: Edge 159 gave empty pages
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(p).is_file():
            return p
    return None


def test_node_tests_pass():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    tests = [str(DASH / "test" / "server.test.js"), str(DASH / "test" / "dashboard.test.js")]
    run = subprocess.run([node, "--test", "--test-reporter=tap", *tests], capture_output=True, text=True,
                         encoding="utf-8", timeout=120)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]
    assert re.search(r"^# fail 0$", run.stdout, re.M)


def test_bundle_is_up_to_date():
    built = _build().build(text_only=True)
    assert (DASH / "PostTerraFeedback.gs").read_text(encoding="utf-8") == built, "run server/feedback_dashboard/build.py"
    assert "var DASHBOARD_HTML = " in built and "function doPost(e)" in built


def test_page_loads_nothing_from_outside():
    page = _build().page_html()
    for bad in ('src="http', "src='http", 'href="http', "href='http", "<link", "@import", "url(http"):
        assert bad not in page, bad
    js = (DASH / "dashboard.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "</script" not in js.lower() and "insertAdjacentHTML" not in js


REPORTS = [
    {"id": "aaaaaaaaaaa1", "received": "2026-12-09T06:02:00.000Z", "created": "2026-12-09T14:02:00", "kind": "Problem",
     "rating": 2, "message": "<img src=x onerror=alert(1)><script>alert(2)</script>\nsecond line",
     "contact": "a@b.co?bcc=x@y.z", "details": "App version: 0.1.0", "picture": False, "status": "New", "note": "",
     "changedBy": "", "changedAt": ""},
    {"id": "aaaaaaaaaaa2", "received": "2026-12-09T03:40:00.000Z", "created": "2026-12-09T11:40:00", "kind": "Idea",
     "rating": 0, "message": "More door styles, please", "contact": "ali@example.com", "details": "",
     "picture": False, "status": "Seen", "note": "", "changedBy": "", "changedAt": ""},
    {"id": "aaaaaaaaaaa3", "received": "2026-12-08T10:15:00.000Z", "created": "2026-12-08T18:15:00", "kind": "Praise",
     "rating": 5, "message": "The festive themes are lovely", "contact": "", "details": "", "picture": False,
     "status": "Done", "note": "thanked", "changedBy": "", "changedAt": ""},
]


OPEN_FIRST = """<script>(function () { var t = setInterval(function () { var r = document.querySelector('.row');
if (r) { clearInterval(t); r.click(); } }, 20); })();</script>"""


def render(tmp_path: Path, data: dict, size: str = "1280,900", shot: Path | None = None, dark: bool = False,
           extra: str = "") -> str:
    """The page with *data* behind a stand-in google.script.run, after its script ran (and *extra*, a script put at
    the end of the page): the DOM as HTML (or a picture saved to *shot*)."""
    exe = _browser()
    if not exe:
        pytest.skip("no Edge or Chrome")
    fake = (DASH / "test" / "fake_run.js").read_text(encoding="utf-8")
    data_js = json.dumps(data).replace("</", "<\\/")  # a report's own "</script>" must not end this test's script
    page = _build().page_html().replace(
        "<head>", "<head><script>window.FAKE_DATA = " + data_js + "; window.alert = function () { "
        "document.documentElement.setAttribute('data-alerted', '1'); };</script><script>" + fake + "</script>", 1)
    page = page.replace("</body>", extra + "</body>", 1)
    page = page.replace("%PT_OPENED_AS%", html.escape(data.get("openedAs", "")), 1)  # as the script's doGet does
    f = tmp_path / "page.html"
    f.write_text(page, encoding="utf-8")
    args = [exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            f"--user-data-dir={tmp_path / 'profile'}", f"--window-size={size}", "--virtual-time-budget=4000",
            "--hide-scrollbars"]
    if dark:
        args.append("--force-dark-mode")
    args += [f"--screenshot={shot}"] if shot else ["--dump-dom"]
    run = subprocess.run(args + [f.as_uri()], capture_output=True, text=True, encoding="utf-8", timeout=90)
    return run.stdout


def _known_scripts_out(dom: str) -> str:
    """The DOM without the three scripts this check put there (the data, the stand-in, the page's own): any other
    script, or an img with onerror, would be report text that became page code."""
    def drop(m):
        body = m.group(1).lstrip()
        known = (body.startswith("window.FAKE_DATA") or "window.google = { script" in body or
                 "var PT = (function" in body or body.startswith("(function () { var t = setInterval"))
        return "" if known else m.group(0)
    return re.sub(r"<script>(.*?)</script>", drop, dom, flags=re.S)


def test_page_shows_reports_as_text(tmp_path):
    dom = _known_scripts_out(render(tmp_path, {"reports": REPORTS, "canEdit": True}))
    assert dom.count('class="row') == 3, dom[-2000:]
    assert "1 new · 3 in all" in dom
    assert "&lt;img src=x onerror=alert(1)&gt;" in dom
    assert "data-alerted" not in dom, "report text ran as page code"
    assert not re.search(r"<img[^>]*onerror", dom)
    assert not re.search(r"<script>alert", dom)
    assert "mailto:a@b.co" not in dom  # the odd contact gives no Write back


def test_page_tells_people_without_access(tmp_path):
    dom = render(tmp_path, {"reports": [], "noAccess": True, "me": "mate@example.com",
                            "openedAs": "mate@example.com"})
    assert "You're signed in as mate@example.com" in dom
    assert "share the Drive folder named PostTerra feedback with mate@example.com" in dom
    assert "it must be the folder" in dom  # the script has the same name; sharing it gives no access


def test_page_spots_several_signed_in_accounts(tmp_path):
    dom = render(tmp_path, {"reports": [], "noAccess": True, "me": "b@example.com", "openedAs": "a@example.com"})
    assert "Signed in to more than one Google account" in dom
    assert "This page opened as a@example.com, but Google ran it as b@example.com" in dom
    assert "private (Incognito) window" in dom


def test_page_asks_for_the_permission_left_unticked(tmp_path):
    url = "https://accounts.google.com/o/oauth2/auth?client_id=fake"
    dom = render(tmp_path, {"reports": [], "needsPermission": url, "openedAs": "mate@example.com"})
    assert "Google needs your permission" in dom
    assert f'href="{url}"' in dom and "Select all" in dom


def test_page_never_links_an_odd_permission_address(tmp_path):
    dom = render(tmp_path, {"reports": [], "needsPermission": "javascript:alert(1)"})
    assert "Google needs your permission" in dom
    assert 'href="javascript' not in dom
    assert "myaccount.google.com/permissions" in dom  # the way to do it by hand


def test_page_says_when_setup_has_not_run(tmp_path):
    dom = render(tmp_path, {"reports": [], "notSetUp": True})
    assert "Not set up yet" in dom


def test_page_shows_where_it_moved(tmp_path):
    dom = render(tmp_path, {"reports": REPORTS, "canEdit": True,
                            "moved": "https://script.google.com/macros/s/NEW/exec"})
    assert "This dashboard has moved." in dom and 'href="https://script.google.com/macros/s/NEW/exec"' in dom


def _calls(dom: str) -> list[str]:
    """The page's calls to the script, as the stand-in noted them: 'name[args]'."""
    m = re.search(r'data-calls="([^"]*)"', dom)
    return html.unescape(m.group(1)).split(" | ") if m else []


def test_an_opened_report_shows_as_text_and_marks_only_a_new_one(tmp_path):
    pic = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=="
    data = {"reports": [dict(REPORTS[0], picture=True)], "canEdit": True, "pictures": {"aaaaaaaaaaa1": pic}}
    dom = _known_scripts_out(render(tmp_path, data, extra=OPEN_FIRST))
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in dom and "second line" in dom  # the whole message, as text
    assert "data-alerted" not in dom and not re.search(r"<img[^>]*onerror", dom)
    assert "a@b.co?bcc=x@y.z" in dom and "mailto:" not in dom and "Write back" not in dom
    calls = _calls(dom)
    assert 'ptMark["aaaaaaaaaaa1","Seen","New"]' in calls, calls  # opening it marks it Seen only if still New
    assert sum(c.startswith("ptPicture") for c in calls) == 1, calls  # not fetched again after the redraw
    assert pic in dom


def test_a_plain_contact_gets_write_back(tmp_path):
    dom = render(tmp_path, {"reports": [REPORTS[1]], "canEdit": True}, extra=OPEN_FIRST)
    assert 'href="mailto:ali@example.com?subject=Your%20SketchMapper%20feedback"' in dom


TYPE_DURING_THE_ROUND_TRIP = OPEN_FIRST + """<script>(function () { var t = setInterval(function () {
var n = document.querySelector('textarea'); if (!n) return; clearInterval(t); n.focus(); n.value = 'half a note';
setTimeout(function () { var m = document.querySelector('textarea');
document.documentElement.setAttribute('data-note', m.value + '|' + (document.activeElement === m)); }, 1500);
}, 5); })();</script>"""


def test_a_note_being_typed_survives_a_redraw(tmp_path):
    data = {"reports": [REPORTS[0]], "canEdit": True, "delay": 300}  # the auto-Seen answer redraws the report
    dom = render(tmp_path, data, extra=TYPE_DURING_THE_ROUND_TRIP)
    assert any(c.startswith("ptMark") for c in _calls(dom)), _calls(dom)
    assert 'data-note="half a note|true"' in dom


def test_an_opened_report_shows_every_picture_and_the_video(tmp_path):
    pics = [f"data:image/jpeg;base64,/9j/4AAQSkZJRgABA{c}==" for c in "QRS"]
    url = "https://drive.google.com/file/d/vid1/view"
    data = {"reports": [dict(REPORTS[0], picture=True, pictures=3, video="ready", videoUrl=url)], "canEdit": True,
            "pictures": {"aaaaaaaaaaa1": pics}}
    dom = _known_scripts_out(render(tmp_path, data, extra=OPEN_FIRST))
    for p in pics:
        assert p in dom
    assert sum(c.startswith("ptPicture") for c in _calls(dom)) == 3  # each fetched once
    link = re.search(r'<a [^>]*href="https://drive.google.com/file/d/vid1/view"[^>]*>([^<]*)</a>', dom)
    assert link and link.group(1) == "Open the video in Google Drive"
    assert 'target="_blank"' in link.group(0) and 'rel="noopener"' in link.group(0)
    assert "🎬" in dom


def test_a_video_on_its_way_or_lost_says_so(tmp_path):
    arriving = dict(REPORTS[0], video="arriving 3 of 7", videoUrl="")
    dom = render(tmp_path, {"reports": [arriving], "canEdit": True}, extra=OPEN_FIRST)
    assert "Video arriving (3 of 7 pieces)" in dom and "drive.google.com" not in dom
    lost = dict(REPORTS[0], video="missing", videoUrl="javascript:alert(1)")
    (tmp_path / "2").mkdir()
    dom = render(tmp_path / "2", {"reports": [lost], "canEdit": True}, extra=OPEN_FIRST)
    assert "The video did not arrive" in dom and 'href="javascript' not in dom


def test_setup_doc_explains_updating_the_script():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "feedback-setup.md").read_text(encoding="utf-8")
    flat = lambda text: " ".join(text.split())  # the guide's lines wrap anywhere
    part = flat(doc.split("## Updating the script", 1)[1].split("\n## ", 1)[0])
    for words in ("Code.gs", "setup", "New version", "each", "stay the same", "old account", "pictures or a video"):
        assert words in part, words
    for limit in ("5 pictures", "25 MB", "100 MB of pictures a day", "300 MB of videos a day", "1 GB"):
        assert limit in flat(doc), limit
    assert "Videos" in doc.split("## What you will have", 1)[1].split("\n## ", 1)[0]
