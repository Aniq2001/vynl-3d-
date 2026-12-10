"""Help › Send feedback… without Qt (feedback.py): reports go as JSON to the team's private feedback page (a Google
Apps Script receiving address, server/feedback_dashboard) and count as sent only on its own answer; nothing extra
unless ticked (the picture too), home-folder paths become ~, the last error is kept short, reports wait in an outbox
(20 newest, 60 days) and go out at most 10 an hour, a saved report is one locked HTML page, and the sender says
sent / queued / limit / not set up. No internet: a fake fetcher, and local servers that answer like Google for the
app's real NetworkFetcher."""
import base64
import http.server
import json
import os
import threading
import time
import tomllib
from pathlib import Path

import pytest

import postterra_sketchmapper
from postterra_sketchmapper import feedback as fb

URL = "https://script.google.com/macros/s/AKfy_test-1/exec"
JPEG = b"\xff\xd8\xff\xe0" + b"\x07" * 60
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
OK = object()  # the script's own answer: {"ok": true, "id": <the id posted>}


def _ok(body: bytes):
    return json.dumps({"ok": True, "id": json.loads(body)["id"]}).encode(), 200, False


class FakeFetcher:
    def __init__(self, *answers):
        self.answers = list(answers) or [OK]
        self.posts = []

    def post(self, url, body, content_type, done, follow_redirects=True):
        self.posts.append((url, body, content_type, follow_redirects))
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        done(*(_ok(body) if a is OK else a))


def _msg(body: bytes) -> str:
    return json.loads(body)["message"]


class LaterFetcher:
    """Answers only when the test says so, like the real network."""

    def __init__(self, answer_for=lambda message, body: _ok(body)):
        self.posts, self.waiting, self.answer_for = [], [], answer_for

    def post(self, url, body, content_type, done, follow_redirects=True):
        self.posts.append(_msg(body))
        self.waiting.append((_msg(body), body, done))

    def answer(self, message):
        i = next(i for i, (m, _b, _d) in enumerate(self.waiting) if m == message)
        m, body, done = self.waiting.pop(i)
        done(*self.answer_for(m, body))

    def answer_all(self):
        while self.waiting:
            self.answer(self.waiting[0][0])


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


# ------------------------------------------------------------------ the receiving address
def test_receiver_ok():
    assert fb.receiver_ok(URL)
    assert fb.receiver_ok("https://script.google.com/macros/s/AKfycbz9-_Q/exec")
    for bad in ("", "   ", "http://script.google.com/macros/s/AKfy/exec", "https://evil.example/macros/s/AKfy/exec",
                "https://script.google.com/macros/s/AKfy/dev", "https://script.google.com/macros/s/AK fy/exec",
                "https://docs.google.com/forms/d/e/x/viewform", URL + "?x=1"):
        assert not fb.receiver_ok(bad), bad


def test_shipped_receiver_is_a_receiver():
    import ast  # read from the file: in tests the module's own RECEIVER_URL is blanked (conftest)
    tree = ast.parse(Path(fb.__file__).read_text(encoding="utf-8"))
    shipped = next(ast.literal_eval(n.value) for n in tree.body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RECEIVER_URL")
    assert shipped == "" or fb.receiver_ok(shipped)


def test_tests_never_reach_the_teams_real_feedback_page():
    assert fb.RECEIVER_URL == ""  # conftest blanks it: a test that clicks Send gets "kept", or its own stand-in


# ------------------------------------------------------------------ what is sent
def test_report_body_is_json_with_only_what_was_given():
    r = fb.Report(kind="Idea", message="Más luz & sombra", id="a1b2c3d4e5f6", created="2026-12-09T14:02:33")
    assert json.loads(fb.report_body(r)) == {"v": 1, "id": "a1b2c3d4e5f6", "created": "2026-12-09T14:02:33",
                                             "kind": "Idea", "rating": 0, "message": "Más luz & sombra",
                                             "contact": "", "details": ""}
    with_picture = fb.Report(kind="Problem", message="x", rating=2, contact=" me@example.com ",
                             details="d" * 9000, picture_jpeg=JPEG)
    got = json.loads(fb.report_body(with_picture))
    assert got["picture"] == base64.b64encode(JPEG).decode("ascii")
    assert got["contact"] == "me@example.com" and got["rating"] == 2 and len(got["details"]) == fb.MAX_DETAILS


def test_details_only_what_is_ticked():
    assert fb.details_text() == ""
    assert fb.details_text(version="0.1.0") == "App version: 0.1.0"
    err = {"when": "2026-12-09 14:02", "message": "Can't open x", "details": "Traceback…"}
    text = fb.details_text(version="0.1.0", graphics="Balanced", windows="Windows 11 (build 26300)", error=err)
    assert text.splitlines()[:4] == ["App version: 0.1.0", "Graphics: Balanced", "Windows: Windows 11 (build 26300)",
                                     "Last error (2026-12-09 14:02): Can't open x"]
    assert text.endswith("Traceback…")


def test_contact_ok():
    assert fb.contact_ok("") and fb.contact_ok("  ") and fb.contact_ok("me@example.com")
    assert not fb.contact_ok("me@") and not fb.contact_ok("me example.com") and not fb.contact_ok("a@b")
    assert not fb.contact_ok("x" * 120 + "@example.com")


def test_scrub_home_paths():
    assert fb.scrub(r'File "C:\Users\Anthony\Documents\x.py"') == r'File "~\Documents\x.py"'
    assert fb.scrub("c:/Users/aniq/AppData") == "~/AppData"
    assert fb.scrub(r"D:\\Users\\Someone\\x") == r"~\\x"
    assert fb.scrub("nothing personal") == "nothing personal"


def test_last_error_kept_scrubbed_and_trimmed(tmp_path):
    assert fb.last_error(tmp_path) is None
    fb.remember_error(tmp_path, "Can't open C:\\Users\\Anthony\\a.ptsm", "C:\\Users\\Anthony\\a.ptsm\n" + "x" * 50_000)
    e = fb.last_error(tmp_path)
    assert e["message"] == "Can't open ~\\a.ptsm"
    assert "Anthony" not in e["details"] and len(e["details"]) <= fb.MAX_ERROR
    assert len(e["when"]) == 16  # "YYYY-MM-DD HH:MM"


def test_scrub_never_cuts_another_users_name(monkeypatch):
    monkeypatch.setattr(fb.Path, "home", lambda: Path(r"C:\Users\Al"))
    assert fb.scrub(r"C:\Users\Alice\x and C:\Users\Al\y and C:\Users\Al") == r"~\x and ~\y and ~"


def test_last_error_is_trimmed_again_when_read(tmp_path):
    doc = {"when": "2026-12-09 14:02", "message": "m" * 1000, "details": r"C:\Users\Anthony\x " + "d" * 50_000}
    (tmp_path / "last_error.json").write_text(json.dumps(doc), encoding="utf-8")
    e = fb.last_error(tmp_path)
    assert len(e["message"]) <= 300 and len(e["details"]) <= fb.MAX_ERROR and "Anthony" not in e["details"]


def test_last_error_survives_a_broken_file(tmp_path):
    (tmp_path / "last_error.json").write_text("{", encoding="utf-8")
    assert fb.last_error(tmp_path) is None


def test_windows_version_is_short_and_plain():
    v = fb.windows_version()
    assert isinstance(v, str) and len(v) < 60
    if os.name == "nt":
        assert v.startswith("Windows ") and "build" in v


def test_version_matches_pyproject():
    root = Path(postterra_sketchmapper.__file__).resolve().parent.parent
    want = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert postterra_sketchmapper.__version__ == want == fb.app_version()


# ------------------------------------------------------------------ reports and the outbox
def test_report_json_round_trips_with_its_picture():
    r = fb.Report(kind="Idea", message="More doors", rating=3, contact="a@b.co", details="x", picture_jpeg=JPEG)
    d = r.to_json()
    assert d["picture"] == base64.b64encode(JPEG).decode("ascii") and len(r.id) == 12 and len(r.created) == 19
    back = fb.Report.from_json(json.loads(json.dumps(d)))
    assert (back.kind, back.message, back.rating, back.contact, back.details, back.id, back.created,
            back.picture_jpeg) == (r.kind, r.message, r.rating, r.contact, r.details, r.id, r.created, JPEG)
    assert "picture" not in fb.Report(kind="Idea", message="x").to_json()
    with pytest.raises(ValueError):
        fb.Report.from_json({"kind": "Idea"})
    with pytest.raises(ValueError):
        fb.Report.from_json({"kind": "Shouting", "message": "x", "id": "a" * 12, "created": "x"})
    for bad in (base64.b64encode(PNG).decode("ascii"), "@@@", 42,
                base64.b64encode(b"\xff\xd8\xff" + b"\x00" * fb.MAX_PICTURE).decode("ascii")):
        with pytest.raises(ValueError):
            fb.Report.from_json({**d, "picture": bad})


def test_outbox_keeps_the_picture(tmp_path):
    box = fb.Outbox(tmp_path)
    box.add(fb.Report(kind="Problem", message="with a picture", picture_jpeg=JPEG))
    assert box.items()[0].picture_jpeg == JPEG
    doc = {"queued_at": time.time(), "report": {**fb.Report(kind="Idea", message="png").to_json(),
                                                "picture": base64.b64encode(PNG).decode("ascii")}}
    (box.folder / "bbbbbbbbbbbb.json").write_text(json.dumps(doc), encoding="utf-8")
    assert [r.message for r in box.items()] == ["with a picture"]  # the PNG one was broken: dropped


def test_outbox_reports_from_the_form_version_still_go(tmp_path):
    old = {"queued_at": time.time(), "report": {"kind": "Idea", "message": "from 0.1.0", "rating": 2, "contact": "",
                                                "details": "", "id": "cccccccccccc", "created": "2026-12-09T10:00:00"}}
    (tmp_path / "outbox").mkdir()
    (tmp_path / "outbox" / "cccccccccccc.json").write_text(json.dumps(old), encoding="utf-8")
    f = FakeFetcher()
    done = []
    fb.Sender(f, tmp_path, URL).flush(done.append)
    assert done == [1] and json.loads(f.posts[0][1])["message"] == "from 0.1.0"


def test_outbox_keeps_20_newest_and_60_days(tmp_path):
    clock = Clock()
    box = fb.Outbox(tmp_path, now=clock)
    for i in range(25):
        box.add(fb.Report(kind="Idea", message=f"idea {i}"))
        clock.t += 1
    box.prune()
    assert [r.message for r in box.items()] == [f"idea {i}" for i in range(5, 25)]
    clock.t += 61 * 86400
    box.prune()
    assert box.items() == []


def test_outbox_skips_and_removes_a_broken_file(tmp_path):
    box = fb.Outbox(tmp_path)
    box.add(fb.Report(kind="Idea", message="good"))
    bad = box.folder / "zzzzzzzzzzzz.json"
    bad.write_text("{", encoding="utf-8")
    assert [r.message for r in box.items()] == ["good"]
    assert not bad.exists()


def test_html_escapes_and_locks_the_page():
    r = fb.Report(kind="Criticism", message="<script>alert(1)</script> & more", contact="<b>@x.co",
                  details="Windows: <i>")
    page = fb.report_html(r)
    assert "<script>alert" not in page and "&lt;script&gt;alert(1)&lt;/script&gt; &amp; more" in page
    assert "<b>@x.co" not in page and "<i>" not in page
    assert "default-src 'none'" in page and "data:image/jpeg" not in page
    shot = fb.report_html(fb.Report(kind="Problem", message="x", picture_jpeg=JPEG))
    assert "data:image/jpeg;base64," + base64.b64encode(JPEG).decode("ascii") in shot


def test_default_file_name():
    r = fb.Report(kind="Idea", message="x", created="2026-12-09T14:02:33")
    assert fb.default_file_name(r) == "SketchMapper feedback 2026-12-09 1402.html"


# ------------------------------------------------------------------ sending
def _send(sender, report):
    got = []
    sender.send(report, lambda state, sentence: got.append((state, sentence)))
    assert len(got) == 1
    return got[0]


def test_sender_not_set_up_keeps_the_report(tmp_path):
    f = FakeFetcher()
    s = fb.Sender(f, tmp_path, None)
    assert not s.ready()
    state, sentence = _send(s, fb.Report(kind="Idea", message="x"))
    assert state == "not_set_up" and "Save to file" in sentence and "e-mail" not in sentence and f.posts == []
    assert [r.message for r in fb.Outbox(tmp_path).items()] == ["x"]


@pytest.mark.parametrize("answer", [(None, 0, True), (b"", 0, False), (None, 0, False)])
def test_sender_offline_or_no_answer_keeps_the_report(tmp_path, answer):
    s = fb.Sender(FakeFetcher(answer), tmp_path, URL)
    state, sentence = _send(s, fb.Report(kind="Idea", message="x"))
    assert state == "queued" and "kept on this PC" in sentence
    assert len(fb.Outbox(tmp_path).items()) == 1


def test_sender_sent_empties_the_outbox(tmp_path):
    f = FakeFetcher()
    s = fb.Sender(f, tmp_path, URL)
    state, sentence = _send(s, fb.Report(kind="Praise", message="Great app"))
    assert state == "sent" and sentence.startswith("Sent")
    assert fb.Outbox(tmp_path).items() == []
    url, body, ctype, follow = f.posts[0]
    assert url == URL and ctype == "application/json; charset=utf-8" and follow is True
    assert json.loads(body)["message"] == "Great app"


def test_sent_only_on_the_scripts_own_answer(tmp_path):
    cases = [((json.dumps({"ok": True, "id": "ffffffffffff"}).encode(), 200, False), "did not answer as expected"),
             ((b'{"ok": false, "why": "busy"}', 200, False), "busy just now"),
             ((b'{"ok": false, "why": "bad kind"}', 200, False), "did not take it (bad kind)"),
             ((b'{"ok": true}', 500, False), "answer 500"),
             ((b"[1, 2]", 200, False), "did not answer as expected")]
    for i, (answer, words) in enumerate(cases):
        state, sentence = _send(fb.Sender(FakeFetcher(answer), tmp_path / str(i), URL),
                                fb.Report(kind="Idea", message="x"))
        assert state == "queued" and words in sentence, (answer, sentence)
        assert len(fb.Outbox(tmp_path / str(i)).items()) == 1


def test_a_google_error_page_keeps_the_report(tmp_path):
    page = (b"<html>Script function not found: doPost</html>", 200, False)
    box = fb.Outbox(tmp_path)
    for name in ("a", "b"):
        box.add(fb.Report(kind="Idea", message=name))
    f = FakeFetcher(page)
    done = []
    fb.Sender(f, tmp_path, URL).flush(done.append)
    assert done == [0] and len(f.posts) == 1 and len(box.items()) == 2  # kept, and the flush stopped


def test_a_busy_receiver_stops_the_flush(tmp_path):
    box = fb.Outbox(tmp_path)
    for name in ("a", "b"):
        box.add(fb.Report(kind="Idea", message=name))
    f = FakeFetcher((b'{"ok": false, "why": "busy"}', 200, False))
    done = []
    fb.Sender(f, tmp_path, URL).flush(done.append)
    assert done == [0] and len(f.posts) == 1 and len(box.items()) == 2


def test_send_when_the_report_cannot_be_kept(tmp_path, monkeypatch):
    def broken(self, report):
        raise OSError("disk full")

    monkeypatch.setattr(fb.Outbox, "add", broken)
    state, sentence = _send(fb.Sender(FakeFetcher(), tmp_path, None), fb.Report(kind="Idea", message="x"))
    assert state == "not_kept" and "Save to file" in sentence
    assert _send(fb.Sender(FakeFetcher(), tmp_path, URL), fb.Report(kind="Idea", message="x"))[0] == "sent"
    state, sentence = _send(fb.Sender(FakeFetcher((None, 0, True)), tmp_path, URL),
                            fb.Report(kind="Idea", message="x"))
    assert state == "not_kept" and "Save to file" in sentence


def test_a_sent_count_that_cannot_be_written_still_answers(tmp_path):
    (tmp_path / "sent.json").mkdir()  # can't be written
    assert _send(fb.Sender(FakeFetcher(), tmp_path, URL), fb.Report(kind="Idea", message="x"))[0] == "sent"
    assert fb.Outbox(tmp_path).items() == []


def test_sender_waits_after_10_an_hour(tmp_path):
    clock = Clock()
    f = FakeFetcher()
    s = fb.Sender(f, tmp_path, URL, now=clock)
    for i in range(fb.PER_HOUR):
        assert _send(s, fb.Report(kind="Idea", message=f"m{i}"))[0] == "sent"
        clock.t += 60
    state, sentence = _send(s, fb.Report(kind="Idea", message="eleventh"))
    assert state == "limit" and "later" in sentence
    assert [r.message for r in fb.Outbox(tmp_path).items()] == ["eleventh"]
    clock.t += 3601
    done = []
    s.flush(done.append)
    assert done == [1] and fb.Outbox(tmp_path).items() == []


def test_flush_sends_oldest_first(tmp_path):
    clock = Clock()
    box = fb.Outbox(tmp_path, now=clock)
    for name in ("first", "second", "third"):
        box.add(fb.Report(kind="Idea", message=name))
        clock.t += 5
    f = FakeFetcher()
    done = []
    fb.Sender(f, tmp_path, URL, now=clock).flush(done.append)
    assert done == [3]
    assert [_msg(b) for _u, b, _c, _f in f.posts] == ["first", "second", "third"]


def test_flush_stops_at_the_first_offline_answer(tmp_path):
    box = fb.Outbox(tmp_path)
    box.add(fb.Report(kind="Idea", message="a"))
    box.add(fb.Report(kind="Idea", message="b"))
    f = FakeFetcher((None, 0, True))
    done = []
    fb.Sender(f, tmp_path, URL).flush(done.append)
    assert done == [0] and len(f.posts) == 1 and len(box.items()) == 2


def test_a_send_during_a_flush_never_posts_a_report_twice(tmp_path):
    clock = Clock()
    box = fb.Outbox(tmp_path, now=clock)
    for name in ("B", "C", "D"):
        box.add(fb.Report(kind="Idea", message=name))
        clock.t += 5
    f = LaterFetcher()
    s = fb.Sender(f, tmp_path, URL, now=clock)
    s.flush()  # the start-up flush posts B and waits
    states = []
    s.send(fb.Report(kind="Praise", message="E"), lambda state, _s: states.append(state))
    f.answer("E")  # E went: send() starts another flush while the first still waits for B
    f.answer_all()
    assert states == ["sent"]
    assert sorted(f.posts) == ["B", "C", "D", "E"]  # each once
    assert box.items() == []


def test_a_refused_report_does_not_hold_up_the_rest(tmp_path):
    clock = Clock()
    box = fb.Outbox(tmp_path, now=clock)
    for name in ("BAD", "ok1", "ok2"):
        box.add(fb.Report(kind="Idea", message=name))
        clock.t += 5
    f = LaterFetcher(lambda m, body: (b'{"ok": false, "why": "bad kind"}', 200, False) if m == "BAD" else _ok(body))
    done = []
    fb.Sender(f, tmp_path, URL, now=clock).flush(done.append)
    f.answer_all()
    assert done == [2]
    assert [r.message for r in box.items()] == ["BAD"]  # kept: tried again next time


def test_flush_without_a_receiver_sends_nothing(tmp_path):
    fb.Outbox(tmp_path).add(fb.Report(kind="Idea", message="a"))
    done = []
    fb.Sender(FakeFetcher(), tmp_path, None).flush(done.append)
    assert done == [0]


# ------------------------------------------------------------------ end to end with the app's own fetcher
class _Google(http.server.BaseHTTPRequestHandler):
    """Like an Apps Script receiving address: the POST runs the script, then a 302 to a one-time address whose GET
    gives the script's JSON answer."""
    seen = []
    answers = {}

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Google.seen.append(("POST", self.path, self.headers["Content-Type"], body))
        key = str(len(_Google.answers))
        _Google.answers[key] = json.dumps({"ok": True, "id": json.loads(body)["id"]}).encode()
        self.send_response(302)
        self.send_header("Location", f"/macros/echo?user_content_key={key}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        _Google.seen.append(("GET", self.path, None, None))
        body = _Google.answers.pop(self.path.rsplit("=", 1)[-1], b"gone")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _SignIn(http.server.BaseHTTPRequestHandler):
    """A receiving address set to need sign-in: the post is sent on to a sign-in page (which answers 200)."""
    seen = []

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        _SignIn.seen.append("POST " + self.path)
        self.send_response(302)
        self.send_header("Location", "/ServiceLogin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        _SignIn.seen.append("GET " + self.path)
        body = b"<html>Sign in</html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _round_trip(qapp, tmp_path, handler, report):
    from postterra_sketchmapper.ui.mappicker import NetworkFetcher

    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fetcher = NetworkFetcher(cache_mb=0)
    try:
        got = []
        fb.Sender(fetcher, tmp_path / "fb", f"http://127.0.0.1:{server.server_port}/macros/s/T/exec").send(
            report, lambda state, sentence: got.append((state, sentence)))
        end = time.time() + 10
        while not got and time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)
        return got
    finally:
        server.shutdown()
        fetcher.stop()
        fetcher.deleteLater()
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.005)


def test_end_to_end_through_googles_redirect(qapp, tmp_path):
    _Google.seen.clear()
    got = _round_trip(qapp, tmp_path, _Google, fb.Report(kind="Problem", message="The roof vanished",
                                                         picture_jpeg=JPEG))
    assert got and got[0][0] == "sent", got
    method, path, ctype, body = _Google.seen[0]
    assert (method, path, ctype) == ("POST", "/macros/s/T/exec", "application/json; charset=utf-8")
    sent = json.loads(body)
    assert sent["message"] == "The roof vanished" and base64.b64decode(sent["picture"]) == JPEG
    assert _Google.seen[1][:2] == ("GET", "/macros/echo?user_content_key=0")
    assert fb.Outbox(tmp_path / "fb").items() == []


def test_a_receiver_that_asks_for_sign_in_keeps_the_report(qapp, tmp_path):
    _SignIn.seen.clear()
    got = _round_trip(qapp, tmp_path, _SignIn, fb.Report(kind="Problem", message="x"))
    assert got and got[0][0] == "queued" and "did not answer as expected" in got[0][1], got
    assert len(fb.Outbox(tmp_path / "fb").items()) == 1


# ------------------------------------------------------------------ several pictures and a video (v2)
JPEG2 = b"\xff\xd8\xff\xe1" + b"\x08" * 50
JPEG3 = b"\xff\xd8\xff\xe2" + b"\x09" * 40


def _video_file(tmp_path, size, name="clip.mp4"):
    p = tmp_path / "src" / name
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(bytes(i % 251 for i in range(size)))
    return p


def test_one_picture_and_no_video_still_goes_as_v1():
    r = fb.Report(kind="Problem", message="one picture", rating=2, contact=" a@b.co ", details="d", pictures=[JPEG])
    assert not r.needs_v2() and r.picture_jpeg == JPEG
    want = {"v": 1, "id": r.id, "created": r.created, "kind": "Problem", "rating": 2, "message": "one picture",
            "contact": "a@b.co", "details": "d", "picture": base64.b64encode(JPEG).decode("ascii")}
    assert fb.report_body(r) == json.dumps(want, ensure_ascii=False).encode("utf-8")
    old_style = fb.Report(kind="Problem", message="x", picture_jpeg=JPEG)  # the window picture, as before
    assert old_style.pictures == [JPEG]


def test_v2_body_has_all_pictures_window_first_and_the_video(tmp_path):
    v = fb.Video.of_file(_video_file(tmp_path, 5 * fb.PIECE + 10))
    r = fb.Report(kind="Problem", message="three and a video", picture_jpeg=JPEG, pictures=[JPEG2, JPEG3], video=v)
    assert r.needs_v2() and r.pictures == [JPEG, JPEG2, JPEG3]
    d = json.loads(fb.report_body(r))
    assert d["v"] == 2 and "picture" not in d
    assert [base64.b64decode(p) for p in d["pictures"]] == [JPEG, JPEG2, JPEG3]
    assert d["video"] == {"id": v.id, "name": "clip.mp4", "bytes": 5 * fb.PIECE + 10, "parts": 6, "type": "video/mp4"}
    two = fb.Report(kind="Idea", message="two pictures", pictures=[JPEG, JPEG2])
    assert two.needs_v2() and "video" not in json.loads(fb.report_body(two))
    with pytest.raises(ValueError):
        fb.Report(kind="Idea", message="six", pictures=[JPEG] * 6)


def test_pieces_cover_the_video_exactly(tmp_path):
    src = _video_file(tmp_path, 9_000_000)
    v = fb.Video.of_file(src)
    assert v.parts == 3
    got = b""
    for i in range(v.parts):
        d = json.loads(fb.piece_body("a1b2c3d4e5f6", v, i, v.piece(i)))
        assert (d["v"], d["part_of"], d["video"], d["index"], d["parts"]) == (2, "a1b2c3d4e5f6", v.id, i, 3)
        data = base64.b64decode(d["data"])
        assert len(data) <= fb.PIECE
        got += data
    assert got == src.read_bytes()
    assert json.loads(fb.dropped_body("a1b2c3d4e5f6", v.id)) == {"v": 2, "part_of": "a1b2c3d4e5f6", "video": v.id,
                                                                  "dropped": True}


def test_a_video_over_25_mb_or_of_another_type_is_refused(tmp_path):
    big = tmp_path / "big.mp4"
    with open(big, "wb") as f:
        f.truncate(fb.MAX_VIDEO + 1)
    with pytest.raises(ValueError, match="larger than 25 MB"):
        fb.Video.of_file(big)
    with pytest.raises(ValueError):
        fb.Video.of_file(_video_file(tmp_path, 100, name="notes.txt"))
    assert fb.Video.of_file(_video_file(tmp_path, 100, name="Clip.MOV")).type == "video/quicktime"


def test_outbox_keeps_the_video_beside_the_report(tmp_path):
    src = _video_file(tmp_path, 5000)
    box = fb.Outbox(tmp_path / "home")
    r = fb.Report(kind="Problem", message="with a video", video=fb.Video.of_file(src))
    box.add(r)
    src.unlink()  # the user's own file may go: the outbox has its copy
    back = box.items()[0]
    copy = Path(back.video.path)
    assert copy.parent == box.folder / "videos" and copy.read_bytes() == bytes(i % 251 for i in range(5000))
    assert back.video.id == r.video.id and box.video_state(r.id) == {"report_sent": False, "taken": 0}
    box.set_video_state(r.id, {"report_sent": True, "taken": 2})
    assert box.video_state(r.id) == {"report_sent": True, "taken": 2}


def test_an_outbox_video_outside_the_outbox_is_never_sent(tmp_path):
    box = fb.Outbox(tmp_path / "home")
    r = fb.Report(kind="Problem", message="x", video=fb.Video.of_file(_video_file(tmp_path, 100)))
    box.add(r)
    p = box.folder / f"{r.id}.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["report"]["video"]["path"] = str(tmp_path / "src" / "clip.mp4")  # someone else's file
    p.write_text(json.dumps(doc), encoding="utf-8")
    back = box.items()[0]
    assert back.video is None and back.details.endswith(fb.VIDEO_NOT_SENT)


def test_outbox_drops_videos_after_7_days_and_keeps_3(tmp_path):
    clock = Clock()
    box = fb.Outbox(tmp_path / "home", now=clock)
    ids = []
    for i in range(4):
        r = fb.Report(kind="Problem", message=f"video {i}", video=fb.Video.of_file(_video_file(tmp_path, 100 + i)))
        box.add(r)
        ids.append(r.id)
        clock.t += 1
    assert [r.video is not None for r in box.items()] == [False, True, True, True]  # the oldest video went
    first = box.items()[0]
    assert first.message == "video 0" and first.details.endswith(fb.VIDEO_NOT_SENT)
    box.set_video_state(ids[1], {"report_sent": True, "taken": 1})
    box.drop(ids[1])  # its report went; its video still waits for its pieces
    clock.t += 8 * 86400
    dropped = box.prune()
    assert sorted(dropped) == sorted(ids[1:])
    assert box.video_state(ids[1]) == {"report_sent": True, "taken": 1, "dropped": True}  # the script is told
    assert [r.video for r in box.items()] == [None, None, None]
    assert [r.message for r in box.items()] == ["video 0", "video 2", "video 3"]  # the reports themselves stay
    assert not list((box.folder / "videos").glob("*.mp4"))


def test_old_outbox_reports_with_one_picture_still_read(tmp_path):
    old = {"queued_at": time.time(), "report": {"kind": "Idea", "message": "v1", "rating": 0, "contact": "",
                                                "details": "", "id": "dddddddddddd", "created": "2026-12-09T10:00:00",
                                                "picture": base64.b64encode(JPEG).decode("ascii")}}
    (tmp_path / "outbox").mkdir()
    (tmp_path / "outbox" / "dddddddddddd.json").write_text(json.dumps(old), encoding="utf-8")
    assert fb.Outbox(tmp_path).items()[0].pictures == [JPEG]


def test_report_html_shows_every_picture_and_names_the_video(tmp_path):
    v = fb.Video.of_file(_video_file(tmp_path, 3_100_000))
    r = fb.Report(kind="Problem", message="x", pictures=[JPEG, JPEG2], video=v)
    page = fb.report_html(r, video_file="SketchMapper feedback 2026-12-10 1402.mp4")
    for p in (JPEG, JPEG2):
        assert "data:image/jpeg;base64," + base64.b64encode(p).decode("ascii") in page
    assert "clip.mp4" in page and "3.1 MB" in page and "SketchMapper feedback 2026-12-10 1402.mp4" in page
    assert "default-src 'none'" in page


# ------------------------------------------------------------------ sending a video in pieces
class ScriptFake:
    """Answers like the new receiving script: a report → {"ok", "id"}, a piece → {"ok", "id", "index"}, a dropped
    message → {"ok", "id"}. *answer(doc)* may return (data, status, offline) instead, or None for the usual."""

    def __init__(self, answer=lambda doc: None):
        self.docs, self.answer = [], answer

    def post(self, url, body, content_type, done, follow_redirects=True):
        doc = json.loads(body)
        self.docs.append(doc)
        special = self.answer(doc)
        if special is not None:
            return done(*special)
        if "part_of" in doc:
            a = {"ok": True, "id": doc["part_of"]}
            if "index" in doc:
                a["index"] = doc["index"]
        else:
            a = {"ok": True, "id": doc["id"]}
        done(json.dumps(a).encode(), 200, False)

    def pieces(self):
        return [d["index"] for d in self.docs if "index" in d]


BUSY_ANSWER = (json.dumps({"ok": False, "why": "busy"}).encode(), 200, False)


def _video_report(tmp_path, size=9_000_000, **more):
    return fb.Report(kind="Problem", message="see the video", video=fb.Video.of_file(_video_file(tmp_path, size)),
                     **more)


def test_the_report_goes_first_then_its_pieces_in_order(tmp_path):
    f = ScriptFake()
    s = fb.Sender(f, tmp_path / "home", URL)
    r = _video_report(tmp_path)
    assert _send(s, r) == ("sent", fb.SENT_VIDEO)
    assert f.docs[0]["v"] == 2 and f.docs[0]["id"] == r.id and f.docs[0]["video"]["parts"] == 3
    assert f.pieces() == [0, 1, 2] and all(d["part_of"] == r.id for d in f.docs[1:])
    assert s.outbox.items() == [] and s.outbox.video_state(r.id) is None
    assert not list((s.outbox.videos).glob("*"))


def test_a_piece_taken_twice_is_harmless(tmp_path):
    lost = [True]

    def answer(doc):  # the script takes piece 1, but its answer never arrives
        if doc.get("index") == 1 and lost[0]:
            lost[0] = False
            return b"", 0, True
        return None

    f = ScriptFake(answer)
    s = fb.Sender(f, tmp_path / "home", URL)
    r = _video_report(tmp_path)
    _send(s, r)
    assert f.pieces() == [0, 1] and s.outbox.video_state(r.id) == {"report_sent": True, "taken": 1}
    s.flush()
    assert f.pieces() == [0, 1, 1, 2] and s.outbox.video_state(r.id) is None


def test_pieces_resume_after_a_restart(tmp_path):
    f = ScriptFake(lambda doc: BUSY_ANSWER if doc.get("index") == 2 else None)
    r = _video_report(tmp_path)
    _send(fb.Sender(f, tmp_path / "home", URL), r)
    assert f.pieces() == [0, 1, 2]
    g = ScriptFake()
    done = []
    fb.Sender(g, tmp_path / "home", URL).flush(done.append)  # PostTerra started again
    assert g.pieces() == [2] and len(g.docs) == 1 and done == [0]  # no report again, no piece twice
    assert fb.Outbox(tmp_path / "home").video_state(r.id) is None


def test_no_video_wanted_drops_the_video_not_the_report(tmp_path):
    no = (json.dumps({"ok": False, "why": "no video wanted: too many videos today"}).encode(), 200, False)
    f = ScriptFake(lambda doc: no if "index" in doc else None)
    s = fb.Sender(f, tmp_path / "home", URL)
    r = _video_report(tmp_path)
    assert _send(s, r)[0] == "sent"
    assert f.pieces() == [0] and s.outbox.video_state(r.id) is None and not list(s.outbox.videos.glob("*"))
    s.flush()
    assert f.pieces() == [0]


def test_a_dropped_video_is_told_to_the_script(tmp_path):
    clock = Clock()
    f = ScriptFake(lambda doc: BUSY_ANSWER if doc.get("index") == 1 else None)
    s = fb.Sender(f, tmp_path / "home", URL, now=clock)
    r = _video_report(tmp_path)
    _send(s, r)
    clock.t += 8 * 86400
    g = ScriptFake()
    fb.Sender(g, tmp_path / "home", URL, now=clock).flush()
    assert g.docs == [{"v": 2, "part_of": r.id, "video": r.video.id, "dropped": True}]
    assert fb.Outbox(tmp_path / "home").video_state(r.id) is None


def test_a_report_whose_video_was_dropped_goes_without_it(tmp_path):
    clock = Clock()
    s = fb.Sender(ScriptFake(), tmp_path / "home", None, now=clock)
    r = _video_report(tmp_path, pictures=[JPEG])
    assert _send(s, r)[0] == "not_set_up"
    clock.t += 8 * 86400
    f = ScriptFake()
    fb.Sender(f, tmp_path / "home", URL, now=clock).flush()
    assert len(f.docs) == 1 and f.docs[0]["v"] == 1 and "video" not in f.docs[0]
    assert f.docs[0]["details"].endswith(fb.VIDEO_NOT_SENT) and base64.b64decode(f.docs[0]["picture"]) == JPEG


def test_an_old_script_keeps_v2_reports_with_the_update_sentence(tmp_path):
    old = (json.dumps({"ok": False, "why": "unknown report version"}).encode(), 200, False)
    f = ScriptFake(lambda doc: old if doc.get("v") == 2 else None)
    s = fb.Sender(f, tmp_path / "home", URL)
    r = _video_report(tmp_path)
    assert _send(s, r) == ("queued", fb.NEEDS_UPDATE)
    assert f.pieces() == [] and [x.id for x in s.outbox.items()] == [r.id]
    one = fb.Report(kind="Idea", message="a v1 report still goes")
    assert _send(s, one) == ("sent", fb.SENT)


# ------------------------------------------------------------------ review fixes
def test_sent_with_a_video_says_the_video_follows(tmp_path):
    s = fb.Sender(ScriptFake(), tmp_path / "home", URL)
    assert _send(s, _video_report(tmp_path)) == ("sent", fb.SENT_VIDEO)
    assert "keep PostTerra open" in fb.SENT_VIDEO


def test_a_video_the_outbox_cannot_copy_is_not_half_sent(tmp_path, monkeypatch):
    def full(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(fb.shutil, "copyfile", full)
    f = ScriptFake()
    s = fb.Sender(f, tmp_path / "home", URL)
    r = _video_report(tmp_path, pictures=[JPEG])
    state, _sentence = _send(s, r)
    assert state == "sent" and len(f.docs) == 1 and "video" not in f.docs[0] and f.pieces() == []
    assert f.docs[0]["details"].endswith(fb.VIDEO_NOT_SENT)


def test_the_video_size_sent_is_the_kept_copys(tmp_path):
    src = _video_file(tmp_path, 3000)
    r = fb.Report(kind="Problem", message="growing file", video=fb.Video.of_file(src))
    with open(src, "ab") as f:  # still being written by a screen recorder when Send was pressed
        f.write(b"\x01" * 2000)
    f = ScriptFake()
    _send(fb.Sender(f, tmp_path / "home", URL), r)
    sent = b"".join(base64.b64decode(d["data"]) for d in f.docs if "index" in d)
    assert f.docs[0]["video"]["bytes"] == len(sent) == 5000
