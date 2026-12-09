"""Help › Send feedback… without Qt (feedback.py): the owner's pre-filled Google Form link gives the form's address
and its entry numbers, only filled answers are sent, nothing extra unless ticked, home-folder paths become ~, the
last error is kept short, reports wait in an outbox (20 newest, 60 days) and go out at most 10 an hour, a saved
report is one locked HTML page, and the sender says sent / queued / limit / not set up. No internet: a fake
fetcher, and one local server for the app's real NetworkFetcher."""
import base64
import http.server
import json
import os
import threading
import time
import tomllib
import urllib.parse
from pathlib import Path

import pytest

import postterra_sketchmapper
from postterra_sketchmapper import feedback as fb

LINK = ("https://docs.google.com/forms/d/e/1FAIpQLSabc/viewform?usp=pp_url&entry.111=Problem&entry.222=1"
        "&entry.333=MESSAGE&entry.444=CONTACT&entry.555=DETAILS")
FIELDS = {"kind": "entry.111", "rating": "entry.222", "message": "entry.333", "contact": "entry.444",
          "details": "entry.555"}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


class FakeFetcher:
    def __init__(self, *answers):
        self.answers = list(answers) or [(b"ok", 200, False)]
        self.posts = []

    def post(self, url, body, content_type, done, follow_redirects=True):
        self.posts.append((url, body, content_type))
        done(*(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]))


def _msg(body: bytes) -> str:
    return urllib.parse.parse_qs(body.decode("ascii"))["entry.333"][0]


class LaterFetcher:
    """Answers only when the test says so, like the real network."""

    def __init__(self, answer_for=lambda message: (b"ok", 200, False)):
        self.posts, self.waiting, self.answer_for = [], [], answer_for

    def post(self, url, body, content_type, done, follow_redirects=True):
        self.posts.append(_msg(body))
        self.waiting.append((_msg(body), done))

    def answer(self, message):
        i = next(i for i, (m, _d) in enumerate(self.waiting) if m == message)
        m, done = self.waiting.pop(i)
        done(*self.answer_for(m))

    def answer_all(self):
        while self.waiting:
            self.answer(self.waiting[0][0])


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _cfg():
    return fb.parse_form_link(LINK)


# ------------------------------------------------------------------ the owner's form link
def test_form_link_reads_prefilled_link():
    cfg = fb.parse_form_link("  " + LINK.replace("&", "&amp;") + " ")
    assert cfg.action == "https://docs.google.com/forms/d/e/1FAIpQLSabc/formResponse"
    assert cfg.fields == FIELDS


def test_form_link_finds_kind_and_rating_in_any_order_and_case():
    link = ("https://docs.google.com/forms/d/e/X9/viewform?entry.9=message&entry.8=criticism&entry.7=5")
    cfg = fb.parse_form_link(link)
    assert cfg.fields == {"message": "entry.9", "kind": "entry.8", "rating": "entry.7"}


@pytest.mark.parametrize("bad", ["", "   ", "not a link",
                                 "https://evil.example/forms/d/e/x/viewform?entry.1=MESSAGE",
                                 "http://docs.google.com/forms/d/e/x/viewform?entry.1=MESSAGE",
                                 "https://docs.google.com/forms/d/e/x/viewform?usp=sharing",
                                 "https://docs.google.com/spreadsheets/d/x/edit?entry.1=MESSAGE"])
def test_form_link_refuses_with_a_sentence(bad):
    with pytest.raises(ValueError) as e:
        fb.parse_form_link(bad)
    assert str(e.value).endswith(".") and len(str(e.value)) > 20


# ------------------------------------------------------------------ what is sent
def test_form_body_sends_only_filled_fields():
    body = fb.form_body(fb.Report(kind="Idea", message="Más luz & sombra"), _cfg())
    assert urllib.parse.parse_qs(body.decode("ascii")) == {"entry.111": ["Idea"], "entry.333": ["Más luz & sombra"]}


def test_form_body_sends_rating_contact_and_details_when_given():
    r = fb.Report(kind="Praise", message="Lovely", rating=4, contact="me@example.com", details="App version: 0.1.0")
    got = urllib.parse.parse_qs(fb.form_body(r, _cfg()).decode("ascii"))
    assert got == {"entry.111": ["Praise"], "entry.222": ["4"], "entry.333": ["Lovely"],
                   "entry.444": ["me@example.com"], "entry.555": ["App version: 0.1.0"]}


def test_form_body_never_sends_the_screenshot():
    with_shot = fb.Report(kind="Problem", message="Broken", screenshot_png=PNG, id="a" * 12, created="x")
    without = fb.Report(kind="Problem", message="Broken", id="a" * 12, created="x")
    assert fb.form_body(with_shot, _cfg()) == fb.form_body(without, _cfg())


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


def test_shipped_form_link_is_a_form_link():
    assert fb.FORM_LINK == "" or fb.parse_form_link(fb.FORM_LINK)  # a bad link would fail here, with its reason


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
def test_report_json_has_no_screenshot_and_round_trips():
    r = fb.Report(kind="Idea", message="More doors", rating=3, contact="a@b.co", details="x", screenshot_png=PNG)
    d = r.to_json()
    assert "screenshot_png" not in d and len(r.id) == 12 and len(r.created) == 19
    back = fb.Report.from_json(json.loads(json.dumps(d)))
    assert (back.kind, back.message, back.rating, back.contact, back.details, back.id, back.created) == \
        (r.kind, r.message, r.rating, r.contact, r.details, r.id, r.created)
    with pytest.raises(ValueError):
        fb.Report.from_json({"kind": "Idea"})
    with pytest.raises(ValueError):
        fb.Report.from_json({"kind": "Shouting", "message": "x", "id": "a" * 12, "created": "x"})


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
    assert "default-src 'none'" in page and "data:image/png" not in page
    shot = fb.report_html(fb.Report(kind="Problem", message="x", screenshot_png=PNG))
    assert "data:image/png;base64," + base64.b64encode(PNG).decode("ascii") in shot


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
    assert state == "not_set_up" and "Save to file" in sentence and f.posts == []
    assert [r.message for r in fb.Outbox(tmp_path).items()] == ["x"]


@pytest.mark.parametrize("answer", [(None, 0, True), (b"", 0, False), (None, 0, False)])
def test_sender_offline_or_no_answer_keeps_the_report(tmp_path, answer):
    s = fb.Sender(FakeFetcher(answer), tmp_path, _cfg())
    state, sentence = _send(s, fb.Report(kind="Idea", message="x"))
    assert state == "queued" and "kept on this PC" in sentence
    assert len(fb.Outbox(tmp_path).items()) == 1


def test_sender_refused_answer_keeps_the_report(tmp_path):
    s = fb.Sender(FakeFetcher((b"bad", 400, False)), tmp_path, _cfg())
    state, sentence = _send(s, fb.Report(kind="Idea", message="x"))
    assert state == "queued" and "answer 400" in sentence
    assert len(fb.Outbox(tmp_path).items()) == 1


def test_sender_sent_empties_the_outbox(tmp_path):
    f = FakeFetcher((b"<html>Your response has been recorded</html>", 200, False))
    s = fb.Sender(f, tmp_path, _cfg())
    state, sentence = _send(s, fb.Report(kind="Praise", message="Great app"))
    assert state == "sent" and sentence.startswith("Sent")
    assert fb.Outbox(tmp_path).items() == []
    url, body, ctype = f.posts[0]
    assert url == "https://docs.google.com/forms/d/e/1FAIpQLSabc/formResponse"
    assert ctype == "application/x-www-form-urlencoded"
    assert urllib.parse.parse_qs(body.decode("ascii"))["entry.333"] == ["Great app"]


def test_send_when_the_report_cannot_be_kept(tmp_path, monkeypatch):
    def broken(self, report):
        raise OSError("disk full")

    monkeypatch.setattr(fb.Outbox, "add", broken)
    state, sentence = _send(fb.Sender(FakeFetcher(), tmp_path, None), fb.Report(kind="Idea", message="x"))
    assert state == "not_kept" and "Save to file" in sentence
    assert _send(fb.Sender(FakeFetcher(), tmp_path, _cfg()), fb.Report(kind="Idea", message="x"))[0] == "sent"
    state, sentence = _send(fb.Sender(FakeFetcher((None, 0, True)), tmp_path, _cfg()),
                            fb.Report(kind="Idea", message="x"))
    assert state == "not_kept" and "Save to file" in sentence


def test_a_sent_count_that_cannot_be_written_still_answers(tmp_path):
    (tmp_path / "sent.json").mkdir()  # can't be written
    assert _send(fb.Sender(FakeFetcher(), tmp_path, _cfg()), fb.Report(kind="Idea", message="x"))[0] == "sent"
    assert fb.Outbox(tmp_path).items() == []


def test_sender_waits_after_10_an_hour(tmp_path):
    clock = Clock()
    f = FakeFetcher()
    s = fb.Sender(f, tmp_path, _cfg(), now=clock)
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
    fb.Sender(f, tmp_path, _cfg(), now=clock).flush(done.append)
    assert done == [3]
    assert [urllib.parse.parse_qs(b.decode("ascii"))["entry.333"][0] for _u, b, _c in f.posts] == \
        ["first", "second", "third"]


def test_flush_stops_at_the_first_offline_answer(tmp_path):
    box = fb.Outbox(tmp_path)
    box.add(fb.Report(kind="Idea", message="a"))
    box.add(fb.Report(kind="Idea", message="b"))
    f = FakeFetcher((None, 0, True))
    done = []
    fb.Sender(f, tmp_path, _cfg()).flush(done.append)
    assert done == [0] and len(f.posts) == 1 and len(box.items()) == 2


def test_a_send_during_a_flush_never_posts_a_report_twice(tmp_path):
    clock = Clock()
    box = fb.Outbox(tmp_path, now=clock)
    for name in ("B", "C", "D"):
        box.add(fb.Report(kind="Idea", message=name))
        clock.t += 5
    f = LaterFetcher()
    s = fb.Sender(f, tmp_path, _cfg(), now=clock)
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
    f = LaterFetcher(lambda m: (b"no", 400, False) if m == "BAD" else (b"ok", 200, False))
    done = []
    fb.Sender(f, tmp_path, _cfg(), now=clock).flush(done.append)
    f.answer_all()
    assert done == [2]
    assert [r.message for r in box.items()] == ["BAD"]  # kept: tried again next time


def test_flush_without_a_form_sends_nothing(tmp_path):
    fb.Outbox(tmp_path).add(fb.Report(kind="Idea", message="a"))
    done = []
    fb.Sender(FakeFetcher(), tmp_path, None).flush(done.append)
    assert done == [0]


# ------------------------------------------------------------------ end to end with the app's own fetcher
class _Form(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Form.seen.append((self.path, self.headers["Content-Type"], body))
        answer = b"<html>Your response has been recorded.</html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args):
        pass


class _SignIn(http.server.BaseHTTPRequestHandler):
    """A form that wants sign-in: the post is sent on to a sign-in page (which answers 200)."""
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
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_a_form_that_sends_you_to_sign_in_keeps_the_report(qapp, tmp_path):
    from postterra_sketchmapper.ui.mappicker import NetworkFetcher

    server = http.server.HTTPServer(("127.0.0.1", 0), _SignIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fetcher = NetworkFetcher(cache_dir=str(tmp_path / "cache"))
    try:
        cfg = fb.FormConfig(action=f"http://127.0.0.1:{server.server_port}/forms/d/e/T/formResponse", fields=FIELDS)
        got = []
        fb.Sender(fetcher, tmp_path / "fb", cfg).send(fb.Report(kind="Problem", message="x"),
                                                     lambda state, sentence: got.append((state, sentence)))
        end = time.time() + 10
        while not got and time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)
        assert got and got[0][0] == "queued" and "answer 302" in got[0][1]
        assert len(fb.Outbox(tmp_path / "fb").items()) == 1
        assert _SignIn.seen == ["POST /forms/d/e/T/formResponse"]  # never on to the sign-in page
    finally:
        server.shutdown()
        fetcher.stop()
        fetcher.deleteLater()
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.005)


def test_end_to_end_local_form_server(qapp, tmp_path):
    from postterra_sketchmapper.ui.mappicker import NetworkFetcher

    server = http.server.HTTPServer(("127.0.0.1", 0), _Form)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fetcher = NetworkFetcher(cache_dir=str(tmp_path / "cache"))
    try:
        cfg = fb.FormConfig(action=f"http://127.0.0.1:{server.server_port}/forms/d/e/T/formResponse", fields=FIELDS)
        got = []
        fb.Sender(fetcher, tmp_path / "fb", cfg).send(fb.Report(kind="Problem", message="The roof vanished"),
                                                     lambda state, sentence: got.append(state))
        end = time.time() + 10
        while not got and time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)
        assert got == ["sent"]
        path, ctype, body = _Form.seen[0]
        assert path == "/forms/d/e/T/formResponse" and ctype == "application/x-www-form-urlencoded"
        assert urllib.parse.parse_qs(body.decode("ascii")) == {"entry.111": ["Problem"],
                                                               "entry.333": ["The roof vanished"]}
    finally:
        server.shutdown()
        fetcher.stop()
        fetcher.deleteLater()
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.005)
