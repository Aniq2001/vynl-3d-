"use strict";
// The Google side (server.js) under Node, with stand-ins for Google's services (fakes.js).
const test = require("node:test");
const assert = require("node:assert/strict");
const { makeGoogle, loadServer, JPEG } = require("./fakes");

const PAGE = "<!DOCTYPE html><title>dash</title>DASHBOARD_PAGE";
const HEADER = ["Received", "Sent", "ID", "Kind", "Rating", "Message", "Contact", "Details", "Picture", "Status",
  "Note", "Changed by", "Changed at", "More pictures", "Video"];
const plain = (x) => JSON.parse(JSON.stringify(x)); // values from the script's own realm, made comparable

/** A set-up script (the owner ran setup); *who* ({active, effective, noAccess}) is who calls it from then on. */
function ready(who = {}) {
  const g = makeGoogle();
  const s = loadServer(g, PAGE);
  s.setup();
  Object.assign(g, who);
  return { g, s };
}

const TODAY = () => new Date().toISOString().slice(0, 10);

function post(s, body) {
  const out = s.doPost({ postData: { contents: typeof body === "string" ? body : JSON.stringify(body),
    type: "application/json" } });
  assert.equal(out.mime, "JSON");
  return JSON.parse(out.getContent());
}

const good = (more = {}) => ({ v: 1, id: "a1b2c3d4e5f6", created: "2026-12-09T14:02:33", kind: "Idea", rating: 4,
  message: "More doors", contact: "", details: "", ...more });

test("setup makes the folder, sheet, tabs and pictures once", () => {
  const { g, s } = ready();
  const before = g.items.size;
  s.setup();
  assert.equal(g.items.size, before, "a second run makes nothing new");
  for (const key of ["FOLDER_ID", "SHEET_ID", "PICTURES_ID"]) assert.ok(g.props.get(key), key);
  assert.equal(g.items.get(g.props.get("FOLDER_ID")).name, "PostTerra feedback");
  assert.equal(g.items.get(g.props.get("PICTURES_ID")).name, "Pictures");
  assert.equal(g.items.get(g.props.get("SHEET_ID")).parent, g.props.get("FOLDER_ID"));
  for (const tab of ["Reports", "Deleted"]) assert.deepEqual(plain(g.sheet(tab).rows[0]), HEADER);
  assert.ok(g.logs.join("\n").includes("Deploy"), "setup says what comes next");
});

test("a good report is stored once", () => {
  const { g, s } = ready();
  assert.deepEqual(post(s, good()), { ok: true, id: "a1b2c3d4e5f6" });
  assert.deepEqual(post(s, good()), { ok: true, id: "a1b2c3d4e5f6" });
  const rows = g.sheet("Reports").rows;
  assert.equal(rows.length, 2, "header + one report");
  const row = Object.fromEntries(rows[0].map((h, i) => [h, rows[1][i]]));
  assert.equal(row.ID, "a1b2c3d4e5f6");
  assert.equal(row.Kind, "Idea");
  assert.equal(row.Rating, 4);
  assert.equal(row.Message, "More doors");
  assert.equal(row.Sent, "2026-12-09T14:02:33");
  assert.equal(row.Status, "New");
  assert.equal(row.Picture, "");
  assert.match(row.Received, /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d/);
});

test("refuses what the app never sends", () => {
  const { g, s } = ready();
  const bad = [good({ kind: "Bug" }), good({ message: "   " }), good({ message: "x".repeat(4001) }),
    good({ rating: "5" }), good({ rating: true }), good({ rating: 6 }), good({ rating: 2.5 }),
    good({ contact: "not an email" }), good({ contact: "a@b.co".padStart(121, "x") }),
    good({ details: "d".repeat(8001) }), good({ id: "xyz" }), good({ created: "x".repeat(41) }), good({ v: 2 }),
    [1, 2], "not json", ""];
  for (const body of bad) {
    const a = post(s, body);
    assert.equal(a.ok, false, JSON.stringify(body).slice(0, 80));
    assert.ok(typeof a.why === "string" && a.why.length > 0);
  }
  assert.equal(g.sheet("Reports").rows.length, 1, "nothing stored");
  assert.equal(post(s, good({ contact: "ali@example.com", rating: 0 })).ok, true, "a plain contact and no rating");
});

test("refuses a picture that is not a small JPEG", () => {
  const { g, s } = ready();
  const png = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0]).toString("base64");
  for (const picture of [png, "@@@", JPEG(1500001).toString("base64"), 42]) {
    assert.equal(post(s, good({ picture })).ok, false);
  }
  assert.equal(g.files().length, 0);
  assert.deepEqual(post(s, good({ picture: JPEG(2048).toString("base64") })), { ok: true, id: "a1b2c3d4e5f6" });
  const [f] = g.files();
  assert.equal(f.name, "a1b2c3d4e5f6.jpg");
  assert.equal(f.mime, "image/jpeg");
  assert.equal(f.parent, g.props.get("PICTURES_ID"));
  const rows = g.sheet("Reports").rows;
  assert.equal(rows[1][rows[0].indexOf("Picture")], f.id);
});

test("takes at most 500 a day", () => {
  const { g, s } = ready();
  const today = new Date().toISOString().slice(0, 10);
  g.props.set("DAY", today);
  g.props.set("DAY_COUNT", "500");
  assert.deepEqual(post(s, good()), { ok: false, why: "busy" });
  g.props.set("DAY", "2000-01-01");
  assert.equal(post(s, good()).ok, true);
  assert.equal(g.props.get("DAY"), today);
  assert.equal(g.props.get("DAY_COUNT"), "1");
});

test("a report already stored is not refused by the cap", () => {
  const { g, s } = ready();
  assert.equal(post(s, good()).ok, true);
  g.props.set("DAY_COUNT", "500");
  assert.deepEqual(post(s, good()), { ok: true, id: "a1b2c3d4e5f6" });
});

test("before setup a report is refused with a reason", () => {
  const s = loadServer(makeGoogle(), PAGE);
  const a = post(s, good());
  assert.equal(a.ok, false);
  assert.match(a.why, /set up/);
});

test("strangers get nothing", () => {
  for (const [active, effective, shows] of [["", "owner@example.com", false],
    ["owner@example.com", "owner@example.com", true], ["b@example.com", "owner@example.com", false]]) {
    const { s } = ready({ active, effective });
    const out = s.doGet({});
    const page = out.getContent();
    assert.equal(page.includes("DASHBOARD_PAGE"), shows, `${active || "anonymous"} as ${effective}`);
    if (!shows) {
      assert.match(page, /nothing here/);
      assert.equal(out.mime, "TEXT", "plain text: no page from which the script's functions could be called");
    }
  }
});

test("anyone can ask a receiving address what it is (moveTo checks a new address with it)", () => {
  for (const active of ["", "owner@example.com"]) {
    const { s } = ready({ active });
    const out = s.doGet({ parameter: { probe: "1" } });
    assert.equal(out.mime, "TEXT");
    assert.equal(out.getContent(), "PostTerra feedback receiver script0");
  }
});

test("lengths are counted in characters, as the app counts them", () => {
  const { s } = ready();
  const e = "\u{1F600}"; // one character, two UTF-16 units
  assert.equal(post(s, good({ id: "000000000001", message: "a".repeat(3000) + e.repeat(1000) })).ok, true);
  assert.equal(post(s, good({ id: "000000000002", details: e.repeat(8000) })).ok, true);
  assert.equal(post(s, good({ id: "000000000003", contact: e.repeat(100) + "@ex.co" })).ok, true);
  assert.equal(post(s, good({ id: "000000000004", message: e.repeat(4001) })).why, "bad message");
  assert.equal([...plain(s.ptNote("000000000001", e.repeat(1500))).note].length, 1000);
  assert.ok(!plain(s.ptNote("000000000001", "a" + e.repeat(1500))).note.endsWith("\ud83d"), "no half character");
});

test("past the day's picture budget a report is kept without its picture", () => {
  const { g, s } = ready();
  g.props.set("DAY", TODAY());
  g.props.set("DAY_COUNT", "3");
  g.props.set("DAY_PICTURE_BYTES", String(100000000 - 1000));
  assert.deepEqual(post(s, good({ picture: JPEG(2048).toString("base64") })), { ok: true, id: "a1b2c3d4e5f6" });
  assert.equal(g.files().length, 0, "no picture kept");
  const rows = g.sheet("Reports").rows;
  const row = Object.fromEntries(rows[0].map((h, i) => [h, rows[1][i]]));
  assert.equal(row.Picture, "");
  assert.match(row.Note, /picture/i);
  g.props.set("DAY", "2000-01-01");
  assert.equal(post(s, good({ id: "bbbbbbbbbbbb", picture: JPEG(2048).toString("base64") })).ok, true);
  assert.equal(g.files().length, 1, "a new day: pictures are kept again");
  assert.equal(g.props.get("DAY_PICTURE_BYTES"), "2048");
});

test("a deleted report sent again is not stored again", () => {
  const { g, s } = ready();
  post(s, good());
  s.ptDelete("a1b2c3d4e5f6");
  assert.deepEqual(post(s, good()), { ok: true, id: "a1b2c3d4e5f6" }, "the app's retry after a lost answer");
  assert.equal(g.sheet("Reports").rows.length, 1);
});

test("sheet changes are saved before the lock is let go", () => {
  const { g, s } = ready();
  post(s, good({ picture: JPEG(64).toString("base64") }));
  s.ptMark("a1b2c3d4e5f6", "Done");
  s.ptNote("a1b2c3d4e5f6", "x");
  s.ptDelete("a1b2c3d4e5f6");
  s.BRING_OVER_FROM = oldSheet(g).getUrl();
  s.bringOver();
  const releases = g.calls.flatMap((c, i) => (c === "release" ? [i] : []));
  assert.equal(releases.length, 5);
  for (const i of releases) assert.equal(g.calls[i - 1], "flush", g.calls.join(" "));
});

// ------------------------------------------------------------------------------------- Task 2: the dashboard's data
function fill(g, n) {
  const kinds = ["Problem", "Idea", "Praise", "Criticism"];
  const statuses = ["New", "Seen", "Done"];
  const sheet = g.sheet("Reports");
  for (let i = 0; i < n; i++) {
    const row = HEADER.map(() => "");
    row[0] = new Date(Date.UTC(2026, 0, 1) + i * 60000).toISOString();
    row[1] = "2026-01-01T00:00:00";
    row[2] = (0x100000000000 + i).toString(16);
    row[3] = kinds[i % 4];
    row[4] = i % 6;
    row[5] = `message ${i}`;
    row[9] = statuses[i % 3];
    sheet.rows.push(row);
  }
}

test("ptList pages newest first and counts everything", () => {
  const { g, s } = ready();
  fill(g, 2500);
  const first = plain(s.ptList(0));
  assert.equal(first.total, 2500);
  assert.equal(first.reports.length, 2000);
  assert.equal(first.more, true);
  assert.equal(first.reports[0].message, "message 2499", "newest first");
  assert.equal(first.reports[1999].message, "message 500");
  const rest = plain(s.ptList(2000));
  assert.equal(rest.reports.length, 500);
  assert.equal(rest.more, false);
  assert.equal(rest.reports[499].message, "message 0");
  assert.deepEqual(first.counts, { Problem: 625, Idea: 625, Praise: 625, Criticism: 625 });
  assert.equal(first.newCount, 834);
  let sum = 0, rated = 0;
  for (let i = 0; i < 2500; i++) if (i % 6) (sum += i % 6), rated++;
  assert.equal(first.average, Math.round((sum / rated) * 10) / 10);
  assert.equal(first.me, "owner@example.com");
  assert.equal(first.canEdit, true);
  assert.equal(first.moved, "");
  assert.deepEqual(Object.keys(first.reports[0]).sort(), ["changedAt", "changedBy", "contact", "created", "details",
    "id", "kind", "message", "note", "picture", "pictures", "rating", "received", "status", "video", "videoUrl"].sort());
});

test("ptList refuses strangers and people without the folder", () => {
  const { g, s } = ready({ active: "", effective: "owner@example.com" });
  assert.throws(() => s.ptList(0), /NO_ACCESS/);
  const other = ready();
  other.g.noAccess = true;
  assert.throws(() => other.s.ptList(0), /NO_ACCESS/);
});

test("marks, notes and delete", () => {
  const { g, s } = ready();
  post(s, good({ picture: JPEG(64).toString("base64") }));
  const done = plain(s.ptMark("a1b2c3d4e5f6", "Done"));
  assert.equal(done.status, "Done");
  assert.equal(done.changedBy, "owner@example.com");
  assert.match(done.changedAt, /^\d{4}-\d\d-\d\dT/);
  assert.equal(plain(s.ptMark("a1b2c3d4e5f6", "Seen", "New")).status, "Done", "auto-Seen never undoes a mark");
  assert.throws(() => s.ptMark("a1b2c3d4e5f6", "Gone"), /status/);
  assert.throws(() => s.ptMark("ffffffffffff", "Seen"), /NOT_FOUND/);
  assert.equal(plain(s.ptNote("a1b2c3d4e5f6", "  " + "x".repeat(1500))).note.length, 1000);
  assert.match(s.ptPicture("a1b2c3d4e5f6"), /^data:image\/jpeg;base64,\/9j\//);
  assert.equal(s.ptPicture("ffffffffffff"), "");
  assert.deepEqual(plain(s.ptDelete("a1b2c3d4e5f6")), { ok: true });
  assert.equal(g.sheet("Reports").rows.length, 1);
  assert.equal(g.sheet("Deleted").rows.length, 2);
  assert.equal(g.sheet("Deleted").rows[1][2], "a1b2c3d4e5f6");
  assert.equal(g.files()[0].trashed, true, "the owner's delete bins the picture");
});

test("an editor's delete keeps the picture", () => {
  const { g, s } = ready();
  post(s, good({ picture: JPEG(64).toString("base64") }));
  g.trashThrows = true;
  assert.deepEqual(plain(s.ptDelete("a1b2c3d4e5f6")), { ok: true });
  assert.equal(g.files()[0].trashed, false);
  assert.equal(g.sheet("Deleted").rows.length, 2);
});

test("a viewer cannot write", () => {
  const { g, s } = ready();
  g.editorsThrow = true;
  assert.equal(s.ptList(0).canEdit, false);
});

test("stored text stays text", () => {
  const { g, s } = ready();
  const formula = "=IMPORTXML(\"https://x.example\",\"//a\")";
  post(s, good({ id: "000123456789", message: formula, contact: "+60@x.co", details: "-1" }));
  const sheet = g.sheet("Reports");
  assert.equal(sheet.formats[2], "@", "the row is plain text, so ids and dates are not turned into numbers");
  assert.ok(sheet.rows[1].every((v) => typeof v !== "string" || !/^[=+\-@]/.test(v)), "nothing starts a formula");
  const r = plain(s.ptList(0)).reports[0];
  assert.equal(r.id, "000123456789");
  assert.equal(r.message, formula);
  assert.equal(r.contact, "+60@x.co");
  assert.equal(r.details, "-1");
  assert.equal(plain(s.ptNote("000123456789", "=1+1")).note, "=1+1");
});

// ------------------------------------------------------------------------------------- Task 2: moving
const NEW_RECEIVER = "https://script.google.com/macros/s/AKfyNEW_receiver-1/exec";
const NEW_DASHBOARD = "https://script.google.com/macros/s/AKfyNEW_dashboard-2/exec";

const PROBE_NEW = { code: 200, text: "PostTerra feedback receiver scriptNEW" };

function moved(g, s) {
  g.fetchAnswers.push(PROBE_NEW);
  s.MOVE_TO_RECEIVER = NEW_RECEIVER;
  s.MOVE_TO_DASHBOARD = NEW_DASHBOARD;
  s.moveTo();
  g.fetches.length = 0;
}

/** The old account's sheet (shared with this account): aaaaaaaaaaaa, bbbbbbbbbbbb (with a picture), cccccccccccc. */
function oldSheet(g) {
  const old = g.SpreadsheetApp.create("PostTerra feedback reports");
  const tab = old.insertSheet("Reports");
  const oldPics = g.DriveApp.createFolder("Pictures");
  const pic = oldPics.createFile(g.Utilities.newBlob(Array.from(JPEG(40)), "image/jpeg", "bbbbbbbbbbbb.jpg"));
  tab.appendRow(HEADER);
  const row = (id, more) => HEADER.map((h) => ({ Received: "2026-11-01T10:00:00.000Z", Sent: "2026-11-01T18:00:00",
    ID: id, Kind: "Problem", Rating: 2, Message: `old ${id}`, Status: "New", ...more })[h] ?? "");
  tab.appendRow(row("aaaaaaaaaaaa", {}));
  tab.appendRow(row("bbbbbbbbbbbb", { Picture: pic.getId(), Status: "Done", Note: "fixed in 0.1.2",
    "Changed by": "old@example.com", "Changed at": "2026-11-02T09:00:00.000Z" }));
  tab.appendRow(row("cccccccccccc", { Status: "Seen" }));
  return old;
}

test("moveTo takes only another script's receiving address", () => {
  const { g, s } = ready();
  s.MOVE_TO_RECEIVER = "https://example.com/exec";
  s.moveTo();
  assert.equal(g.props.get("MOVED_TO"), undefined, "a wrong address changes nothing");
  assert.match(g.logs.join("\n"), /script\.google\.com/);
  s.MOVE_TO_RECEIVER = NEW_RECEIVER;
  for (const [answer, says] of [[{ code: 200, text: "<html>Sign in</html>" }, /Receiving address/],
    [{ throws: "DNS error" }, /Receiving address/],
    [{ code: 200, text: "PostTerra feedback receiver script0" }, /this script's own/]]) {
    g.fetchAnswers.push(answer);
    s.moveTo();
    assert.equal(g.props.get("MOVED_TO"), undefined, JSON.stringify(answer));
    assert.match(g.logs.at(-1), says);
  }
  assert.equal(g.fetches.at(-1).url, NEW_RECEIVER + "?probe=1");
  s.MOVE_TO_DASHBOARD = NEW_RECEIVER;
  g.fetchAnswers.push(PROBE_NEW);
  s.moveTo();
  assert.equal(g.props.get("MOVED_TO"), undefined, "the dashboard address is not the receiving one");
  moved(g, s);
  assert.equal(g.props.get("MOVED_TO"), NEW_RECEIVER);
  assert.match(g.logs.at(-1), /Moved/);
});

test("moved scripts pass reports on", () => {
  const { g, s } = ready();
  moved(g, s);
  assert.equal(g.props.get("MOVED_TO"), NEW_RECEIVER);
  assert.equal(plain(s.ptList(0)).moved, NEW_DASHBOARD);

  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ ok: true, id: "a1b2c3d4e5f6" }) });
  assert.deepEqual(post(s, good()), { ok: true, id: "a1b2c3d4e5f6" });
  const [call] = g.fetches;
  assert.equal(call.url, NEW_RECEIVER);
  assert.equal(call.opts.method, "post");
  assert.equal(call.opts.contentType, "application/json; charset=utf-8");
  assert.equal(JSON.parse(call.opts.payload).id, "a1b2c3d4e5f6");
  assert.equal(call.opts.followRedirects, true);
  assert.equal(call.opts.muteHttpExceptions, true);

  for (const a of [{ code: 200, text: "<html>Sign in</html>" }, { code: 500, text: "{}" },
    { code: 200, text: JSON.stringify({ ok: true, id: "ffffffffffff" }) }, { throws: "DNS error" }]) {
    g.fetchAnswers.push(a);
    assert.deepEqual(post(s, good()), { ok: false, why: "busy" }, JSON.stringify(a));
  }
  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ ok: false, why: "bad details" }) });
  assert.deepEqual(post(s, good()), { ok: false, why: "bad details" }, "the new script's own refusal is passed on");
  assert.equal(g.fetches.length, 6);
  assert.equal(post(s, good({ kind: "Bug" })).why, "bad kind", "checked here before passing on");
  assert.equal(g.fetches.length, 6);
  assert.equal(g.sheet("Reports").rows.length, 1, "nothing stored here");
  s.undoMove();
  assert.equal(g.props.get("MOVED_TO"), undefined);
  assert.equal(post(s, good()).ok, true);
  assert.equal(g.sheet("Reports").rows.length, 2);
});

test("bringOver copies old reports, skipping ids already here", () => {
  const { g, s } = ready();
  post(s, good({ id: "aaaaaaaaaaaa" }));
  s.BRING_OVER_FROM = oldSheet(g).getUrl();
  s.BRING_OVER_MS = -1; // out of time at once: nothing is half done, and it says to run it again
  s.bringOver();
  assert.match(g.logs.at(-1), /Brought over 0 reports .*run bringOver again/);
  assert.equal(g.sheet("Reports").rows.length, 2);
  s.BRING_OVER_MS = 270000;
  s.bringOver();
  assert.match(g.logs.join("\n"), /Brought over 2 reports \(1 pictures?\), skipped 1 already here/);
  const got = plain(s.ptList(0)).reports;
  assert.equal(got.length, 3);
  const b = got.find((r) => r.id === "bbbbbbbbbbbb");
  assert.equal(b.status, "Done");
  assert.equal(b.note, "fixed in 0.1.2");
  assert.equal(b.changedBy, "old@example.com");
  assert.equal(b.picture, true);
  assert.match(s.ptPicture("bbbbbbbbbbbb"), /^data:image\/jpeg;base64,/);
  const copied = g.files().filter((f) => f.parent === g.props.get("PICTURES_ID"));
  assert.equal(copied.length, 1, "the picture is copied into this account's Pictures");
  s.bringOver();
  assert.equal(plain(s.ptList(0)).reports.length, 3, "running it again adds nothing");
});

test("only the script's owner can set up, move or bring over", () => {
  const callers = [
    { active: "", effective: "owner@example.com" }, // anyone, on the receiving address (runs as the owner)
    { active: "stranger@example.com", effective: "stranger@example.com", noAccess: true }, // a stranger, dashboard
    { active: "mate@example.com", effective: "mate@example.com" }, // a teammate the folder is shared with
  ];
  for (const who of callers) {
    const { g, s } = ready();
    moved(g, s);
    const old = oldSheet(g);
    const props = JSON.stringify([...g.props]);
    const items = g.items.size;
    Object.assign(g, who);
    s.setup();
    g.fetchAnswers.push({ code: 200, text: "PostTerra feedback receiver scriptOTHER" });
    s.MOVE_TO_RECEIVER = "https://script.google.com/macros/s/AKfyOTHER/exec";
    s.moveTo();
    s.undoMove();
    s.BRING_OVER_FROM = old.getUrl();
    s.bringOver();
    assert.equal(JSON.stringify([...g.props]), props, JSON.stringify(who));
    assert.equal(g.items.size, items, JSON.stringify(who));
    assert.equal(g.sheet("Reports").rows.length, 1, JSON.stringify(who));
    assert.equal(g.fetches.length, 0, "no address is even tried");
    assert.match(g.logs.at(-1), /owner/);
  }
});

test("the owner's run first asks Google for any permission left unticked", () => {
  const g = makeGoogle();
  const s = loadServer(g, PAGE);
  g.scopesMissing = true; // in the script editor Google stops the run here and shows its permission screen again
  assert.throws(() => s.setup(), /Authorization is required/);
  assert.equal(g.props.size, 0, "nothing set up");
  g.scopesMissing = false;
  s.setup();
  assert.equal(g.calls.filter((c) => c === "requireAllScopes FULL").length, 2);
  assert.ok(g.props.get("SHEET_ID"), "set up once every permission is given");
});

test("a refused run says why in the log", () => {
  const cases = [
    [{ active: "", effective: "" }, /no e-mail address.*tick every box/],
    [{ driveUnticked: true }, /could not open its own file in Google Drive.*tick every box/],
    [{ ownerOf: null }, /shared drive/],
    [{ ownerOf: "someone@example.com" }, /another Google account owns this script/i],
  ];
  for (const [who, why] of cases) {
    const g = makeGoogle();
    const s = loadServer(g, PAGE);
    if ("ownerOf" in who) g.items.get("script0").owner = who.ownerOf;
    Object.assign(g, who);
    s.setup();
    assert.equal(g.props.size, 0, JSON.stringify(who));
    assert.match(g.logs.at(-1), /^Nothing done: only the owner of this script can run this/);
    assert.match(g.logs.at(-1), why);
  }
});

test("the owner's address may differ in capitals between Google's answers", () => {
  const g = makeGoogle();
  const s = loadServer(g, PAGE);
  g.items.get("script0").owner = "Owner@Example.com";
  s.setup();
  assert.ok(g.props.get("SHEET_ID"));
});

/** The message *fn* throws with. */
function thrown(fn) {
  try {
    fn();
  } catch (e) {
    return String(e.message);
  }
  return "(nothing thrown)";
}

test("no access says which account Google ran the dashboard as", () => {
  const { g, s } = ready({ active: "mate@example.com", effective: "mate@example.com" });
  g.noAccess = true; // the folder is not shared with this account
  assert.equal(thrown(() => s.ptList(0)), "NO_ACCESS mate@example.com");
  assert.equal(thrown(() => s.ptMark("x", "Seen")), "NO_ACCESS mate@example.com");
});

test("a box left unticked on Google's permission screen is told apart from no access", () => {
  const { g, s } = ready({ active: "mate@example.com", effective: "mate@example.com" });
  g.sheetsUnticked = true;
  assert.equal(thrown(() => s.ptList(0)),
    "NEEDS_PERMISSION https://accounts.google.com/o/oauth2/auth?client_id=fake&scope=sheets");
  g.authUrl = null; // Google gave no address to ask again: the page says how to by hand
  assert.equal(thrown(() => s.ptList(0)), "NEEDS_PERMISSION ");
});

test("before setup the dashboard says so", () => {
  const g = makeGoogle();
  const s = loadServer(g, PAGE);
  assert.equal(thrown(() => s.ptList(0)), "NOT_SET_UP");
});

test("the dashboard page knows which account opened it", () => {
  const g = makeGoogle({ active: 'mate"<b>@example.com', effective: 'mate"<b>@example.com' });
  const s = loadServer(g, '<!DOCTYPE html><body data-opened-as="%PT_OPENED_AS%">DASHBOARD_PAGE');
  s.setup = undefined; // not needed: doGet reads no sheet
  const out = s.doGet({});
  assert.equal(out.mime, undefined, "a page, not text");
  assert.ok(out.getContent().includes('data-opened-as="mate&quot;&lt;b&gt;@example.com"'), out.getContent());
});

test("a visitor whose e-mail box was left unticked is told how to fix it", () => {
  const { s } = ready({ active: "", effective: "" }); // the dashboard runs as them; Google gave no address at all
  const out = s.doGet({});
  assert.equal(out.mime, "TEXT");
  assert.match(out.getContent(), /e-mail address/);
  assert.match(out.getContent(), /Select all/);
  assert.match(out.getContent(), /myaccount.google.com.permissions/);
});


// ------------------------------------------------------------------ several pictures and videos (v2)
const PIECE = 4194304;
const UPLOAD = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable";
const SESSION = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=abc";
const pics = (n) => Array.from({ length: n }, (_, i) => JPEG(100 + i).toString("base64"));
const video = (bytes = 2 * PIECE + 100, more = {}) => ({ id: "0f0f0f0f0f0f", name: "clip.mp4", bytes,
  parts: Math.ceil(bytes / PIECE), type: "video/mp4", ...more });
const good2 = (more = {}) => ({ ...good(), v: 2, pictures: [], ...more });
const rowOf = (g, id) => {
  const rows = g.sheet("Reports").rows;
  const r = rows.find((x) => x[2] === id);
  return r && Object.fromEntries(rows[0].map((h, i) => [h, r[i] === undefined ? "" : r[i]]));
};
const piece = (index, v = video(), more = {}) => {
  const size = index < v.parts - 1 ? PIECE : v.bytes - PIECE * (v.parts - 1);
  return { v: 2, part_of: "a1b2c3d4e5f6", video: v.id, index, parts: v.parts,
    data: Buffer.alloc(size, index + 1).toString("base64"), ...more };
};
const started = (g) => g.fetchAnswers.push({ code: 200, text: "", headers: { location: SESSION } });

test("v2 report keeps every picture", () => {
  const { g, s } = ready();
  assert.deepEqual(post(s, good2({ pictures: pics(3) })), { ok: true, id: "a1b2c3d4e5f6" });
  assert.equal(g.files().length, 3);
  const row = rowOf(g, "a1b2c3d4e5f6");
  const more = String(row["More pictures"]).split(",");
  assert.equal(more.length, 2);
  assert.ok(row.Picture && !more.includes(row.Picture));
  const r = plain(s.ptList(0)).reports[0];
  assert.equal(r.pictures, 3);
  assert.equal(r.picture, true);
  assert.equal(post(s, good2({ id: "bbbbbbbbbbbb" })).ok, true, "v2 with no pictures and no video");
});

test("a sixth picture, or v2 with a single picture field, is refused", () => {
  const { g, s } = ready();
  assert.equal(post(s, good2({ pictures: pics(6) })).ok, false);
  assert.equal(post(s, good2({ picture: pics(1)[0] })).ok, false);
  assert.equal(post(s, good2({ pictures: "x" })).ok, false);
  for (const v of [video(25000001), video(1000, { parts: 2 }), video(1000, { type: "text/plain" }),
    video(1000, { id: "nope" }), video(1000, { name: "" })]) {
    assert.equal(post(s, good2({ video: v })).ok, false, JSON.stringify(v));
  }
  assert.equal(g.sheet("Reports").rows.length, 1);
});

test("a video is started as one resumable upload", () => {
  const { g, s } = ready();
  started(g);
  assert.deepEqual(post(s, good2({ video: video() })), { ok: true, id: "a1b2c3d4e5f6" });
  const [call] = g.fetches;
  assert.equal(call.url, UPLOAD);
  assert.equal(call.opts.method, "post");
  assert.equal(call.opts.headers.Authorization, "Bearer token");
  assert.equal(call.opts.headers["X-Upload-Content-Type"], "video/mp4");
  assert.equal(call.opts.headers["X-Upload-Content-Length"], String(2 * PIECE + 100));
  assert.deepEqual(JSON.parse(call.opts.payload), { name: "a1b2c3d4e5f6.mp4", parents: [g.props.get("VIDEOS_ID")] });
  assert.equal(rowOf(g, "a1b2c3d4e5f6").Video, "Arriving 0 of 3");
  assert.equal(JSON.parse(g.props.get("VIDEO_a1b2c3d4e5f6")).session, SESSION);
  assert.equal(plain(s.ptList(0)).reports[0].video, "arriving 0 of 3");
  assert.equal(g.props.get("DAY_VIDEO_BYTES"), String(2 * PIECE + 100));
});

test("a video that cannot be started keeps the report waiting on the PC", () => {
  const { g, s } = ready();
  g.fetchAnswers.push({ code: 403, text: "no" });
  assert.deepEqual(post(s, good2({ pictures: pics(2), video: video() })), { ok: false, why: "busy" });
  assert.equal(g.sheet("Reports").rows.length, 1);
  assert.equal(g.files().length, 0, "no pictures kept twice when it comes again");
});

test("pieces go into that upload in order and the last makes the file", () => {
  const { g, s } = ready();
  started(g);
  post(s, good2({ video: video() }));
  g.fetchAnswers.push({ code: 308, text: "" }, { code: 308, text: "" }, { code: 200, text: JSON.stringify({ id: "vid1" }) });
  for (const i of [0, 1, 2]) {
    assert.deepEqual(post(s, piece(i)), { ok: true, id: "a1b2c3d4e5f6", index: i });
    const call = g.fetches.at(-1);
    assert.equal(call.url, SESSION);
    assert.equal(call.opts.method, "put");
    assert.equal(call.opts.followRedirects, false);
    const start = i * PIECE, size = i < 2 ? PIECE : 100;
    assert.equal(call.opts.headers["Content-Range"], `bytes ${start}-${start + size - 1}/${2 * PIECE + 100}`);
    assert.equal(call.opts.payload.length, size);
  }
  assert.equal(rowOf(g, "a1b2c3d4e5f6").Video, "vid1");
  assert.equal(g.props.get("VIDEO_a1b2c3d4e5f6"), undefined);
  assert.equal(plain(s.ptList(0)).reports[0].video, "ready");
  assert.deepEqual(post(s, piece(2)), { ok: true, id: "a1b2c3d4e5f6", index: 2 }, "a late repeat of the last");
});

test("a repeated piece is answered ok and not sent again; one out of order is busy", () => {
  const { g, s } = ready();
  started(g);
  post(s, good2({ video: video() }));
  assert.deepEqual(post(s, piece(1)), { ok: false, why: "busy" });
  assert.equal(g.fetches.length, 1);
  g.fetchAnswers.push({ code: 308, text: "" });
  post(s, piece(0));
  const n = g.fetches.length;
  assert.deepEqual(post(s, piece(0)), { ok: true, id: "a1b2c3d4e5f6", index: 0 });
  assert.equal(g.fetches.length, n);
  assert.equal(rowOf(g, "a1b2c3d4e5f6").Video, "Arriving 1 of 3");
  g.fetchAnswers.push({ code: 503, text: "" });
  assert.deepEqual(post(s, piece(1)), { ok: false, why: "busy" }, "Google busy: the app tries again");
  assert.equal(JSON.parse(g.props.get("VIDEO_a1b2c3d4e5f6")).taken, 1);
  assert.equal(post(s, piece(1, video(), { data: "AAAA" })).ok, false, "a piece of the wrong size");
});

test("a piece for an unknown, deleted or video-less report is not wanted", () => {
  const { g, s } = ready();
  assert.match(post(s, piece(0)).why, /^no video wanted/);
  post(s, good2({ pictures: pics(2) }));
  assert.match(post(s, piece(0)).why, /^no video wanted/);
  s.ptDelete("a1b2c3d4e5f6");
  started(g);
  post(s, good2({ id: "bbbbbbbbbbbb", video: video() }));
  s.ptDelete("bbbbbbbbbbbb");
  assert.equal(g.props.get("VIDEO_bbbbbbbbbbbb"), undefined);
  assert.match(post(s, piece(0, video(), { part_of: "bbbbbbbbbbbb" })).why, /^no video wanted/);
  assert.equal(post(s, piece(0, video(), { part_of: "nope" })).ok, false);
});

test("past the day's video budget the report is kept without its video, with a note", () => {
  const { g, s } = ready();
  g.props.set("DAY", TODAY());
  g.props.set("DAY_VIDEO_BYTES", String(300000000 - 1000));
  assert.deepEqual(post(s, good2({ video: video() })), { ok: true, id: "a1b2c3d4e5f6" });
  assert.equal(g.fetches.length, 0);
  const row = rowOf(g, "a1b2c3d4e5f6");
  assert.equal(row.Video, "");
  assert.match(row.Note, /video/i);
  assert.match(post(s, piece(0)).why, /^no video wanted/);
});

test("with under 1 GB free in Drive reports keep coming without media", () => {
  const { g, s } = ready();
  g.storageLimit = 15000000000;
  g.storageUsed = 15000000000 - 500000000;
  assert.deepEqual(post(s, good2({ pictures: pics(2), video: video() })), { ok: true, id: "a1b2c3d4e5f6" });
  assert.equal(g.files().length, 0);
  assert.equal(g.fetches.length, 0);
  assert.match(rowOf(g, "a1b2c3d4e5f6").Note, /Drive/);
  g.storageLimit = 0; // no limit
  assert.equal(post(s, good({ id: "bbbbbbbbbbbb", picture: pics(1)[0] })).ok, true);
  assert.equal(g.files().length, 1);
});

test("a dropped video marks the row", () => {
  const { g, s } = ready();
  started(g);
  post(s, good2({ video: video() }));
  assert.deepEqual(post(s, { v: 2, part_of: "a1b2c3d4e5f6", video: "0f0f0f0f0f0f", dropped: true }),
    { ok: true, id: "a1b2c3d4e5f6" });
  assert.equal(rowOf(g, "a1b2c3d4e5f6").Video, "Did not arrive");
  assert.equal(g.props.get("VIDEO_a1b2c3d4e5f6"), undefined);
  assert.equal(plain(s.ptList(0)).reports[0].video, "missing");
});

test("deleting a report bins its pictures and its video", () => {
  const { g, s } = ready();
  started(g);
  post(s, good2({ pictures: pics(3), video: video(1000) }));
  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ id: "vid1" }) });
  post(s, piece(0, video(1000)));
  g.items.set("vid1", { id: "vid1", kind: "file", name: "a1b2c3d4e5f6.mp4", mime: "video/mp4", bytes: [],
    parent: g.props.get("VIDEOS_ID"), trashed: false });
  s.ptDelete("a1b2c3d4e5f6");
  assert.ok(g.files().every((f) => f.trashed), "every picture and the video are in the bin");
  assert.equal(g.files().length, 4);
});

test("a moved script forwards pieces and dropped messages", () => {
  const { g, s } = ready();
  moved(g, s);
  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ ok: true, id: "a1b2c3d4e5f6", index: 0 }) });
  assert.deepEqual(post(s, piece(0)), { ok: true, id: "a1b2c3d4e5f6", index: 0 });
  assert.equal(g.fetches.at(-1).url, NEW_RECEIVER);
  assert.equal(JSON.parse(g.fetches.at(-1).opts.payload).index, 0);
  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ ok: false, why: "no video wanted: no such report" }) });
  assert.match(post(s, piece(0)).why, /^no video wanted/);
  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ ok: true, id: "a1b2c3d4e5f6" }) });
  assert.deepEqual(post(s, { v: 2, part_of: "a1b2c3d4e5f6", video: "0f0f0f0f0f0f", dropped: true }),
    { ok: true, id: "a1b2c3d4e5f6" });
});

test("setup adds the two new columns to an existing sheet and makes Videos", () => {
  const { g, s } = ready();
  for (const tab of ["Reports", "Deleted"]) g.sheet(tab).rows[0] = HEADER.slice(0, 13);
  g.props.delete("VIDEOS_ID");
  s.setup();
  for (const tab of ["Reports", "Deleted"]) assert.deepEqual(plain(g.sheet(tab).rows[0]), HEADER);
  assert.equal(g.items.get(g.props.get("VIDEOS_ID")).name, "Videos");
  assert.equal(g.items.get(g.props.get("VIDEOS_ID")).parent, g.props.get("FOLDER_ID"));
});

test("bringOver carries every picture and a complete video, not one still arriving", () => {
  const { g, s } = ready();
  const old = g.SpreadsheetApp.create("PostTerra feedback reports");
  const tab = old.insertSheet("Reports");
  const folder = g.DriveApp.createFolder("old");
  const make = (name) => folder.createFile(g.Utilities.newBlob(Array.from(JPEG(40)), "image/jpeg", name)).getId();
  tab.appendRow(HEADER);
  const row = (id, more) => HEADER.map((h) => ({ Received: "2026-11-01T10:00:00.000Z", Sent: "2026-11-01T18:00:00",
    ID: id, Kind: "Problem", Rating: 2, Message: `old ${id}`, Status: "New", ...more })[h] ?? "");
  tab.appendRow(row("dddddddddddd", { Picture: make("d1.jpg"), "More pictures": [make("d2.jpg"), make("d3.jpg")].join(","),
    Video: make("d.mp4") }));
  tab.appendRow(row("eeeeeeeeeeee", { Video: "Arriving 1 of 3" }));
  s.BRING_OVER_FROM = old.getUrl();
  s.bringOver();
  const d = rowOf(g, "dddddddddddd");
  const mine = (id) => g.items.get(id) && g.items.get(id).parent;
  assert.equal(mine(d.Picture), g.props.get("PICTURES_ID"));
  assert.deepEqual(String(d["More pictures"]).split(",").map(mine), [g.props.get("PICTURES_ID"), g.props.get("PICTURES_ID")]);
  assert.equal(mine(d.Video), g.props.get("VIDEOS_ID"));
  assert.equal(rowOf(g, "eeeeeeeeeeee").Video, "Did not arrive");
  assert.match(g.logs.at(-1), /Brought over 2 reports \(3 pictures, 1 video\)/);
});

test("ptPicture reads the nth picture; ptList gives a video's Drive address once it is complete", () => {
  const { g, s } = ready();
  started(g);
  const sent = pics(3);
  post(s, good2({ pictures: sent, video: video(1000) }));
  assert.equal(s.ptPicture("a1b2c3d4e5f6", 2), "data:image/jpeg;base64," + sent[2]);
  assert.equal(s.ptPicture("a1b2c3d4e5f6"), "data:image/jpeg;base64," + sent[0]);
  assert.equal(s.ptPicture("a1b2c3d4e5f6", 5), "");
  assert.equal(plain(s.ptList(0)).reports[0].videoUrl, "");
  g.fetchAnswers.push({ code: 200, text: JSON.stringify({ id: "vid1" }) });
  post(s, piece(0, video(1000)));
  assert.equal(plain(s.ptList(0)).reports[0].videoUrl, "https://drive.google.com/file/d/vid1/view");
});
