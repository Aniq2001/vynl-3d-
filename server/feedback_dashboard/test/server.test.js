"use strict";
// The Google side (server.js) under Node, with stand-ins for Google's services (fakes.js).
const test = require("node:test");
const assert = require("node:assert/strict");
const { makeGoogle, loadServer, JPEG } = require("./fakes");

const PAGE = "<!DOCTYPE html><title>dash</title>DASHBOARD_PAGE";
const HEADER = ["Received", "Sent", "ID", "Kind", "Rating", "Message", "Contact", "Details", "Picture", "Status",
  "Note", "Changed by", "Changed at"];
const plain = (x) => JSON.parse(JSON.stringify(x)); // values from the script's own realm, made comparable

function ready(opts) {
  const g = makeGoogle(opts);
  const s = loadServer(g, PAGE);
  s.setup();
  return { g, s };
}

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
    const page = s.doGet({}).getContent();
    assert.equal(page.includes("DASHBOARD_PAGE"), shows, `${active || "anonymous"} as ${effective}`);
    if (!shows) assert.match(page, /nothing here/);
  }
});
