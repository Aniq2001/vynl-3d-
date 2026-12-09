"use strict";
// The dashboard page's pure helpers (dashboard.js), under Node.
const test = require("node:test");
const assert = require("node:assert/strict");
const PT = require("../dashboard.js");

test("stars", () => {
  assert.equal(PT.stars(0), "—");
  assert.equal(PT.stars(3), "★★★☆☆");
  assert.equal(PT.stars(5), "★★★★★");
});

test("firstLine keeps the first line, cut short", () => {
  assert.equal(PT.firstLine("a\nb"), "a");
  assert.equal(PT.firstLine("  \n  second line"), "second line");
  assert.equal(PT.firstLine("x".repeat(100), 10), "xxxxxxxxx…");
  assert.equal(PT.firstLine(""), "");
});

test("when shows day, month and time in the viewer's time zone", () => {
  assert.match(PT.when("2026-12-09T14:02:33.000Z"), /^\d{1,2} [A-Z][a-z]{2} \d\d:\d\d$/);
  assert.match(PT.whenLong("2026-12-09T14:02:33.000Z"), /^\d{1,2} [A-Z][a-z]{2} 2026 \d\d:\d\d$/);
  assert.equal(PT.when("not a date"), "not a date");
});

test("version comes from the details", () => {
  assert.equal(PT.version("App version: 0.1.0\nGraphics: High"), "0.1.0");
  assert.equal(PT.version("Graphics: High"), "");
});

test("matches filters by kind, status and words", () => {
  const r = { kind: "Idea", status: "New", message: "More doors", contact: "", details: "", note: "Door pack in 0.2" };
  assert.equal(PT.matches(r, { kind: "", status: "", q: "" }), true);
  assert.equal(PT.matches(r, { kind: "Problem", status: "", q: "" }), false);
  assert.equal(PT.matches(r, { kind: "Idea", status: "Done", q: "" }), false);
  assert.equal(PT.matches(r, { kind: "", status: "New", q: "DOOR PACK" }), true, "finds words in the note, any case");
  assert.equal(PT.matches(r, { kind: "", status: "", q: "windows" }), false);
});

test("mailto gives a link for a plain address", () => {
  assert.equal(PT.mailto("ali@example.com"), "mailto:ali@example.com?subject=Your%20SketchMapper%20feedback");
});

test("mailto rejects anything but a plain address", () => {
  for (const bad of ["a@b.co?bcc=x@y.z", "javascript:alert(1)//@x.co", "a@b", "", "a b@c.co", "<a@b.co>",
    "a@b.co\nBcc: x@y.z", "a%0ABcc%3Ax%40y.z@evil.co"]) {
    assert.equal(PT.mailto(bad), "", bad);
  }
});
