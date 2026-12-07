// The relay (src/index.js) with a fake Workers KV and a fake GitHub: a good preset is kept for review and a pull
// request is opened; too big, not a zip and too many sends are refused with a plain sentence; the waiting file is
// only handed out with the jobs' secret; the sender's address is never kept.
// Run: node --test community_service/relay/test/
import assert from "node:assert/strict";
import { test } from "node:test";

import { handle, LIMITS } from "../src/index.js";

class FakeKV {
  constructor() { this.data = new Map(); this.puts = []; this.meta = new Map(); }
  async get(key, type) {
    const v = this.data.get(key);
    if (v === undefined) return null;
    if (type === "arrayBuffer") return v;
    return typeof v === "string" ? v : new TextDecoder().decode(v);
  }
  async put(key, value, options) { this.data.set(key, value); this.puts.push({ key, options }); this.meta.set(key, options?.metadata); }
  async delete(key) { this.data.delete(key); }
  async list({ prefix = "", cursor } = {}) {
    const names = [...this.data.keys()].filter(k => k.startsWith(prefix)).sort();
    const start = Number(cursor || 0);
    const page = names.slice(start, start + 2);  // small pages: the relay must follow the cursor
    const done = start + 2 >= names.length;
    return { keys: page.map(name => ({ name, metadata: this.meta.get(name) })), list_complete: done,
             cursor: done ? undefined : String(start + 2) };
  }
}

function fakeGitHub(fail = false) {
  const calls = [];
  const gh = async (url, init = {}) => {
    calls.push({ url: String(url), method: init.method || "GET", body: init.body ? String(init.body) : "" });
    if (fail) return new Response(JSON.stringify({ message: "Bad credentials" }), { status: 401 });
    if (String(url).endsWith("/git/ref/heads/main")) return Response.json({ object: { sha: "abc123" } });
    if (String(url).endsWith("/pulls")) return Response.json({ number: 7, html_url: "https://github.com/x/pull/7" }, { status: 201 });
    return Response.json({}, { status: 201 });
  };
  return { gh, calls };
}

function env(kv = new FakeKV()) {
  return { PENDING: kv, INTAKE_REPO: "Anthony03s/sketchmapper-community-intake", SALT: "pepper",
           GITHUB_TOKEN: "test-token", JOBS_SECRET: "jobs-secret" };
}

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);

function zipBytes(size = 1000) {
  const b = new Uint8Array(size);
  b.set([0x50, 0x4b, 0x03, 0x04]);
  return b;
}

function submitRequest({ preset = zipBytes(), meta = null, thumb = PNG, ip = "203.0.113.9" } = {}) {
  const form = new FormData();
  form.append("preset", new Blob([preset], { type: "application/octet-stream" }), "preset.ptpreset");
  form.append("meta", JSON.stringify(meta || { name: "Teak door", author: "Ali", kind: "design", category: "Doors" }));
  form.append("thumb", new Blob([thumb], { type: "image/png" }), "thumb.png");
  return new Request("https://relay.example/submit", { method: "POST", body: form, headers: { "CF-Connecting-IP": ip } });
}

test("submit stores and opens a pull request", async () => {
  const e = env();
  const { gh, calls } = fakeGitHub();
  const res = await handle(submitRequest(), e, gh);
  assert.equal(res.status, 200);
  const { id } = await res.json();
  assert.match(id, /^teak-door-[0-9a-f]{6}$/);
  const kept = await e.PENDING.get(`pending:${id}`, "arrayBuffer");
  assert.equal(new Uint8Array(kept).length, 1000);
  assert.equal(e.PENDING.puts.find(p => p.key === `pending:${id}`).options.expirationTtl, 60 * 86400);
  const pull = calls.find(c => c.url.endsWith("/repos/Anthony03s/sketchmapper-community-intake/pulls"));
  assert.ok(pull, "a pull request was opened");
  const body = JSON.parse(pull.body);
  assert.equal(body.title, "Preset: Teak door by Ali");
  assert.equal(body.head, `submit/${id}`);
  const branch = calls.find(c => c.url.endsWith("/git/refs") && c.method === "POST");
  assert.equal(JSON.parse(branch.body).ref, `refs/heads/submit/${id}`);
  const json = calls.find(c => c.url.includes(`/contents/submissions/${id}.json`));
  const submission = JSON.parse(Buffer.from(JSON.parse(json.body).content, "base64").toString());
  assert.equal(submission.file, `https://relay.example/pending/${id}`);
  assert.equal(submission.name, "Teak door");
  assert.match(submission.sha256, /^[0-9a-f]{64}$/);
  assert.ok(calls.some(c => c.url.includes(`/contents/submissions/${id}.png`)));
  const everything = JSON.stringify(calls) + JSON.stringify([...e.PENDING.data.keys()]);
  assert.ok(!everything.includes("203.0.113.9"), "the sender's address is never kept");
});

test("rejects 9 MB", async () => {
  const { gh, calls } = fakeGitHub();
  const res = await handle(submitRequest({ preset: zipBytes(9 * 1024 * 1024) }), env(), gh);
  assert.equal(res.status, 413);
  assert.match((await res.json()).error, /8 MB/);
  assert.equal(calls.length, 0);
});

test("rejects non-zip", async () => {
  const { gh } = fakeGitHub();
  const res = await handle(submitRequest({ preset: new TextEncoder().encode("hello, not a zip") }), env(), gh);
  assert.equal(res.status, 400);
  assert.match((await res.json()).error, /not a preset/i);
});

test("rejects a long name and a thumbnail that is not a PNG", async () => {
  const { gh } = fakeGitHub();
  let res = await handle(submitRequest({ meta: { name: "x".repeat(61), author: "Ali", kind: "design", category: "Doors" } }), env(), gh);
  assert.equal(res.status, 400);
  assert.match((await res.json()).error, /60/);
  res = await handle(submitRequest({ thumb: new TextEncoder().encode("GIF89a") }), env(), gh);
  assert.equal(res.status, 400);
  assert.match((await res.json()).error, /PNG/);
});

test("sixth send in an hour gets 429", async () => {
  const e = env();
  const { gh } = fakeGitHub();
  for (let i = 0; i < LIMITS.perHour; i++) {
    assert.equal((await handle(submitRequest(), e, gh)).status, 200);
  }
  const res = await handle(submitRequest(), e, gh);
  assert.equal(res.status, 429);
  assert.match((await res.json()).error, /hour/);
  assert.equal((await handle(submitRequest({ ip: "198.51.100.1" }), e, gh)).status, 200, "another sender still can");
});

test("pending needs the secret", async () => {
  const e = env();
  const { gh } = fakeGitHub();
  const { id } = await (await handle(submitRequest(), e, gh)).json();
  const url = `https://relay.example/pending/${id}`;
  assert.equal((await handle(new Request(url), e, gh)).status, 403);
  assert.equal((await handle(new Request(url, { headers: { "X-Jobs-Secret": "wrong" } }), e, gh)).status, 403);
  const ok = await handle(new Request(url, { headers: { "X-Jobs-Secret": "jobs-secret" } }), e, gh);
  assert.equal(ok.status, 200);
  assert.equal(new Uint8Array(await ok.arrayBuffer()).length, 1000);
  const del = await handle(new Request(url, { method: "DELETE", headers: { "X-Jobs-Secret": "jobs-secret" } }), e, gh);
  assert.equal(del.status, 204);
  assert.equal((await handle(new Request(url, { headers: { "X-Jobs-Secret": "jobs-secret" } }), e, gh)).status, 404);
});

test("a GitHub failure answers 502 and keeps nothing", async () => {
  const e = env();
  const { gh } = fakeGitHub(true);
  const res = await handle(submitRequest(), e, gh);
  assert.equal(res.status, 502);
  assert.ok(![...e.PENDING.data.keys()].some(k => k.startsWith("pending:")));
});

test("one IPv6 network (a /64) is one sender", async () => {
  const e = env();
  const { gh } = fakeGitHub();
  for (let i = 0; i < LIMITS.perHour; i++) {
    const res = await handle(submitRequest({ ip: `2001:db8:1:2::${(i + 1).toString(16)}` }), e, gh);
    assert.equal(res.status, 200);
  }
  const res = await handle(submitRequest({ ip: "2001:0db8:0001:0002:ffff:1:2:3" }), e, gh);
  assert.equal(res.status, 429, "a new address in the same /64 is the same sender");
  assert.equal((await handle(submitRequest({ ip: "2001:db8:1:3::1" }), e, gh)).status, 200, "another /64 can");
});

test("all senders together have a daily cap", async () => {
  const e = env();
  const { gh } = fakeGitHub();
  for (let i = 0; i < LIMITS.perDayAll; i++) {
    const res = await handle(submitRequest({ ip: `198.51.${Math.floor(i / 200)}.${(i % 200) + 1}` }), e, gh);
    assert.equal(res.status, 200);
  }
  const res = await handle(submitRequest({ ip: "192.0.2.77" }), e, gh);
  assert.equal(res.status, 429);
  assert.match((await res.json()).error, /today/);
});

test("too many files waiting for review: refused until some are reviewed", async () => {
  const e = env();
  const { gh } = fakeGitHub();
  const big = Math.ceil(LIMITS.pendingBytes / 3);
  for (let i = 0; i < 3; i++) await e.PENDING.put(`pending:old-${i}`, new Uint8Array(1), { metadata: { size: big } });
  const res = await handle(submitRequest(), e, gh);
  assert.equal(res.status, 503);
  assert.match((await res.json()).error, /waiting/);
  await e.PENDING.delete("pending:old-0");
  assert.equal((await handle(submitRequest({ ip: "192.0.2.5" }), e, gh)).status, 200);
});

test("a send counts even when GitHub fails", async () => {
  const e = env();
  const { gh } = fakeGitHub(true);
  for (let i = 0; i < LIMITS.perHour; i++) assert.equal((await handle(submitRequest(), e, gh)).status, 502);
  assert.equal((await handle(submitRequest(), e, gh)).status, 429);
});

test("only the preset's own fields reach GitHub, and the description must be short", async () => {
  const e = env();
  const { gh, calls } = fakeGitHub();
  const meta = { name: "Teak door", author: "Ali", kind: "design", category: "Doors", description: "Dark.",
                 tags: ["wood"], extra: "kept nowhere" };
  const { id } = await (await handle(submitRequest({ meta }), e, gh)).json();
  const json = calls.find(c => c.url.includes(`/contents/submissions/${id}.json`));
  const submission = JSON.parse(Buffer.from(JSON.parse(json.body).content, "base64").toString());
  assert.equal(submission.description, "Dark.");
  assert.deepEqual(submission.tags, ["wood"]);
  assert.ok(!("extra" in submission));
  const long = await handle(submitRequest({ meta: { ...meta, description: "x".repeat(1001) }, ip: "192.0.2.9" }), e, gh);
  assert.equal(long.status, 400);
});
