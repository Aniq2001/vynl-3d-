// SketchMapper community relay (a Cloudflare Worker, free plan).
//
// POST /submit         a shared preset (form fields: preset = the .ptpreset, meta = its preset.json, thumb = the tile
//                      PNG): light checks, a rate limit per sender, the file kept in Workers KV for 60 days, and a pull
//                      request on the PRIVATE intake repository (submissions/<id>.json + .png). Answers {"id"}, or
//                      {"error": "<plain sentence>"} with 400 / 413 / 429 / 502.
// GET /pending/<id>    the kept file, for the review jobs only (header X-Jobs-Secret).
// DELETE /pending/<id> drop it once published (same header).
//
// Kept small on purpose (10 ms of CPU a request): the file is never unpacked here; the real checks run in the
// intake repository's jobs (tools/presets.py, the same checks as the app). Nothing about the sender is kept but a
// salted hash of their address, only to count sends for the rate limit.
//
// Environment: KV namespace PENDING; var INTAKE_REPO ("owner/name"); secrets GITHUB_TOKEN (a fine-grained token for
// the intake repository only: Contents + Pull requests, read and write), JOBS_SECRET, SALT. See ../../SETUP.md.

export const LIMITS = {
  presetBytes: 8 * 1024 * 1024,
  thumbBytes: 300 * 1024,
  perHour: 5,
  perDay: 20,
  perDayAll: 100,  // all senders together: the free plan's 1,000 KV writes a day and the reviewer's time
  pendingBytes: 600 * 1024 * 1024,  // files waiting for review (the free plan keeps 1 GB)
  keepDays: 60,
  metaText: 16 * 1024,
  name: 60,
  author: 40,
  category: 40,
  description: 1000,
  tags: 10,
  tag: 30,
};
const KINDS = ["design", "component", "material", "theme"];
const ID = /^[a-z0-9-]{1,48}$/;
const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const ZIP = [0x50, 0x4b, 0x03, 0x04];

function answer(status, body) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const refuse = (status, error) => answer(status, { error });

function startsWith(bytes, head) {
  return bytes.length >= head.length && head.every((b, i) => bytes[i] === b);
}

async function sha256Hex(data) {
  const digest = await crypto.subtle.digest("SHA-256", typeof data === "string" ? new TextEncoder().encode(data) : data);
  return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, "0")).join("");
}

function base64(bytes) {
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}

export function slug(name, max = 30) {
  const s = String(name).normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return (s.slice(0, max).replace(/-+$/, "") || "preset");
}

function newId(name) {
  const r = new Uint8Array(3);
  crypto.getRandomValues(r);
  return `${slug(name)}-${[...r].map(b => b.toString(16).padStart(2, "0")).join("")}`;
}

function sameSecret(given, wanted) {
  if (typeof given !== "string" || typeof wanted !== "string" || !wanted) return false;
  let diff = given.length ^ wanted.length;
  for (let i = 0; i < wanted.length; i++) diff |= wanted.charCodeAt(i) ^ given.charCodeAt(i % (given.length || 1));
  return diff === 0;
}

function checkMeta(text) {
  let meta;
  if (typeof text !== "string" || text.length > LIMITS.metaText) return [null, "The preset's description is too long."];
  try { meta = JSON.parse(text); } catch { return [null, "The preset's description is not readable."]; }
  if (!meta || typeof meta !== "object" || Array.isArray(meta)) return [null, "The preset's description is not readable."];
  const name = typeof meta.name === "string" ? meta.name.trim() : "";
  if (!name) return [null, "The preset needs a name."];
  if (name.length > LIMITS.name) return [null, `The name is longer than ${LIMITS.name} characters.`];
  if (typeof meta.author !== "string" || meta.author.length > LIMITS.author)
    return [null, `The author's name must be at most ${LIMITS.author} characters.`];
  if (!KINDS.includes(meta.kind)) return [null, "The preset's kind is not one SketchMapper shares."];
  if (typeof meta.category !== "string" || !meta.category || meta.category.length > LIMITS.category)
    return [null, "The preset needs a category."];
  const description = meta.description ?? "";
  if (typeof description !== "string" || description.length > LIMITS.description)
    return [null, `The description must be at most ${LIMITS.description} characters.`];
  const tags = meta.tags ?? [];
  if (!Array.isArray(tags) || tags.length > LIMITS.tags ||
      !tags.every(t => typeof t === "string" && t.length <= LIMITS.tag))
    return [null, `At most ${LIMITS.tags} tags of at most ${LIMITS.tag} characters.`];
  // only these reach GitHub (the submission file is committed whole)
  return [{ name, author: meta.author, kind: meta.kind, category: meta.category, description, tags }, null];
}

// The sender for the rate limit: an IPv4 address, or an IPv6 address's /64 (one customer's whole network).
export function senderOf(ip) {
  if (!ip.includes(":")) return ip;
  const [head, tail] = ip.toLowerCase().split("::");
  const h = head ? head.split(":") : [];
  const t = tail ? tail.split(":") : [];
  const groups = tail === undefined ? h : [...h, ...Array(Math.max(0, 8 - h.length - t.length)).fill("0"), ...t];
  return groups.slice(0, 4).map(g => g.replace(/^0+(?=.)/, "")).join(":") + "::/64";
}

async function rateLimited(env, request) {
  const ip = request.headers.get("CF-Connecting-IP") || "unknown";
  const who = await sha256Hex(`${env.SALT || ""}:${senderOf(ip)}`);
  const now = new Date().toISOString();
  const today = now.slice(0, 10).replace(/-/g, "");
  const hour = `rate:${who}:${now.slice(0, 13).replace(/[-T]/g, "")}`;
  const day = `rate:${who}:${today}`;
  const all = `rate:all:${today}`;
  const inHour = Number(await env.PENDING.get(hour)) || 0;
  const inDay = Number(await env.PENDING.get(day)) || 0;
  const inAll = Number(await env.PENDING.get(all)) || 0;
  if (inHour >= LIMITS.perHour) return [true, "Too many shares this hour: try again in an hour."];
  if (inDay >= LIMITS.perDay) return [true, "Too many shares today: try again tomorrow."];
  if (inAll >= LIMITS.perDayAll) return [true, "The community has had many shares today: try again tomorrow."];
  return [false, async () => {
    await env.PENDING.put(hour, String(inHour + 1), { expirationTtl: 2 * 3600 });
    await env.PENDING.put(day, String(inDay + 1), { expirationTtl: 2 * 86400 });
    await env.PENDING.put(all, String(inAll + 1), { expirationTtl: 2 * 86400 });
  }];
}

// Bytes of the files waiting for review (kept with their size; one without counts as a full 8 MB).
async function pendingBytes(env) {
  let total = 0, cursor;
  do {
    const page = await env.PENDING.list({ prefix: "pending:", cursor });
    for (const k of page.keys) total += Number(k.metadata?.size) || LIMITS.presetBytes;
    cursor = page.list_complete ? undefined : page.cursor;
  } while (cursor);
  return total;
}

async function github(gh, env, method, path, body) {
  const res = await gh(`https://api.github.com/repos/${env.INTAKE_REPO}${path}`, {
    method,
    headers: {
      "Authorization": `Bearer ${env.GITHUB_TOKEN}`,
      "Accept": "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "sketchmapper-community-relay",
      ...(body ? { "Content-Type": "application/json" } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`GitHub ${method} ${path}: ${res.status}`);
  return res.json();
}

async function openPullRequest(gh, env, id, submission, thumb) {
  const branch = `submit/${id}`;
  const main = await github(gh, env, "GET", "/git/ref/heads/main");
  await github(gh, env, "POST", "/git/refs", { ref: `refs/heads/${branch}`, sha: main.object.sha });
  const json = new TextEncoder().encode(JSON.stringify(submission, null, 1) + "\n");
  await github(gh, env, "PUT", `/contents/submissions/${id}.json`,
               { message: `Preset ${id}`, content: base64(json), branch });
  await github(gh, env, "PUT", `/contents/submissions/${id}.png`,
               { message: `Preset ${id}: picture`, content: base64(thumb), branch });
  const lines = [
    `![${submission.name}](../blob/${branch}/submissions/${id}.png?raw=true)`,
    "",
    `**${submission.name}** by ${submission.author || "(no name)"}: a ${submission.kind} in ${submission.category}.`,
    "",
    submission.description ? `> ${String(submission.description).slice(0, 1000).replace(/\n/g, "\n> ")}` : "",
    "",
    "The check job comments below with the full check. **Merge** = approve (it is published); **close** = reject.",
  ];
  await github(gh, env, "POST", "/pulls", {
    title: `Preset: ${submission.name} by ${submission.author || "(no name)"}`,
    head: branch, base: "main", body: lines.join("\n"),
  });
}

async function submit(request, env, gh) {
  const length = Number(request.headers.get("Content-Length")) || 0;
  if (length > LIMITS.presetBytes + 2 * LIMITS.thumbBytes)
    return refuse(413, "The preset is bigger than 8 MB: make its pictures smaller.");
  let form;
  try { form = await request.formData(); } catch { return refuse(400, "That is not a preset file."); }
  const file = form.get("preset");
  const thumbFile = form.get("thumb");
  if (!file || typeof file === "string") return refuse(400, "That is not a preset file.");
  if (file.size > LIMITS.presetBytes) return refuse(413, "The preset is bigger than 8 MB: make its pictures smaller.");
  const preset = new Uint8Array(await file.arrayBuffer());
  if (!startsWith(preset, ZIP)) return refuse(400, "That is not a preset file.");
  const [meta, problem] = checkMeta(form.get("meta"));
  if (problem) return refuse(400, problem);
  if (!thumbFile || typeof thumbFile === "string" || thumbFile.size > LIMITS.thumbBytes)
    return refuse(400, "The preset's picture must be a PNG of at most 300 KB.");
  const thumb = new Uint8Array(await thumbFile.arrayBuffer());
  if (!startsWith(thumb, PNG)) return refuse(400, "The preset's picture must be a PNG of at most 300 KB.");
  const [limited, count] = await rateLimited(env, request);
  if (limited) return refuse(429, count);
  if (await pendingBytes(env) + preset.length > LIMITS.pendingBytes)
    return refuse(503, "Many shares are waiting for review: try again in a few days.");
  await count();  // counted before GitHub is asked, so failures count too

  const id = newId(meta.name);
  const origin = new URL(request.url).origin;
  const submission = {
    ...meta, id, file: `${origin}/pending/${id}`, size: preset.length, sha256: await sha256Hex(preset),
    received: new Date().toISOString(),
  };
  await env.PENDING.put(`pending:${id}`, preset,
                        { expirationTtl: LIMITS.keepDays * 86400, metadata: { size: preset.length } });
  try {
    await openPullRequest(gh, env, id, submission, thumb);
  } catch (e) {
    await env.PENDING.delete(`pending:${id}`);
    return refuse(502, "The community could not take it right now. Try again later.");
  }
  return answer(200, { id });
}

async function pending(request, env, id) {
  if (!ID.test(id)) return refuse(404, "Not found.");
  if (!sameSecret(request.headers.get("X-Jobs-Secret"), env.JOBS_SECRET)) return refuse(403, "Not allowed.");
  if (request.method === "DELETE") {
    await env.PENDING.delete(`pending:${id}`);
    return new Response(null, { status: 204 });
  }
  const data = await env.PENDING.get(`pending:${id}`, "arrayBuffer");
  if (data === null) return refuse(404, "Not found (published, rejected or expired).");
  return new Response(data, { status: 200, headers: { "Content-Type": "application/octet-stream" } });
}

export async function handle(request, env, gh = fetch) {
  const url = new URL(request.url);
  try {
    if (url.pathname === "/submit" && request.method === "POST") return await submit(request, env, gh);
    const m = url.pathname.match(/^\/pending\/([^/]+)$/);
    if (m && (request.method === "GET" || request.method === "DELETE")) return await pending(request, env, m[1]);
    return refuse(404, "Not found.");
  } catch (e) {
    return refuse(500, "Something went wrong on the community's side. Try again later.");
  }
}

export default {
  fetch(request, env) {
    return handle(request, env, fetch);
  },
};
