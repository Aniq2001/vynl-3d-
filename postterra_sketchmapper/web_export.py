"""The design as ONE web page (.html) that anyone can open in a browser, on a computer or a phone (no Qt).

Everything is in the file: the shapes (packed), the pictures and our own small viewer (WebGL 2, plain JavaScript). It
uses no library and never goes on the network; the page's own security rule (Content-Security-Policy) forbids it.
Names from the design are only ever put in as text, never as HTML.
"""
from __future__ import annotations

import base64
import html
import io
import json
import re
import zlib
from pathlib import Path

import numpy as np

from . import export_nodes as en

MAX_PICTURE = 2048  # pixels: bigger pictures are made smaller, for phones
MAX_LINES = 600_000  # edge lines; a design with more is shown without them


def _picture_url(img) -> str:
    """A picture as a data: address, JPEG when nothing in it is see-through (smaller), else PNG."""
    from PIL import Image

    im = Image.fromarray(img)
    if max(im.size) > MAX_PICTURE:
        k = MAX_PICTURE / max(im.size)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    buf = io.BytesIO()
    if en.see_through(img):
        im.save(buf, format="PNG", optimize=True)
        kind = "png"
    else:
        im.convert("RGB").save(buf, format="JPEG", quality=88)
        kind = "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _data(nodes) -> tuple:
    """(what the page is told as JSON, the numbers packed)."""
    from .sheets.edges import feature_edges

    lo = np.min([p.vertices.min(axis=0) for n in nodes for p in n.pieces], axis=0)
    hi = np.max([p.vertices.max(axis=0) for n in nodes for p in n.pieces], axis=0)
    middle = (lo + hi) / 2
    looks: dict = {}  # (picture, colour, opacity, piece) -> [(node number, corners (n, 8))]
    pictures, clear, lines, n_lines = {}, {}, [], 0
    for i, node in enumerate(nodes):
        V, F = node.mesh()
        normals, at = en.corner_normals(V, F), 0
        for p in node.pieces:
            n = len(p.faces)
            alone = 0
            if p.image is not None:
                if id(p.image) not in pictures:
                    pictures[id(p.image)], clear[id(p.image)] = p.image, en.see_through(p.image)
                if clear[id(p.image)] or p.opacity < 0.999:
                    alone = id(p)  # the page draws see-through batches farthest first: each tree is one of its own
            key = (id(p.image) if p.image is not None else 0, p.color, round(p.opacity, 3), alone)
            uv = p.uv if p.uv is not None else np.zeros((len(p.vertices), 2))
            if p.image is not None and n:  # whole turns taken off, so big numbers don't blur the picture
                uv = uv - np.floor(uv.min(axis=0))
            corners = np.hstack([p.vertices[p.faces.ravel()] - middle, normals[at:at + n].reshape(-1, 3),
                                 uv[p.faces.ravel()]])
            looks.setdefault(key, []).append((i, corners))
            at += n
        if node.key[0] != "sticker" and n_lines <= MAX_LINES:
            es = feature_edges(V, F)
            n_lines += len(es)
            lines.append(np.stack([es.a, es.b], axis=1).reshape(-1, 3) - middle)
    order = list(pictures)
    blob, batches = io.BytesIO(), []

    def put(a) -> int:
        at = blob.tell()
        blob.write(np.ascontiguousarray(a).tobytes())
        blob.write(b"\x00" * (-blob.tell() % 4))
        return at

    for (pic, colour, opacity, _alone), rows in looks.items():
        all_ = np.vstack([c for _i, c in rows])
        pos = all_[:, :3].astype("<f4")
        nor = np.clip(np.round(all_[:, 3:6] * 127), -127, 127).astype(np.int8)
        uv = all_[:, 6:].astype("<f4")
        same = np.column_stack([pos.view("<i4"), uv.view("<i4"), nor.astype(np.int32)])
        _u, first, inv = np.unique(same, axis=0, return_index=True, return_inverse=True)
        idx = np.asarray(inv).reshape(-1).astype("<u4")
        spans, at = [], 0
        for i, c in rows:
            if spans and spans[-1][0] == i:
                spans[-1][2] += len(c)
            else:
                spans.append([i, at, len(c)])
            at += len(c)
        img = pictures.get(pic)
        batches.append({
            "v": len(first), "n": len(idx), "pos": put(pos[first]),
            "nor": put(np.column_stack([nor[first], np.zeros(len(first), np.int8)])),
            "uv": put(uv[first]) if img is not None else -1, "idx": put(idx),
            "pic": order.index(pic) if img is not None else -1, "col": [c / 255 for c in colour], "a": opacity,
            "mix": bool(opacity < 0.999 or clear.get(pic, False)), "spans": spans})
    edge = np.vstack(lines).astype("<f4") if lines and n_lines <= MAX_LINES else np.zeros((0, 3), "<f4")
    info = {"batches": batches, "lines": {"at": put(edge), "n": len(edge)}, "names": [n.name for n in nodes],
            "half": ((hi - lo) / 2).tolist(), "pictures": [_picture_url(pictures[k]) for k in order]}
    return info, zlib.compress(blob.getvalue(), 9)


def page(title: str, about: str, info: dict, packed: bytes) -> str:
    """The whole page as text."""
    # in a <script> only "<" could end it early; as \\u003c it is the same text to JSON
    told = json.dumps(info, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace(
        "&", "\\u0026")
    parts = {"TITLE": html.escape(title), "ABOUT": html.escape(about), "SCRIPT": _VIEWER, "INFO": told,
             "DATA": base64.b64encode(packed).decode("ascii")}
    return re.sub(r"@@([A-Z]+)@@", lambda m: parts[m[1]], _PAGE)  # one pass: what goes in is not looked at again


def export_html(project, path) -> int:
    """Write the design as one web page. Returns its size in bytes."""
    nodes = en.scene_nodes(project)
    if not nodes:
        raise ValueError("There is nothing to export yet: draw a building or place a model first.")
    info, packed = _data(nodes)
    title = project.title or project.display_title or "Design"
    data = page(str(title), str(project.description or ""), info, packed).encode("utf-8", "replace")
    en.write_whole(Path(path), data)
    return len(data)


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>@@TITLE@@</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#e9eef3;color:#1d2733;font:15px/1.4 system-ui,sans-serif}
canvas{position:fixed;inset:0;width:100%;height:100%;touch-action:none;cursor:grab;outline:none}
canvas:active{cursor:grabbing}
header{position:fixed;left:16px;top:12px;right:16px;pointer-events:none}
h1{font-size:18px;margin:0;overflow-wrap:anywhere}
p{margin:2px 0 0;max-width:60ch;max-height:30vh;overflow:hidden;white-space:pre-line;overflow-wrap:anywhere}
nav{position:fixed;left:0;right:0;bottom:calc(14px + env(safe-area-inset-bottom));display:flex;gap:8px;justify-content:center;flex-wrap:wrap}
button{font:inherit;min-width:64px;min-height:44px;padding:0 14px;border:1px solid #b9c4cf;border-radius:10px;background:#fff;color:inherit;cursor:pointer}
button:hover{background:#f2f6fa}
button:focus-visible{outline:3px solid #2f7dd1;outline-offset:2px}
#name{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(72px + env(safe-area-inset-bottom));background:#1d2733;color:#fff;border-radius:8px;padding:6px 12px;max-width:80vw;overflow-wrap:anywhere}
#name:empty{display:none}
#say{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;padding:24px;pointer-events:none}
#say:empty{display:none}
</style>
</head>
<body>
<canvas id="view" tabindex="0" aria-label="3D view of the design"></canvas>
<header><h1>@@TITLE@@</h1><p>@@ABOUT@@</p></header>
<div id="name" role="status"></div>
<div id="say" role="status">Opening the model...</div>
<nav>
<button type="button" data-view="iso">Iso</button>
<button type="button" data-view="top">Top</button>
<button type="button" data-view="front">Front</button>
<button type="button" data-view="side">Side</button>
</nav>
<script type="text/plain" id="data">@@DATA@@</script>
<script type="application/json" id="info">@@INFO@@</script>
<script>@@SCRIPT@@</script>
</body>
</html>
"""

_VIEWER = r"""
"use strict";
(async function () {
  const $ = id => document.getElementById(id);
  const canvas = $("view"), say = $("say"), label = $("name");
  const gl = canvas.getContext("webgl2", {antialias: true, alpha: false});
  if (!gl) { say.textContent = "This browser can't show 3D (it needs WebGL 2). Please try a newer browser."; return; }
  let info, raw;
  try {
    info = JSON.parse($("info").textContent);
    const text = atob($("data").textContent), packed = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) packed[i] = text.charCodeAt(i);
    const open = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate"));
    raw = await new Response(open).arrayBuffer();
  } catch (e) {
    say.textContent = "The model in this page could not be opened. Please try a newer browser, or export it again.";
    return;
  }

  // ---- what is drawn
  function shader(kind, code) {
    const s = gl.createShader(kind);
    gl.shaderSource(s, "#version 300 es\nprecision highp float;\n" + code);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, "pos"); gl.bindAttribLocation(p, 1, "nor"); gl.bindAttribLocation(p, 2, "uv");
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (const n of ["cam", "sun", "col", "pic", "has"]) at[n] = gl.getUniformLocation(p, n);
    return {p, at};
  }
  const faces = program(
    "in vec3 pos; in vec3 nor; in vec2 uv; uniform mat4 cam; out vec3 n; out vec2 t;" +
    "void main(){ n = nor; t = uv; gl_Position = cam * vec4(pos, 1.0); }",
    "in vec3 n; in vec2 t; uniform vec4 col; uniform vec3 sun; uniform sampler2D pic; uniform bool has; out vec4 o;" +
    "void main(){ vec4 c = col; if (has) c *= texture(pic, t); if (c.a < 0.02) discard;" +
    "vec3 m = normalize(n); if (!gl_FrontFacing) m = -m;" +
    "float l = 0.62 + 0.14 * m.z + 0.34 * max(dot(m, sun), 0.0); o = vec4(min(c.rgb * l, 1.0), c.a); }");
  const thin = program("in vec3 pos; uniform mat4 cam; void main(){ gl_Position = cam * vec4(pos, 1.0); }",
                       "uniform vec4 col; out vec4 o; void main(){ o = col; }");

  function buffer(kind, view) {
    const b = gl.createBuffer();
    gl.bindBuffer(kind, b);
    gl.bufferData(kind, view, gl.STATIC_DRAW);
    return b;
  }
  const batches = info.batches.map(b => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const pos = new Float32Array(raw, b.pos, b.v * 3), idx = new Uint32Array(raw, b.idx, b.n);
    buffer(gl.ARRAY_BUFFER, pos);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    buffer(gl.ARRAY_BUFFER, new Int8Array(raw, b.nor, b.v * 4));
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.BYTE, true, 4, 0);
    if (b.uv >= 0) {
      buffer(gl.ARRAY_BUFFER, new Float32Array(raw, b.uv, b.v * 2));
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
    }
    buffer(gl.ELEMENT_ARRAY_BUFFER, idx);
    const mid = [0, 0, 0];
    for (let i = 0; i < pos.length; i++) mid[i % 3] += pos[i] / b.v;
    return {b, vao, pos, idx, mid};
  });
  const lineVao = gl.createVertexArray();
  gl.bindVertexArray(lineVao);
  buffer(gl.ARRAY_BUFFER, new Float32Array(raw, info.lines.at, info.lines.n * 3));
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const textures = info.pictures.map(url => {
    const t = gl.createTexture(), im = new Image();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([200, 200, 200, 255]));
    im.onload = () => {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      draw();
    };
    im.src = url;
    return t;
  });

  // ---- the camera: it looks at *aim* from *dist* metres away, turned by yaw and pitch (Z is up)
  const half = info.half, R = Math.max(Math.hypot(half[0], half[1], half[2]), 0.01), FOV = 0.7;
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  let yaw = 0, pitch = 0, dist = 1, aim = [0, 0, 0], waiting = false, still = "";
  function axes() {
    const cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
    return {right: [cy, sy, 0], up: [-sy * sp, cy * sp, cp], back: [sy * cp, -cy * cp, sp]};
  }
  function eye(a) { return [0, 1, 2].map(i => aim[i] + a.back[i] * dist); }
  function look(name) {
    if (name === "top") { yaw = 0; pitch = Math.PI / 2; }
    else if (name === "front") { yaw = 0; pitch = 0; }
    else if (name === "side") { yaw = Math.PI / 2; pitch = 0; }
    else { yaw = Math.PI / 4; pitch = 0.6; }
    aim = [0, 0, 0];
    still = name;
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1, a = axes();
    const reach = v => Math.abs(v[0]) * half[0] + Math.abs(v[1]) * half[1] + Math.abs(v[2]) * half[2];
    const t = Math.tan(FOV / 2);
    dist = (Math.max(reach(a.up) / t, reach(a.right) / (t * w / h)) * 1.12 + reach(a.back)) || 1;
    draw();
  }
  function matrix(a) {
    const e = eye(a), w = canvas.width / canvas.height, f = 1 / Math.tan(FOV / 2);
    const far = Math.hypot(...e) + R * 1.1 + dist * 0.01, near = Math.max(far / 20000, Math.hypot(...e) - R * 1.1);
    const A = (far + near) / (near - far), B = 2 * far * near / (near - far), m = new Float32Array(16);
    for (let i = 0; i < 3; i++) {
      m[i * 4] = a.right[i] * f / w; m[i * 4 + 1] = a.up[i] * f; m[i * 4 + 2] = a.back[i] * A; m[i * 4 + 3] = -a.back[i];
    }
    m[12] = -dot(a.right, e) * f / w; m[13] = -dot(a.up, e) * f; m[14] = -dot(a.back, e) * A + B; m[15] = dot(a.back, e);
    return m;
  }
  function paint() {
    waiting = false;
    const k = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * k)), h = Math.max(1, Math.round(canvas.clientHeight * k));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.914, 0.933, 0.953, 1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const a = axes(), cam = matrix(a), e = eye(a);
    function some(list) {
      gl.useProgram(faces.p);
      gl.uniformMatrix4fv(faces.at.cam, false, cam);
      gl.uniform3f(faces.at.sun, 0.36, -0.60, 0.714);
      gl.uniform1i(faces.at.pic, 0);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 1);
      for (const x of list) {
        gl.uniform4f(faces.at.col, x.b.col[0], x.b.col[1], x.b.col[2], x.b.a);
        gl.uniform1i(faces.at.has, x.b.pic >= 0 ? 1 : 0);
        if (x.b.pic >= 0) gl.bindTexture(gl.TEXTURE_2D, textures[x.b.pic]);
        gl.bindVertexArray(x.vao);
        gl.drawElements(gl.TRIANGLES, x.b.n, gl.UNSIGNED_INT, 0);
      }
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }
    gl.disable(gl.BLEND);
    some(batches.filter(x => !x.b.mix));
    gl.enable(gl.BLEND);
    if (info.lines.n) {
      gl.useProgram(thin.p);
      gl.uniformMatrix4fv(thin.at.cam, false, cam);
      gl.uniform4f(thin.at.col, 0.13, 0.17, 0.22, 0.75);
      gl.bindVertexArray(lineVao);
      gl.drawArrays(gl.LINES, 0, info.lines.n);
    }
    gl.depthMask(false);  // see-through things last, the farthest first
    some(batches.filter(x => x.b.mix).sort((p, q) => Math.hypot(...sub(q.mid, e)) - Math.hypot(...sub(p.mid, e))));
    gl.depthMask(true);
    gl.bindVertexArray(null);
  }
  function draw() { if (!waiting) { waiting = true; requestAnimationFrame(paint); } }

  // ---- mouse, touch, keys
  function turn(dx, dy) {
    still = "";
    yaw -= dx * 0.008;
    pitch = Math.min(Math.PI / 2, Math.max(-Math.PI / 2, pitch + dy * 0.008));
    draw();
  }
  function pan(dx, dy) {
    still = "";
    const a = axes(), k = 2 * dist * Math.tan(FOV / 2) / (canvas.clientHeight || 1);
    for (let i = 0; i < 3; i++) aim[i] += (-a.right[i] * dx + a.up[i] * dy) * k;
    draw();
  }
  function zoom(f, x, y) {  // towards the point under the mouse or between the fingers
    still = "";
    const old = dist;
    dist = Math.min(R * 60, Math.max(R / 2000, dist * f));
    const k = 1 - dist / old, h = canvas.clientHeight || 1, s = 2 * old * Math.tan(FOV / 2) / h, a = axes();
    const dx = (x - canvas.clientWidth / 2) * s * k, dy = (h / 2 - y) * s * k;
    for (let i = 0; i < 3; i++) aim[i] += a.right[i] * dx + a.up[i] * dy;
    draw();
  }
  const down = new Map();
  let moved = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    if (!down.size) moved = 0;
    down.set(e.pointerId, [e.clientX, e.clientY]);
    try { canvas.setPointerCapture(e.pointerId); } catch (x) { /* the pointer is gone already */ }
  });
  canvas.addEventListener("pointermove", e => {
    const was = down.get(e.pointerId);
    if (!was) return;
    const now = [e.clientX, e.clientY], dx = now[0] - was[0], dy = now[1] - was[1];
    moved += Math.abs(dx) + Math.abs(dy);
    if (down.size === 1) {
      if (e.buttons & 6 || e.shiftKey) pan(dx, dy); else turn(dx, dy);
    } else if (down.size === 2) {  // two fingers: move together to pan, apart to zoom
      const other = [...down.entries()].find(p => p[0] !== e.pointerId)[1];
      const far = (p, q) => Math.max(20, Math.hypot(p[0] - q[0], p[1] - q[1]));
      pan(dx / 2, dy / 2);
      zoom(far(was, other) / far(now, other), (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
    }
    down.set(e.pointerId, now);
  });
  const up = e => {
    const one = down.size === 1;
    if (down.delete(e.pointerId) && one && moved < 6 && e.type === "pointerup") pick(e.clientX, e.clientY);
  };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    const step = e.deltaMode === 1 ? e.deltaY * 30 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    zoom(Math.exp(Math.max(-300, Math.min(300, step)) * 0.0015), e.clientX, e.clientY);
  }, {passive: false});
  canvas.addEventListener("keydown", e => {
    const go = {ArrowLeft: [30, 0], ArrowRight: [-30, 0], ArrowUp: [0, 30], ArrowDown: [0, -30]}[e.key];
    if (go) { (e.shiftKey ? pan : turn)(go[0], go[1]); e.preventDefault(); }
    else if (e.key === "+" || e.key === "=") zoom(0.85, canvas.clientWidth / 2, canvas.clientHeight / 2);
    else if (e.key === "-") zoom(1.18, canvas.clientWidth / 2, canvas.clientHeight / 2);
  });

  function pick(x, y) {  // a click or a tap: the name of what is there
    const a = axes(), o = eye(a), h = canvas.clientHeight || 1, t = Math.tan(FOV / 2) * 2 / h;
    const u = (x - canvas.clientWidth / 2) * t, v = (h / 2 - y) * t;
    const d = [0, 1, 2].map(i => a.right[i] * u + a.up[i] * v - a.back[i]);
    let best = Infinity, who = -1;
    for (const {b, pos, idx} of batches) for (const [node, from, n] of b.spans) for (let i = from; i < from + n; i += 3) {
      const p = idx[i] * 3, q = idx[i + 1] * 3, r = idx[i + 2] * 3;
      const e1 = [pos[q] - pos[p], pos[q + 1] - pos[p + 1], pos[q + 2] - pos[p + 2]];
      const e2 = [pos[r] - pos[p], pos[r + 1] - pos[p + 1], pos[r + 2] - pos[p + 2]];
      const c = cross(d, e2), k = dot(e1, c);
      if (Math.abs(k) < 1e-14) continue;
      const s = [o[0] - pos[p], o[1] - pos[p + 1], o[2] - pos[p + 2]], f = dot(s, c) / k;
      if (f < 0 || f > 1) continue;
      const w = cross(s, e1), g = dot(d, w) / k;
      if (g < 0 || f + g > 1) continue;
      const far = dot(e2, w) / k;
      if (far > 0 && far < best) { best = far; who = node; }
    }
    label.textContent = who < 0 ? "" : info.names[who];
  }
  for (const b of document.querySelectorAll("button")) b.addEventListener("click", () => look(b.dataset.view));
  window.addEventListener("resize", () => still ? look(still) : draw());  // untouched: it still fills the window
  say.textContent = "";
  look("iso");
})().catch(e => { document.getElementById("say").textContent = "The model could not be shown: " + e.message; });
"""
