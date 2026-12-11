//! Which parts of which model edges a parallel view can see. Ported from SketchCraft `core/src/draft/hidden.rs`
//! (sampling, bisection, the `Cover` grid) and `core/src/draft/ir.rs` (`clip_line`), following the NumPy engine's
//! rules 0-6 (`postterra_sketchmapper/sheets/linework.py`) step for step:
//!
//! 0. non-finite triangles and edges dropped; the anchor taken off every corner, edge end and the clip origin before
//!    anything else, so all that follows is anchor-relative (cut far from the world origin, a wall's new corners
//!    would round off its plane and the nearly edge-on wall would hide its own foot);
//! 1. occluders: the triangles cut by the section plane, those whose projected box misses the frame dropped;
//! 2. each edge cut by the plane, projected, cut to the frame, dropped when shorter than `MIN_LEN` on the paper;
//! 3. samples every `SAMPLE_SPACING` mm (8 to 4000 of them);
//! 4. a sample is hidden when a ray from it towards the viewer meets an occluder (the BVH answers that);
//! 5. where the answer changes between two samples, the interval is bisected down to `RESOLUTION` on the paper
//!    (at most `BISECT_ROUNDS` rounds);
//! 6. spans between the changes, the ones shorter than `MIN_LEN` dropped, mapped back to the whole edge.
//!
//! View mm: x along `right`, y along `up` (y up, as the sheets code), (0, 0) at the anchor; `rect` is (x0, y0, x1, y1).

use super::bvh::{Bvh, Tri};
use super::{dot, finite, lerp, sub, V3};
use rayon::prelude::*;

/// How far apart edge samples are, in paper millimetres.
pub const SAMPLE_SPACING: f64 = 0.5;
/// How finely a visible/hidden change is located, in paper millimetres.
pub const RESOLUTION: f64 = 0.05;
/// A span or edge shorter than this on the paper isn't drawn.
pub const MIN_LEN: f64 = 0.02;
/// Most bisection rounds per change (rule 5).
pub const BISECT_ROUNDS: usize = 64;

/// Most cells in a `Cover` (about 2 MB), and the most it may have when the frame is long and thin.
const COVER_CELLS: usize = 250_000;
const COVER_CELLS_MAX: usize = 4 * COVER_CELLS;

/// A parallel projection: world point -> view mm, `((p - anchor) . right * k, (p - anchor) . up * k)`.
pub struct Proj {
    pub anchor: V3,
    pub right: V3,
    pub up: V3,
    /// the way the viewer looks (into the scene)
    pub look: V3,
    /// paper millimetres per metre
    pub k: f64,
}

impl Proj {
    /// View mm of a point given relative to the anchor.
    #[inline]
    fn xy_rel(&self, q: V3) -> [f64; 2] {
        [dot(q, self.right) * self.k, dot(q, self.up) * self.k]
    }

    #[inline]
    fn xy(&self, p: V3) -> [f64; 2] {
        self.xy_rel(sub(p, self.anchor))
    }

    /// Are `right`, `up`, `look` unit and square to each other? (The `Cover` relies on it.)
    fn orthonormal(&self) -> bool {
        let (r, u, l) = (self.right, self.up, self.look);
        let near = |x: f64, want: f64| (x - want).abs() < 1e-9;
        near(dot(r, r), 1.0)
            && near(dot(u, u), 1.0)
            && near(dot(l, l), 1.0)
            && near(dot(r, u), 0.0)
            && near(dot(r, l), 0.0)
            && near(dot(u, l), 0.0)
    }
}

pub struct View {
    pub proj: Proj,
    /// the frame in view mm: x0, y0, x1, y1
    pub rect: [f64; 4],
    /// only what's on the normal's side of the plane through the origin (a section): (origin, normal)
    pub clip: Option<(V3, V3)>,
    /// answer "hidden" from the `Cover` where it can (false: every sample casts its ray; the result is the same)
    pub cover: bool,
}

fn rect_hit(rect: &[f64; 4], lo: [f64; 2], hi: [f64; 2]) -> bool {
    hi[0] >= rect[0] && lo[0] <= rect[2] && hi[1] >= rect[1] && lo[1] <= rect[3]
}

/// The part `(t0, t1)` of the segment a->b inside the rectangle (x0, y0, x1, y1), if any (Liang-Barsky; SketchCraft
/// `ir.rs` `clip_line` with the rectangle given by its corners).
pub fn clip_line(a: [f64; 2], b: [f64; 2], r: &[f64; 4]) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [
        (-(b[0] - a[0]), a[0] - r[0]),
        (b[0] - a[0], r[2] - a[0]),
        (-(b[1] - a[1]), a[1] - r[1]),
        (b[1] - a[1], r[3] - a[1]),
    ] {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    (t0 < t1).then_some((t0, t1))
}

/// The part of a triangle on the normal's side of the plane through `o` (`n . (p - o) >= 0`): at most 4 corners.
fn clip_poly(tri: &[V3; 3], o: V3, n: V3) -> ([V3; 4], usize) {
    let mut out = [[0.0; 3]; 4];
    let mut len = 0;
    let mut push = |p: V3| {
        if len < 4 {
            out[len] = p;
            len += 1;
        }
    };
    for i in 0..3 {
        let (a, b) = (tri[i], tri[(i + 1) % 3]);
        let (da, db) = (dot(sub(a, o), n), dot(sub(b, o), n));
        if da >= 0.0 {
            push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            push(lerp(a, b, da / (da - db)));
        }
    }
    (out, len)
}

/// An edge that reaches the paper (rule 2): its plane-cut ends `s`, `e` (at `ta`, `tb` of the whole edge) and the
/// part `t0..t1` of s->e inside the frame, `len` mm long on the paper.
struct Item {
    index: usize,
    s: V3,
    e: V3,
    t0: f64,
    t1: f64,
    len: f64,
    ta: f64,
    tb: f64,
}

/// Where the view is certainly covered: a grid over the frame (view mm) holding, per cell, the depth behind which
/// a point is hidden for sure, from the big triangles that cover the whole cell. A sample that lands behind it is
/// hidden without casting its ray. Its margins (SketchCraft's, kept as they are) make it answer "hidden" only where
/// rule 4 would: the cell padded by `pad` mm lies inside the triangle (so the ray meets it well inside its edges),
/// and the sample is at least `1e-3 + tmin` behind the triangle's deepest point over the padded cell (so `t > tmin`).
struct Cover {
    /// the grid's corner in view mm, its cell size (mm) and size in cells
    x0: f64,
    y0: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    /// per cell: a point deeper than this (metres along `look`, from the anchor) is hidden; INFINITY: not known
    depth: Vec<f64>,
    /// how far a point may be from the anchor on any axis and still be judged here (so its ray is shorter than 2 x
    /// reach of rule 1)
    reach: f64,
    right: V3,
    up: V3,
    look: V3,
    k: f64,
}

impl Cover {
    fn new(tris: &[Tri], pr: &Proj, rect: &[f64; 4], tmin: f64, far: f64) -> Cover {
        let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
        if !(w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite()) {
            return Cover::none();
        }
        let cell = (w * h / COVER_CELLS as f64).sqrt().max(1.0);
        // in the paper: cells are judged as if a fiftieth of a millimetre larger all round, plus 4e-6 x far (SketchCraft's
        // margin for its f32 maths and tilted rays, kept); in depth: a millimetre of the model plus the ray's start gap
        let pad = 0.02 + 4e-6 * far * pr.k;
        let dpad = 1e-3 + tmin;
        let (x0, y0) = (rect[0] - cell, rect[1] - cell);
        let nx = ((w / cell).ceil() as usize).saturating_add(3);
        let ny = ((h / cell).ceil() as usize).saturating_add(3);
        if nx.saturating_mul(ny) > COVER_CELLS_MAX {
            return Cover::none();
        }
        let mut depth = vec![f64::INFINITY; nx * ny];
        for t in tris {
            let qs = [t.a, add(t.a, t.e1), add(t.a, t.e2)];
            let ps = qs.map(|q| pr.xy_rel(q));
            let ds = qs.map(|q| dot(q, pr.look));
            let area2 = (ps[1][0] - ps[0][0]) * (ps[2][1] - ps[0][1]) - (ps[2][0] - ps[0][0]) * (ps[1][1] - ps[0][1]);
            if !(area2.abs() >= cell * cell) {
                continue; // too small (or edge-on) to cover a cell
            }
            let lo = [ps[0][0].min(ps[1][0]).min(ps[2][0]), ps[0][1].min(ps[1][1]).min(ps[2][1])];
            let hi = [ps[0][0].max(ps[1][0]).max(ps[2][0]), ps[0][1].max(ps[1][1]).max(ps[2][1])];
            let i0 = ((lo[0] + pad - x0) / cell).ceil().max(0.0) as usize;
            let j0 = ((lo[1] + pad - y0) / cell).ceil().max(0.0) as usize;
            let i1 = (((hi[0] - pad - x0) / cell).floor().max(0.0) as usize).min(nx);
            let j1 = (((hi[1] - pad - y0) / cell).floor().max(0.0) as usize).min(ny);
            if i0 >= i1 || j0 >= j1 {
                continue;
            }
            // barycentric weights of a paper point (the depth is planar over the triangle)
            let bary = |x: f64, y: f64| -> [f64; 3] {
                let w1 = ((x - ps[0][0]) * (ps[2][1] - ps[0][1]) - (ps[2][0] - ps[0][0]) * (y - ps[0][1])) / area2;
                let w2 = ((ps[1][0] - ps[0][0]) * (y - ps[0][1]) - (x - ps[0][0]) * (ps[1][1] - ps[0][1])) / area2;
                [1.0 - w1 - w2, w1, w2]
            };
            for j in j0..j1 {
                for i in i0..i1 {
                    let (cx0, cy0) = (x0 + i as f64 * cell - pad, y0 + j as f64 * cell - pad);
                    let (cx1, cy1) = (cx0 + cell + 2.0 * pad, cy0 + cell + 2.0 * pad);
                    let mut deepest = f64::MIN;
                    let mut inside = true;
                    for (x, y) in [(cx0, cy0), (cx1, cy0), (cx0, cy1), (cx1, cy1)] {
                        let w = bary(x, y);
                        if w.iter().any(|w| !(*w >= 0.0)) {
                            inside = false;
                            break;
                        }
                        deepest = deepest.max(w[0] * ds[0] + w[1] * ds[1] + w[2] * ds[2]);
                    }
                    if inside {
                        let c = j * nx + i;
                        depth[c] = depth[c].min(deepest + dpad);
                    }
                }
            }
        }
        Cover { x0, y0, cell, nx, ny, depth, reach: far, right: pr.right, up: pr.up, look: pr.look, k: pr.k }
    }

    /// A cover that knows nothing (every sample casts its ray).
    fn none() -> Cover {
        Cover {
            x0: 0.0,
            y0: 0.0,
            cell: 1.0,
            nx: 0,
            ny: 0,
            depth: Vec::new(),
            reach: 0.0,
            right: [0.0; 3],
            up: [0.0; 3],
            look: [0.0; 3],
            k: 0.0,
        }
    }

    /// Is the point `q` (relative to the anchor) certainly hidden?
    #[inline]
    fn hides(&self, q: V3) -> bool {
        if self.nx == 0 || q.iter().any(|c| !(c.abs() <= self.reach)) {
            return false;
        }
        let fx = (dot(q, self.right) * self.k - self.x0) / self.cell;
        let fy = (dot(q, self.up) * self.k - self.y0) / self.cell;
        if !(fx >= 0.0 && fy >= 0.0) {
            return false;
        }
        let (i, j) = (fx as usize, fy as usize);
        i < self.nx && j < self.ny && dot(q, self.look) > self.depth[j * self.nx + i]
    }
}

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

struct Occluder<'p> {
    bvh: Bvh,
    cover: Cover,
    proj: &'p Proj,
    /// the ray direction, `-look`
    d: V3,
    tmin: f64,
    tmax: f64,
}

impl Occluder<'_> {
    /// Rule 4: can the viewer see the world point `p`?
    #[inline]
    fn visible(&self, p: V3) -> bool {
        let q = sub(p, self.proj.anchor);
        if self.cover.hides(q) {
            return false;
        }
        !self.bvh.blocked(q, self.d, self.tmin, self.tmax)
    }

    /// Rules 3, 5 and 6 for one edge: its spans as rows `[edge index, g0, g1, visible]`.
    fn edge(&self, it: &Item) -> Vec<[f64; 4]> {
        let (s, e) = (lerp(it.s, it.e, it.t0), lerp(it.s, it.e, it.t1));
        let n = ((it.len / SAMPLE_SPACING).ceil() as usize).clamp(8, 4000);
        let at = |u: f64| lerp(s, e, u);
        let vis: Vec<bool> = (0..=n).map(|i| self.visible(at(i as f64 / n as f64))).collect();
        let mut cuts = vec![(0.0f64, vis[0])];
        for i in 0..n {
            if vis[i] != vis[i + 1] {
                let (mut lo, mut hi) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
                // at most BISECT_ROUNDS rounds: past about 4.5e14 mm the interval stops shrinking in f64
                let mut rounds = 0;
                while (hi - lo) * it.len > RESOLUTION && rounds < BISECT_ROUNDS {
                    rounds += 1;
                    let mid = (lo + hi) / 2.0;
                    if self.visible(at(mid)) == vis[i] {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                cuts.push(((lo + hi) / 2.0, vis[i + 1]));
            }
        }
        let mut out = Vec::with_capacity(cuts.len());
        for (j, &(u0, v)) in cuts.iter().enumerate() {
            let u1 = cuts.get(j + 1).map_or(1.0, |c| c.0);
            if (u1 - u0) * it.len < MIN_LEN {
                continue;
            }
            let (h0, h1) = (it.t0 + (it.t1 - it.t0) * u0, it.t0 + (it.t1 - it.t0) * u1);
            let (g0, g1) = (it.ta + (it.tb - it.ta) * h0, it.ta + (it.tb - it.ta) * h1);
            out.push([it.index as f64, g0, g1, if v { 1.0 } else { 0.0 }]);
        }
        out
    }
}

impl View {
    /// Rule 1: the occluding triangles relative to the anchor (edge-on ones left out: rule 4 never hides behind
    /// them), and `far` (at least 1: the largest coordinate of any occluder corner, edge-on ones included).
    fn occluders(&self, rows: &[[f64; 9]]) -> (Vec<Tri>, f64) {
        let pr = &self.proj;
        let d = [-pr.look[0], -pr.look[1], -pr.look[2]];
        let mut tris = Vec::new();
        let mut far = 1.0f64;
        for r in rows {
            let t = [[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]];
            if !t.iter().all(|p| finite(*p)) {
                continue; // a broken triangle hides nothing
            }
            let (poly, m) = match self.clip {
                None => ([t[0], t[1], t[2], [0.0; 3]], 3),
                Some((o, n)) => clip_poly(&t, o, n),
            };
            for kk in 1..m.saturating_sub(1) {
                let c = [poly[0], poly[kk], poly[kk + 1]];
                let q = c.map(|p| pr.xy(p));
                let lo = [q[0][0].min(q[1][0]).min(q[2][0]), q[0][1].min(q[1][1]).min(q[2][1])];
                let hi = [q[0][0].max(q[1][0]).max(q[2][0]), q[0][1].max(q[1][1]).max(q[2][1])];
                if !rect_hit(&self.rect, lo, hi) {
                    continue;
                }
                for p in c {
                    for x in sub(p, pr.anchor) {
                        far = far.max(x.abs());
                    }
                }
                // A = a - anchor, E1 = b - a, E2 = c - a (the corners are anchor-relative already: rule 0)
                if let Some(tri) = Tri::new(sub(c[0], pr.anchor), sub(c[1], c[0]), sub(c[2], c[0]), d) {
                    tris.push(tri);
                }
            }
        }
        (tris, far)
    }

    /// Rule 2: the edges that reach the paper.
    fn items(&self, rows: &[[f64; 6]]) -> Vec<Item> {
        let pr = &self.proj;
        let mut items = Vec::new();
        for (index, r) in rows.iter().enumerate() {
            let (a, b) = ([r[0], r[1], r[2]], [r[3], r[4], r[5]]);
            if !finite(a) || !finite(b) {
                continue;
            }
            let (mut ta, mut tb) = (0.0f64, 1.0f64);
            if let Some((o, n)) = self.clip {
                let (da, db) = (dot(sub(a, o), n), dot(sub(b, o), n));
                if da < 0.0 && db < 0.0 {
                    continue;
                }
                if da < 0.0 {
                    ta = da / (da - db);
                } else if db < 0.0 {
                    tb = da / (da - db);
                }
            }
            let (s, e) = (lerp(a, b, ta), lerp(a, b, tb));
            let (pa, pb) = (pr.xy(s), pr.xy(e));
            let Some((t0, t1)) = clip_line(pa, pb, &self.rect) else { continue };
            let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]) * (t1 - t0);
            if !(len >= MIN_LEN) {
                continue;
            }
            items.push(Item { index, s, e, t0, t1, len, ta, tb });
        }
        items
    }

    /// All spans, rows `[edge index, g0, g1, visible 1.0 | 0.0]` sorted by edge then `g0`; edges in parallel.
    pub fn spans(&self, tris: &[[f64; 9]], edges: &[[f64; 6]]) -> Vec<[f64; 4]> {
        // rule 0: the anchor off every corner, end and the clip origin first; below, the anchor is the origin
        let an = self.proj.anchor;
        let tris: Vec<[f64; 9]> = tris.iter().map(|r| std::array::from_fn(|i| r[i] - an[i % 3])).collect();
        let edges: Vec<[f64; 6]> = edges.iter().map(|r| std::array::from_fn(|i| r[i] - an[i % 3])).collect();
        let pr = &self.proj;
        let rel = View {
            proj: Proj { anchor: [0.0; 3], right: pr.right, up: pr.up, look: pr.look, k: pr.k },
            rect: self.rect,
            clip: self.clip.map(|(o, n)| (sub(o, an), n)),
            cover: self.cover,
        };
        rel.spans_rel(&tris, &edges)
    }

    /// Rules 1-6 for anchor-relative input (the view's anchor at the origin).
    fn spans_rel(&self, tris: &[[f64; 9]], edges: &[[f64; 6]]) -> Vec<[f64; 4]> {
        let items = self.items(edges);
        if items.is_empty() {
            return Vec::new();
        }
        let pr = &self.proj;
        let (tris, far) = self.occluders(tris);
        // how far a ray must go to leave what's in the frame, and how close to its start it ignores
        let reach = far * 4.0 + 10.0;
        let tmin = (reach * 2e-6).max(1e-4);
        let cover = if self.cover && pr.orthonormal() {
            Cover::new(&tris, pr, &self.rect, tmin, far)
        } else {
            Cover::none()
        };
        let occ = Occluder {
            bvh: Bvh::build(tris),
            cover,
            proj: pr,
            d: [-pr.look[0], -pr.look[1], -pr.look[2]],
            tmin,
            tmax: reach * 2.0,
        };
        let parts: Vec<Vec<[f64; 4]>> = items.par_iter().map(|it| occ.edge(it)).collect();
        parts.into_iter().flatten().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_line_keeps_the_part_inside() {
        let r = [0.0, 0.0, 10.0, 10.0];
        let (t0, t1) = clip_line([-5.0, 5.0], [15.0, 5.0], &r).unwrap();
        assert!((t0 - 0.25).abs() < 1e-12 && (t1 - 0.75).abs() < 1e-12);
        assert!(clip_line([-5.0, 11.0], [15.0, 11.0], &r).is_none());
        assert_eq!(clip_line([1.0, 1.0], [2.0, 2.0], &r), Some((0.0, 1.0)));
    }

    #[test]
    fn a_wall_hides_the_edge_behind_it_where_it_covers_it() {
        // a wall x 0..10, z 0..6 at y = 0, seen from the front (look +y); an edge at y = 5, z = 3, x -5..5
        let tris = vec![
            [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 0.0, 6.0],
            [0.0, 0.0, 0.0, 10.0, 0.0, 6.0, 0.0, 0.0, 6.0],
        ];
        let edges = vec![[-5.0, 5.0, 3.0, 5.0, 5.0, 3.0]];
        for cover in [true, false] {
            let view = View {
                proj: Proj { anchor: [5.0, 3.0, 3.0], right: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], look: [0.0, 1.0, 0.0], k: 10.0 },
                rect: [-200.0, -200.0, 200.0, 200.0],
                clip: None,
                cover,
            };
            let rows = view.spans(&tris, &edges);
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0][3], 1.0);
            assert_eq!(rows[1][3], 0.0);
            // the change at x = 0, half way along the edge, within RESOLUTION on the paper
            assert!(((rows[0][2] - 0.5) * 100.0).abs() <= RESOLUTION);
            assert_eq!(rows[1][2], 1.0);
        }
    }
}
