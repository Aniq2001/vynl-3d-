//! The occluding triangles in a bounding-volume hierarchy (binned SAH), asked one question per point: does anything
//! hide it? Ported from SketchCraft `core/src/pt.rs` (`Bvh`), in f64, with the triangle test of the NumPy engine's
//! rule 4 word for word. The boxes are only a shortcut: each is grown so that every hit rule 4 accepts (grazing ones
//! included) lies inside it, and the ray is never tilted, so the answer is the same as testing every triangle.

use super::{cross, dot, length, sub, V3};

/// Barycentric slack: a point this far past a triangle's edge (in its own coordinates) still counts as behind it.
pub const BARY_TOL: f64 = 1e-5;
/// A triangle seen this close to edge-on hides nothing.
pub const DET_MIN: f64 = 1e-12;

/// Tree depth at which a node is left as a leaf, so a walk never needs more than `STACK` entries.
const MAX_DEPTH: usize = 60;
const STACK: usize = 64;
/// Most triangles in a leaf (as SketchCraft), and how many bins the SAH tries.
const LEAF: usize = 4;
const BINS: usize = 12;

/// An occluder, relative to the view's anchor: corner `a`, sides `e1`, `e2`, and for the view's ray direction `d`
/// the values rule 4 needs per triangle (`p = d x e2`, `det = e1 . p`).
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub a: V3,
    pub e1: V3,
    pub e2: V3,
    p: V3,
    det: f64,
}

impl Tri {
    /// The triangle for rays along `d`; None when it is edge-on (`|det| < DET_MIN`: rule 4 never hides behind it).
    pub fn new(a: V3, e1: V3, e2: V3, d: V3) -> Option<Tri> {
        let p = cross(d, e2);
        let det = dot(e1, p);
        if !(det.abs() >= DET_MIN) {
            return None;
        }
        Some(Tri { a, e1, e2, p, det })
    }

    /// Rule 4 for one triangle: does the ray from `q` (relative to the anchor) along `d` meet it at `tmin < t < tmax`?
    #[inline]
    pub fn hides(&self, q: V3, d: V3, tmin: f64, tmax: f64) -> bool {
        let s = sub(q, self.a);
        let u = dot(s, self.p) / self.det;
        if !(u >= -BARY_TOL && u <= 1.0 + BARY_TOL) {
            return false;
        }
        let qq = cross(s, self.e1);
        let v = dot(d, qq) / self.det;
        if !(v >= -BARY_TOL) || !(u + v <= 1.0 + BARY_TOL) {
            return false;
        }
        let t = dot(self.e2, qq) / self.det;
        t > tmin && t < tmax
    }

    /// The triangle's box, grown so that every point rule 4 counts as on it lies inside. A point it accepts has
    /// barycentric weights of at least `-BARY_TOL`, which puts it at most `2 * BARY_TOL * longest side` past the
    /// corners on any axis; the box gets `1e-4 + 3e-5 * longest side` (rounding to spare).
    fn bounds(&self) -> Aabb {
        let (b, c) = (add(self.a, self.e1), add(self.a, self.e2));
        let longest = length(self.e1)
            .max(length(self.e2))
            .max(length(sub(self.e2, self.e1)));
        let pad = 1e-4 + 3e-5 * longest;
        let mut bx = Aabb::empty();
        for p in [self.a, b, c] {
            bx.grow(p);
        }
        for i in 0..3 {
            bx.lo[i] -= pad;
            bx.hi[i] += pad;
        }
        bx
    }
}

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[derive(Clone, Copy, Debug)]
struct Aabb {
    lo: V3,
    hi: V3,
}

impl Aabb {
    fn empty() -> Aabb {
        Aabb { lo: [f64::MAX; 3], hi: [f64::MIN; 3] }
    }

    fn grow(&mut self, p: V3) {
        for i in 0..3 {
            self.lo[i] = self.lo[i].min(p[i]);
            self.hi[i] = self.hi[i].max(p[i]);
        }
    }

    fn join(&mut self, b: &Aabb) {
        for i in 0..3 {
            self.lo[i] = self.lo[i].min(b.lo[i]);
            self.hi[i] = self.hi[i].max(b.hi[i]);
        }
    }

    fn area(&self) -> f64 {
        let d: V3 = std::array::from_fn(|i| (self.hi[i] - self.lo[i]).max(0.0));
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }

    /// Entry distance of the ray `o + t d`, `0 <= t <= tmax`, if it meets the box. The ray is never tilted: on an
    /// axis where `d` is zero (`inv` not finite) the box is missed when `o` lies outside its slab, and that axis sets
    /// no limit otherwise.
    #[inline]
    fn hit(&self, o: V3, inv: V3, tmax: f64) -> Option<f64> {
        let (mut tn, mut tf) = (0.0f64, tmax);
        for i in 0..3 {
            if inv[i].is_finite() {
                let t0 = (self.lo[i] - o[i]) * inv[i];
                let t1 = (self.hi[i] - o[i]) * inv[i];
                let (near, far) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                tn = tn.max(near);
                tf = tf.min(far);
            } else if o[i] < self.lo[i] || o[i] > self.hi[i] {
                return None;
            }
        }
        (tn <= tf).then_some(tn)
    }
}

struct Node {
    b: Aabb,
    /// leaf: first triangle and count; inner: left child index (right = left + 1), count 0
    start: u32,
    count: u32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<Tri>,
}

impl Bvh {
    pub fn build(mut tris: Vec<Tri>) -> Bvh {
        let n = tris.len();
        if n == 0 {
            return Bvh { nodes: Vec::new(), tris };
        }
        let mut boxes: Vec<Aabb> = tris.iter().map(Tri::bounds).collect();
        let mut cent: Vec<V3> = boxes
            .iter()
            .map(|b| [(b.lo[0] + b.hi[0]) * 0.5, (b.lo[1] + b.hi[1]) * 0.5, (b.lo[2] + b.hi[2]) * 0.5])
            .collect();
        let mut nodes = vec![Node { b: Aabb::empty(), start: 0, count: n as u32 }];
        let mut stack = vec![(0usize, 0usize)];
        while let Some((ni, depth)) = stack.pop() {
            let (s, c) = (nodes[ni].start as usize, nodes[ni].count as usize);
            let mut b = Aabb::empty();
            let mut cb = Aabb::empty();
            for i in s..s + c {
                b.join(&boxes[i]);
                cb.grow(cent[i]);
            }
            nodes[ni].b = b;
            if c <= LEAF || depth >= MAX_DEPTH {
                continue;
            }
            // binned SAH on the widest centroid axis
            let ext = sub(cb.hi, cb.lo);
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            if !(ext[axis] >= 1e-9) {
                continue;
            }
            let (lo, size) = (cb.lo[axis], ext[axis]);
            let bin = |p: &V3| (((p[axis] - lo) / size * BINS as f64) as usize).min(BINS - 1);
            let mut bb = [Aabb::empty(); BINS];
            let mut bc = [0usize; BINS];
            for i in s..s + c {
                let k = bin(&cent[i]);
                bb[k].join(&boxes[i]);
                bc[k] += 1;
            }
            let (mut best, mut best_cost) = (0usize, f64::MAX);
            for split in 1..BINS {
                let (mut l, mut r) = (Aabb::empty(), Aabb::empty());
                let (mut lc, mut rc) = (0usize, 0usize);
                for k in 0..split {
                    if bc[k] > 0 {
                        l.join(&bb[k]);
                        lc += bc[k];
                    }
                }
                for k in split..BINS {
                    if bc[k] > 0 {
                        r.join(&bb[k]);
                        rc += bc[k];
                    }
                }
                if lc == 0 || rc == 0 {
                    continue;
                }
                let cost = l.area() * lc as f64 + r.area() * rc as f64;
                if cost < best_cost {
                    best_cost = cost;
                    best = split;
                }
            }
            if best == 0 || best_cost >= b.area() * c as f64 {
                continue; // splitting doesn't pay: leaf
            }
            // partition in place
            let (mut i, mut j) = (s, s + c);
            while i < j {
                if bin(&cent[i]) < best {
                    i += 1;
                } else {
                    j -= 1;
                    tris.swap(i, j);
                    boxes.swap(i, j);
                    cent.swap(i, j);
                }
            }
            let left = nodes.len();
            nodes.push(Node { b: Aabb::empty(), start: s as u32, count: (i - s) as u32 });
            nodes.push(Node { b: Aabb::empty(), start: i as u32, count: (s + c - i) as u32 });
            nodes[ni].start = left as u32;
            nodes[ni].count = 0;
            stack.push((left, depth + 1));
            stack.push((left + 1, depth + 1));
        }
        Bvh { nodes, tris }
    }

    /// Is anything along the ray from `q` in direction `d` at `tmin < t < tmax` (rule 4)? Stops at the first found.
    pub fn blocked(&self, q: V3, d: V3, tmin: f64, tmax: f64) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        if self.nodes[0].b.hit(q, inv, tmax).is_none() {
            return false;
        }
        // every node on the stack has had its box hit; a walk holds at most depth + 1 <= MAX_DEPTH + 1 entries
        let mut stack = [0u32; STACK];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.count > 0 {
                let s = node.start as usize;
                for t in &self.tris[s..s + node.count as usize] {
                    if t.hides(q, d, tmin, tmax) {
                        return true;
                    }
                }
            } else {
                let (l, r) = (node.start, node.start + 1);
                let dl = self.nodes[l as usize].b.hit(q, inv, tmax);
                let dr = self.nodes[r as usize].b.hit(q, inv, tmax);
                // nearer child last, so it's popped first
                match (dl, dr) {
                    (Some(a), Some(b)) => {
                        let (first, second) = if a < b { (r, l) } else { (l, r) };
                        stack[sp] = first;
                        stack[sp + 1] = second;
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = l;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = r;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn bvh_answers_like_testing_every_triangle() {
        let mut r = Lcg(7);
        for d in [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0], [0.48, 0.6, 0.64]] {
            let mut tris = Vec::new();
            for _ in 0..500 {
                let a = [r.f() * 20.0 - 10.0, r.f() * 20.0 - 10.0, r.f() * 20.0 - 10.0];
                let e1 = [r.f() * 4.0 - 2.0, r.f() * 4.0 - 2.0, r.f() * 4.0 - 2.0];
                // half of them axis-aligned, as walls and floors are
                let e2 = if r.f() < 0.5 { [0.0, 0.0, r.f() * 3.0 + 0.1] } else { [r.f() * 4.0 - 2.0, r.f() * 4.0 - 2.0, r.f() * 4.0 - 2.0] };
                if let Some(t) = Tri::new(a, e1, e2, d) {
                    tris.push(t);
                }
            }
            let all = tris.clone();
            let bvh = Bvh::build(tris);
            for _ in 0..4000 {
                let q = [r.f() * 24.0 - 12.0, r.f() * 24.0 - 12.0, r.f() * 24.0 - 12.0];
                let brute = all.iter().any(|t| t.hides(q, d, 1e-4, 100.0));
                assert_eq!(bvh.blocked(q, d, 1e-4, 100.0), brute);
            }
        }
    }

    #[test]
    fn grazing_hits_on_an_axis_ray_are_kept() {
        // a unit square at y = 1 seen along +y; points exactly on its border, and just past it within the tolerance
        let d = [0.0, 1.0, 0.0];
        let tris = vec![
            Tri::new([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], d).unwrap(),
            Tri::new([0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0], d).unwrap(),
        ];
        let bvh = Bvh::build(tris);
        assert!(bvh.blocked([0.0, 0.0, 0.0], d, 1e-4, 10.0));
        assert!(bvh.blocked([1.0, 0.0, 1.0], d, 1e-4, 10.0));
        assert!(bvh.blocked([1.0 + 5e-6, 0.0, 0.5], d, 1e-4, 10.0));
        assert!(!bvh.blocked([1.0 + 1e-3, 0.0, 0.5], d, 1e-4, 10.0));
        assert!(!bvh.blocked([0.5, 2.0, 0.5], d, 1e-4, 10.0));
    }
}
