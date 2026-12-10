//! Solid Tools engine: union, subtract and intersect of two closed triangle meshes (the classic BSP-tree polygon
//! method, our own code). `postterra_sketchmapper/csg.py` is its Python twin: the same steps, in the same order,
//! with the same tolerances, so the two give the same shapes. The trees are walked with explicit stacks, so a big
//! model can't run out of call depth.

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

const EPS: f64 = 1e-6; // how far off a plane still counts as on it
const WELD: f64 = 1e-7; // output corners closer than this are one corner

type Vtx = [f64; 5]; // x, y, z, u, v
type Plane = [f64; 4]; // nx, ny, nz, w

#[derive(Clone)]
struct Poly {
    verts: Vec<Vtx>,
    plane: Plane,
    tag: i64,
}

fn plane_of(v: &[Vtx]) -> Option<Plane> {
    let (ax, ay, az) = (v[0][0], v[0][1], v[0][2]);
    let (ux, uy, uz) = (v[1][0] - ax, v[1][1] - ay, v[1][2] - az);
    let (vx, vy, vz) = (v[2][0] - ax, v[2][1] - ay, v[2][2] - az);
    let (nx, ny, nz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    let length = (nx * nx + ny * ny + nz * nz).sqrt();
    if length < 1e-15 {
        return None;
    }
    let (nx, ny, nz) = (nx / length, ny / length, nz / length);
    Some([nx, ny, nz, nx * ax + ny * ay + nz * az])
}

/// Where edge vi-vj crosses the plane, worked out from the edge's lower end so both faces of an edge agree.
fn cut(vi: &Vtx, vj: &Vtx, p: &Plane) -> Vtx {
    let (a, b) = if [vi[0], vi[1], vi[2]] <= [vj[0], vj[1], vj[2]] {
        (vi, vj)
    } else {
        (vj, vi)
    };
    let ta = p[0] * a[0] + p[1] * a[1] + p[2] * a[2] - p[3];
    let tb = p[0] * b[0] + p[1] * b[1] + p[2] * b[2] - p[3];
    let t = ta / (ta - tb);
    let mut out = [0.0; 5];
    for k in 0..5 {
        out[k] = a[k] + (b[k] - a[k]) * t;
    }
    out
}

/// What a polygon is to a plane: on it (facing the same way or not), in front, behind, or cut in two.
enum Split {
    CoFront(Poly),
    CoBack(Poly),
    Front(Poly),
    Back(Poly),
    Both(Option<Poly>, Option<Poly>),
}

fn split(p: &Plane, poly: Poly) -> Split {
    let n = poly.verts.len();
    let mut types = Vec::with_capacity(n);
    let mut ptype = 0u8;
    for v in &poly.verts {
        let t = p[0] * v[0] + p[1] * v[1] + p[2] * v[2] - p[3];
        let ty = if t < -EPS {
            2u8
        } else if t > EPS {
            1u8
        } else {
            0u8
        };
        ptype |= ty;
        types.push(ty);
    }
    match ptype {
        0 => {
            let pn = poly.plane;
            if p[0] * pn[0] + p[1] * pn[1] + p[2] * pn[2] > 0.0 {
                Split::CoFront(poly)
            } else {
                Split::CoBack(poly)
            }
        }
        1 => Split::Front(poly),
        2 => Split::Back(poly),
        _ => {
            let (mut fv, mut bv) = (Vec::new(), Vec::new());
            for i in 0..n {
                let j = (i + 1) % n;
                let (ti, tj) = (types[i], types[j]);
                let vi = poly.verts[i];
                if ti != 2 {
                    fv.push(vi);
                }
                if ti != 1 {
                    bv.push(vi);
                }
                if (ti | tj) == 3 {
                    let v = cut(&vi, &poly.verts[j], p);
                    fv.push(v);
                    bv.push(v);
                }
            }
            let f = if fv.len() >= 3 {
                Some(Poly {
                    verts: fv,
                    plane: poly.plane,
                    tag: poly.tag,
                })
            } else {
                None
            };
            let b = if bv.len() >= 3 {
                Some(Poly {
                    verts: bv,
                    plane: poly.plane,
                    tag: poly.tag,
                })
            } else {
                None
            };
            Split::Both(f, b)
        }
    }
}

fn flip(mut poly: Poly) -> Poly {
    poly.verts.reverse();
    poly.plane = [
        -poly.plane[0],
        -poly.plane[1],
        -poly.plane[2],
        -poly.plane[3],
    ];
    poly
}

#[derive(Default)]
struct Node {
    plane: Option<Plane>,
    front: Option<usize>,
    back: Option<usize>,
    polys: Vec<Poly>,
}

struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn new(polys: Vec<Poly>) -> Tree {
        let mut t = Tree {
            nodes: vec![Node::default()],
        };
        if !polys.is_empty() {
            t.build(polys);
        }
        t
    }

    /// The nodes in the twin's order (a stack: the node, then its back side before its front side).
    fn order(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let mut todo = vec![0usize];
        while let Some(n) = todo.pop() {
            out.push(n);
            if let Some(f) = self.nodes[n].front {
                todo.push(f);
            }
            if let Some(b) = self.nodes[n].back {
                todo.push(b);
            }
        }
        out
    }

    fn child(&mut self, n: usize, front: bool) -> usize {
        let have = if front {
            self.nodes[n].front
        } else {
            self.nodes[n].back
        };
        if let Some(c) = have {
            return c;
        }
        self.nodes.push(Node::default());
        let c = self.nodes.len() - 1;
        if front {
            self.nodes[n].front = Some(c);
        } else {
            self.nodes[n].back = Some(c);
        }
        c
    }

    fn build(&mut self, polys: Vec<Poly>) {
        let mut todo = vec![(0usize, polys)];
        while let Some((n, polys)) = todo.pop() {
            if polys.is_empty() {
                continue;
            }
            if self.nodes[n].plane.is_none() {
                self.nodes[n].plane = Some(polys[0].plane);
            }
            let plane = self.nodes[n].plane.unwrap();
            let (mut front, mut back) = (Vec::new(), Vec::new());
            for p in polys {
                match split(&plane, p) {
                    Split::CoFront(q) | Split::CoBack(q) => self.nodes[n].polys.push(q),
                    Split::Front(q) => front.push(q),
                    Split::Back(q) => back.push(q),
                    Split::Both(f, b) => {
                        if let Some(f) = f {
                            front.push(f);
                        }
                        if let Some(b) = b {
                            back.push(b);
                        }
                    }
                }
            }
            if !front.is_empty() {
                let c = self.child(n, true);
                todo.push((c, front));
            }
            if !back.is_empty() {
                let c = self.child(n, false);
                todo.push((c, back));
            }
        }
    }

    fn invert(&mut self) {
        for n in self.order() {
            let node = &mut self.nodes[n];
            let polys = std::mem::take(&mut node.polys);
            node.polys = polys.into_iter().map(flip).collect();
            if let Some(p) = node.plane {
                node.plane = Some([-p[0], -p[1], -p[2], -p[3]]);
            }
            std::mem::swap(&mut node.front, &mut node.back);
        }
    }

    /// The parts of *polys* outside the solid this tree holds.
    fn clip_polygons(&self, polys: Vec<Poly>) -> Vec<Poly> {
        let mut out = Vec::new();
        let mut todo = vec![(0usize, polys)];
        while let Some((n, polys)) = todo.pop() {
            let node = &self.nodes[n];
            let plane = match node.plane {
                None => {
                    out.extend(polys);
                    continue;
                }
                Some(p) => p,
            };
            let (mut front, mut back) = (Vec::new(), Vec::new());
            for p in polys {
                match split(&plane, p) {
                    Split::CoFront(q) | Split::Front(q) => front.push(q),
                    Split::CoBack(q) | Split::Back(q) => back.push(q),
                    Split::Both(f, b) => {
                        if let Some(f) = f {
                            front.push(f);
                        }
                        if let Some(b) = b {
                            back.push(b);
                        }
                    }
                }
            }
            match node.front {
                Some(f) => todo.push((f, front)),
                None => out.extend(front),
            }
            if let Some(b) = node.back {
                todo.push((b, back));
            }
        }
        out
    }

    fn clip_to(&mut self, other: &Tree) {
        for n in self.order() {
            let polys = std::mem::take(&mut self.nodes[n].polys);
            self.nodes[n].polys = other.clip_polygons(polys);
        }
    }

    fn all_polygons(&self) -> Vec<Poly> {
        let mut out = Vec::new();
        for n in self.order() {
            out.extend(self.nodes[n].polys.iter().cloned());
        }
        out
    }
}

fn bsp(op: &str, pa: Vec<Poly>, pb: Vec<Poly>) -> Vec<Poly> {
    let (mut a, mut b) = (Tree::new(pa), Tree::new(pb));
    match op {
        "union" => {
            a.clip_to(&b);
            b.clip_to(&a);
            b.invert();
            b.clip_to(&a);
            b.invert();
            a.build(b.all_polygons());
            a.all_polygons()
        }
        "subtract" => {
            a.invert();
            a.clip_to(&b);
            b.clip_to(&a);
            b.invert();
            b.clip_to(&a);
            b.invert();
            a.build(b.all_polygons());
            a.invert();
            a.all_polygons()
        }
        _ => {
            a.invert();
            b.clip_to(&a);
            b.invert();
            a.clip_to(&b);
            b.clip_to(&a);
            a.build(b.all_polygons());
            a.invert();
            a.all_polygons()
        }
    }
}

struct Mesh {
    v: Vec<Vtx>,
    f: Vec<[usize; 3]>,
    tag: Vec<i64>,
}

fn bounds(m: &Mesh) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &m.v {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    (lo, hi)
}

/// Which triangles reach into the box lo..hi (grown by EPS).
fn near_box(m: &Mesh, lo: &[f64; 3], hi: &[f64; 3]) -> Vec<bool> {
    m.f.iter()
        .map(|t| {
            (0..3).all(|k| {
                let tmax = m.v[t[0]][k].max(m.v[t[1]][k]).max(m.v[t[2]][k]);
                let tmin = m.v[t[0]][k].min(m.v[t[1]][k]).min(m.v[t[2]][k]);
                tmax >= lo[k] - EPS && tmin <= hi[k] + EPS
            })
        })
        .collect()
}

fn polygons(m: &Mesh, keep: &[bool]) -> Vec<Poly> {
    let mut out = Vec::new();
    for (i, t) in m.f.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        let verts = vec![m.v[t[0]], m.v[t[1]], m.v[t[2]]];
        if let Some(plane) = plane_of(&verts) {
            out.push(Poly {
                verts,
                plane,
                tag: m.tag[i],
            });
        }
    }
    out
}

fn skipped(m: &Mesh, keep: &[bool]) -> Vec<(Vec<Vtx>, i64)> {
    m.f.iter()
        .enumerate()
        .filter(|(i, _)| !keep[*i])
        .map(|(i, t)| (vec![m.v[t[0]], m.v[t[1]], m.v[t[2]]], m.tag[i]))
        .collect()
}

#[inline]
fn sub3(a: &Vtx, b: &Vtx) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

struct Welder {
    index: HashMap<[i64; 5], usize>,
    v: Vec<Vtx>,
}

impl Welder {
    fn id(&mut self, p: &Vtx) -> usize {
        let mut key = [0i64; 5];
        for k in 0..5 {
            key[k] = (p[k] / WELD).round_ties_even() as i64;
        }
        if let Some(&i) = self.index.get(&key) {
            return i;
        }
        self.v.push(*p);
        self.index.insert(key, self.v.len() - 1);
        self.v.len() - 1
    }
}

/// Where a corner of one face sits on the side of the next face, put the corner into that side too.
fn mend_t_junctions(loops: Vec<(Vec<usize>, i64)>, v: &[Vtx]) -> Vec<(Vec<usize>, i64)> {
    let mut sides: HashMap<(usize, usize), usize> = HashMap::new();
    for (n, (ids, _)) in loops.iter().enumerate() {
        for k in 0..ids.len() {
            sides.insert((ids[k], ids[(k + 1) % ids.len()]), n);
        }
    }
    let lonely: Vec<(usize, usize)> = sides
        .keys()
        .filter(|(i, j)| !sides.contains_key(&(*j, *i)))
        .cloned()
        .collect();
    if lonely.is_empty() {
        return loops;
    }
    let mut cand: Vec<usize> = lonely.iter().flat_map(|&(i, j)| [i, j]).collect();
    cand.sort_unstable();
    cand.dedup();
    let mut extra: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for &(i, j) in &lonely {
        let (a, b) = (&v[i], &v[j]);
        let ab = sub3(b, a);
        let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        if l2 < 1e-24 {
            continue;
        }
        let mut on: Vec<(f64, usize)> = Vec::new();
        for &c in &cand {
            if c == i || c == j {
                continue;
            }
            let pa = sub3(&v[c], a);
            let t = (pa[0] * ab[0] + pa[1] * ab[1] + pa[2] * ab[2]) / l2;
            let d = norm([pa[0] - t * ab[0], pa[1] - t * ab[1], pa[2] - t * ab[2]]);
            if t > 1e-9 && t < 1.0 - 1e-9 && d < EPS {
                on.push((t, c));
            }
        }
        if !on.is_empty() {
            on.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            extra.insert((i, j), on.into_iter().map(|(_, c)| c).collect());
        }
    }
    if extra.is_empty() {
        return loops;
    }
    loops
        .into_iter()
        .map(|(ids, tag)| {
            let n = ids.len();
            let mut new = Vec::with_capacity(n);
            for k in 0..n {
                let (i, j) = (ids[k], ids[(k + 1) % n]);
                new.push(i);
                if let Some(more) = extra.get(&(i, j)) {
                    new.extend(more.iter().cloned());
                }
            }
            (new, tag)
        })
        .collect()
}

/// Weld the polygons' corners and cut them into triangles.
fn to_mesh(polys: Vec<(Vec<Vtx>, i64)>) -> Mesh {
    let mut w = Welder {
        index: HashMap::new(),
        v: Vec::new(),
    };
    let mut loops = Vec::new();
    for (verts, tag) in polys {
        let mut ids: Vec<usize> = Vec::with_capacity(verts.len());
        for p in &verts {
            let i = w.id(p);
            if ids.last() != Some(&i) {
                ids.push(i);
            }
        }
        while ids.len() > 1 && ids[0] == ids[ids.len() - 1] {
            ids.pop();
        }
        if ids.len() >= 3 {
            loops.push((ids, tag));
        }
    }
    let loops = mend_t_junctions(loops, &w.v);
    let (mut f, mut tags) = (Vec::new(), Vec::new());
    for (ids, tag) in loops {
        let n = ids.len();
        let p: Vec<Vtx> = ids.iter().map(|&i| w.v[i]).collect();
        let e: Vec<[f64; 3]> = (0..n).map(|k| sub3(&p[(k + 1) % n], &p[k])).collect();
        let mut least = f64::INFINITY;
        let mut big = 0.0f64;
        for k in 0..n {
            least = least.min(norm(cross(e[(k + n - 1) % n], e[k])));
            for c in 0..3 {
                big = big.max(p[k][c].abs());
            }
        }
        let scale = big.max(1.0);
        if n > 3 && least <= 1e-12 * scale * scale {
            let mut c = [0.0; 5]; // a corner on a straight side: round the middle keeps it
            for q in &p {
                for k in 0..5 {
                    c[k] += q[k];
                }
            }
            for k in 0..5 {
                c[k] /= n as f64;
            }
            let m = w.id(&c);
            for k in 0..n {
                f.push([m, ids[k], ids[(k + 1) % n]]);
                tags.push(tag);
            }
        } else {
            for k in 1..n - 1 {
                f.push([ids[0], ids[k], ids[k + 1]]);
                tags.push(tag);
            }
        }
    }
    let v = w.v;
    let mut keep_f = Vec::with_capacity(f.len());
    let mut keep_t = Vec::with_capacity(f.len());
    for (t, tag) in f.into_iter().zip(tags) {
        if norm(cross(sub3(&v[t[1]], &v[t[0]]), sub3(&v[t[2]], &v[t[0]]))) > 1e-14 {
            keep_f.push(t);
            keep_t.push(tag);
        }
    }
    Mesh {
        v,
        f: keep_f,
        tag: keep_t,
    }
}

fn run(op: &str, a: Mesh, b: Mesh) -> Mesh {
    let near_a = if b.f.is_empty() {
        vec![false; a.f.len()]
    } else {
        let (lo, hi) = bounds(&b);
        near_box(&a, &lo, &hi)
    };
    let near_b = if a.f.is_empty() {
        vec![false; b.f.len()]
    } else {
        let (lo, hi) = bounds(&a);
        near_box(&b, &lo, &hi)
    };
    let pa = polygons(&a, &near_a);
    let pb = polygons(&b, &near_b);
    let mut polys: Vec<Poly> = Vec::new();
    let subtract_alone = op == "subtract" && !pa.is_empty() && pb.is_empty();
    if subtract_alone {
        polys = pa;
    } else if (!pa.is_empty() && !pb.is_empty()) || op == "union" {
        polys = bsp(op, pa, pb);
    }
    let mut out: Vec<(Vec<Vtx>, i64)> = polys.into_iter().map(|p| (p.verts, p.tag)).collect();
    if op == "union" {
        out.extend(skipped(&a, &near_a));
        out.extend(skipped(&b, &near_b));
    } else if op == "subtract" {
        out.extend(skipped(&a, &near_a));
    }
    to_mesh(out)
}

fn read_mesh(
    v: &PyReadonlyArray2<f64>,
    f: &PyReadonlyArray2<i64>,
    uv: &PyReadonlyArray2<f64>,
    tag: &PyReadonlyArray1<i64>,
    which: &str,
) -> PyResult<Mesh> {
    let (v, f, uv, tag) = (v.as_array(), f.as_array(), uv.as_array(), tag.as_array());
    if v.ncols() != 3
        || f.ncols() != 3
        || uv.ncols() != 2
        || uv.nrows() != v.nrows()
        || tag.len() != f.nrows()
    {
        return Err(PyValueError::new_err(format!(
            "the {which} mesh has the wrong shape"
        )));
    }
    let n = v.nrows();
    let verts: Vec<Vtx> = (0..n)
        .map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]], uv[[i, 0]], uv[[i, 1]]])
        .collect();
    let mut faces = Vec::with_capacity(f.nrows());
    for r in 0..f.nrows() {
        let mut t = [0usize; 3];
        for k in 0..3 {
            let i = f[[r, k]];
            if i < 0 || i as usize >= n {
                return Err(PyValueError::new_err(format!(
                    "the {which} mesh has a corner number out of range"
                )));
            }
            t[k] = i as usize;
        }
        faces.push(t);
    }
    Ok(Mesh {
        v: verts,
        f: faces,
        tag: tag.iter().cloned().collect(),
    })
}

type Out<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<i64>>,
);

/// a union / subtract (a - b) / intersect b, as (vertices, triangles, uv, tags).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn csg<'py>(
    py: Python<'py>,
    op: &str,
    va: PyReadonlyArray2<'py, f64>,
    fa: PyReadonlyArray2<'py, i64>,
    uva: PyReadonlyArray2<'py, f64>,
    taga: PyReadonlyArray1<'py, i64>,
    vb: PyReadonlyArray2<'py, f64>,
    fb: PyReadonlyArray2<'py, i64>,
    uvb: PyReadonlyArray2<'py, f64>,
    tagb: PyReadonlyArray1<'py, i64>,
) -> PyResult<Out<'py>> {
    if !matches!(op, "union" | "subtract" | "intersect") {
        return Err(PyValueError::new_err(format!(
            "unknown solid operation {op:?}"
        )));
    }
    let a = read_mesh(&va, &fa, &uva, &taga, "first")?;
    let b = read_mesh(&vb, &fb, &uvb, &tagb, "second")?;
    let op = op.to_string();
    let m = py.allow_threads(move || run(&op, a, b));
    let n = m.v.len();
    let mut v = Array2::<f64>::zeros((n, 3));
    let mut uv = Array2::<f64>::zeros((n, 2));
    for (i, p) in m.v.iter().enumerate() {
        v[[i, 0]] = p[0];
        v[[i, 1]] = p[1];
        v[[i, 2]] = p[2];
        uv[[i, 0]] = p[3];
        uv[[i, 1]] = p[4];
    }
    let mut f = Array2::<i64>::zeros((m.f.len(), 3));
    for (r, t) in m.f.iter().enumerate() {
        for k in 0..3 {
            f[[r, k]] = t[k] as i64;
        }
    }
    let tag = Array1::from_vec(m.tag);
    Ok((
        v.into_pyarray(py),
        f.into_pyarray(py),
        uv.into_pyarray(py),
        tag.into_pyarray(py),
    ))
}
