//! Hidden lines for drawing sheets: the Rust twin of `postterra_sketchmapper/sheets/linework.py` (`spans_numpy`).
//!
//! Ported from SketchCraft (MIT, Copyright (c) 2026 Jason Sutter; see `postterra_sketchmapper/LICENSE-sketchcraft.txt`):
//! `core/src/draft/hidden.rs` (sampled edges, bisection, the `Cover` grid), `core/src/draft/project.rs` (the view),
//! `core/src/draft/ir.rs` (`clip_line`) and `core/src/pt.rs` (the binned-SAH BVH and its any-hit query). It follows
//! the NumPy engine's rules 1-6 step for step, in f64, so both give the same spans.

mod bvh;
mod hidden;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) type V3 = [f64; 3];

#[inline]
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `a + (b - a) * t`
#[inline]
pub(crate) fn lerp(a: V3, b: V3, t: f64) -> V3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub(crate) fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
pub(crate) fn finite(a: V3) -> bool {
    a.iter().all(|x| x.is_finite())
}

/// Visible and hidden spans of model edges in a parallel view, as an (S, 4) array of rows
/// `[edge index, g0, g1, visible 1.0 | 0.0]`, `g` along the edge's own full length (0 at its first end), sorted by
/// edge then `g0`. `tris` is (T, 9): three corners x, y, z; `edges` is (E, 6): two ends x, y, z. The view: `anchor`
/// (a world point at view mm (0, 0)), unit vectors `right`, `up`, `look`, `k` paper mm per metre, `rect` (x0, y0,
/// x1, y1) in view mm, `clip` (origin x, y, z, normal x, y, z) keeping `normal . (p - origin) >= 0`. `cover`: answer
/// "hidden" from the cover grid where it can (the same result, faster).
#[pyfunction]
#[pyo3(signature = (tris, edges, anchor, right, up, look, k, rect, clip=None, cover=true))]
#[allow(clippy::too_many_arguments)]
pub fn hidden_spans<'py>(
    py: Python<'py>,
    tris: PyReadonlyArray2<'py, f64>,
    edges: PyReadonlyArray2<'py, f64>,
    anchor: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    look: [f64; 3],
    k: f64,
    rect: [f64; 4],
    clip: Option<[f64; 6]>,
    cover: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (t, e) = (tris.as_array(), edges.as_array());
    if t.ncols() != 9 {
        return Err(PyValueError::new_err(
            "triangles need 9 columns (x, y, z of three corners)",
        ));
    }
    if e.ncols() != 6 {
        return Err(PyValueError::new_err(
            "edges need 6 columns (x, y, z of both ends)",
        ));
    }
    if !(k > 0.0) || !k.is_finite() {
        return Err(PyValueError::new_err(
            "the scale factor k (paper mm per metre) must be above 0",
        ));
    }
    let view_values = anchor.iter().chain(&right).chain(&up).chain(&look).chain(&rect);
    if !view_values.chain(clip.iter().flatten()).all(|v| v.is_finite()) {
        return Err(PyValueError::new_err(
            "the view (anchor, right, up, look, rect and clip) must be finite numbers",
        ));
    }
    let tri_rows: Vec<[f64; 9]> = t
        .rows()
        .into_iter()
        .map(|r| std::array::from_fn(|i| r[i]))
        .collect();
    let edge_rows: Vec<[f64; 6]> = e
        .rows()
        .into_iter()
        .map(|r| std::array::from_fn(|i| r[i]))
        .collect();
    let view = hidden::View {
        proj: hidden::Proj { anchor, right, up, look, k },
        rect,
        clip: clip.map(|c| ([c[0], c[1], c[2]], [c[3], c[4], c[5]])),
        cover,
    };
    let rows = py.allow_threads(move || view.spans(&tri_rows, &edge_rows));
    let n = rows.len();
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let out =
        Array2::from_shape_vec((n, 4), flat).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}
