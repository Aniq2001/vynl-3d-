//! The fast parts of PostTerra SketchMapper, called from `postterra_sketchmapper/fast.py`.
//!
//! Each function has a NumPy twin in `fast.py` that gives the same answer; the app uses this module when it is
//! built (`python tools/build_rust.py`) and the NumPy code otherwise.

use numpy::ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

mod csg;
mod draft;

/// The grid cell (i, j) of a point: floor((p - origin) / cell), held inside the grid.
#[inline]
fn cell_of(x: f64, y: f64, ox: f64, oy: f64, cell: f64, nx: usize, ny: usize) -> (usize, usize) {
    let clamp = |v: f64, n: usize| -> usize {
        let i = v.floor();
        if i.is_nan() || i < 0.0 {
            0
        } else if i >= n as f64 {
            n - 1
        } else {
            i as usize
        }
    };
    (clamp((x - ox) / cell, nx), clamp((y - oy) / cell, ny))
}

fn check_grid(xy: &ArrayView2<f64>, cell: f64, nx: usize, ny: usize) -> PyResult<()> {
    if xy.ncols() < 2 {
        return Err(PyValueError::new_err("points need x and y columns"));
    }
    if !(cell > 0.0) || nx == 0 || ny == 0 {
        return Err(PyValueError::new_err(
            "the grid needs a cell size above 0 and at least one cell",
        ));
    }
    Ok(())
}

/// Grid cell (i, j) of every point, as an (N, 2) int64 array.
#[pyfunction]
fn grid_index<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'py, f64>,
    ox: f64,
    oy: f64,
    cell: f64,
    nx: usize,
    ny: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let xy = xy.as_array();
    check_grid(&xy, cell, nx, ny)?;
    let n = xy.nrows();
    let flat: Vec<i64> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .flat_map_iter(|k| {
                let (i, j) = cell_of(xy[[k, 0]], xy[[k, 1]], ox, oy, cell, nx, ny);
                [i as i64, j as i64]
            })
            .collect()
    });
    let out =
        Array2::from_shape_vec((n, 2), flat).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

fn grid_reduce(
    xy: &ArrayView2<f64>,
    z: &ArrayView1<f64>,
    ox: f64,
    oy: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    lowest: bool,
) -> Array2<f64> {
    let empty = || {
        Array2::from_elem(
            (nx, ny),
            if lowest {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
        )
    };
    (0..xy.nrows())
        .into_par_iter()
        .fold(empty, |mut grid, k| {
            let (i, j) = cell_of(xy[[k, 0]], xy[[k, 1]], ox, oy, cell, nx, ny);
            let v = z[k];
            let g = &mut grid[[i, j]];
            if (lowest && v < *g) || (!lowest && v > *g) {
                *g = v;
            }
            grid
        })
        .reduce(empty, |mut left, right| {
            for i in 0..nx {
                for j in 0..ny {
                    let (a, b) = (&mut left[[i, j]], right[[i, j]]);
                    if (lowest && b < *a) || (!lowest && b > *a) {
                        *a = b;
                    }
                }
            }
            left
        })
}

/// Lowest z in every grid cell (+inf where a cell has no points).
#[pyfunction]
fn grid_min<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'py, f64>,
    z: PyReadonlyArray1<'py, f64>,
    ox: f64,
    oy: f64,
    cell: f64,
    nx: usize,
    ny: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (xy, z) = (xy.as_array(), z.as_array());
    check_grid(&xy, cell, nx, ny)?;
    if z.len() != xy.nrows() {
        return Err(PyValueError::new_err("one z value is needed per point"));
    }
    let grid = py.allow_threads(|| grid_reduce(&xy, &z, ox, oy, cell, nx, ny, true));
    Ok(grid.into_pyarray(py))
}

/// Highest z in every grid cell (-inf where a cell has no points).
#[pyfunction]
fn grid_max<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'py, f64>,
    z: PyReadonlyArray1<'py, f64>,
    ox: f64,
    oy: f64,
    cell: f64,
    nx: usize,
    ny: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (xy, z) = (xy.as_array(), z.as_array());
    check_grid(&xy, cell, nx, ny)?;
    if z.len() != xy.nrows() {
        return Err(PyValueError::new_err("one z value is needed per point"));
    }
    let grid = py.allow_threads(|| grid_reduce(&xy, &z, ox, oy, cell, nx, ny, false));
    Ok(grid.into_pyarray(py))
}

/// Eigenvalues (smallest, largest) of a symmetric 3x3 matrix, without iterating (trigonometric method).
fn sym3_extreme_eigen(a: [[f64; 3]; 3]) -> (f64, f64) {
    let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    let tr = a[0][0] + a[1][1] + a[2][2];
    if p1 <= f64::EPSILON * tr.abs().max(1e-300) * 1e-6 {
        let d = [a[0][0], a[1][1], a[2][2]];
        let lo = d.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        return (lo, hi);
    }
    let q = tr / 3.0;
    let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    if p == 0.0 {
        return (q, q);
    }
    let b = |i: usize, j: usize| (a[i][j] - if i == j { q } else { 0.0 }) / p;
    let det = b(0, 0) * (b(1, 1) * b(2, 2) - b(1, 2) * b(2, 1))
        - b(0, 1) * (b(1, 0) * b(2, 2) - b(1, 2) * b(2, 0))
        + b(0, 2) * (b(1, 0) * b(2, 1) - b(1, 1) * b(2, 0));
    let r = (det / 2.0).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    let largest = q + 2.0 * p * phi.cos();
    let smallest = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
    (smallest, largest)
}

/// Surface variation of each sample: smallest eigenvalue / sum of eigenvalues of its neighbours' covariance.
/// About 0 on flat roofs and walls, up to 1/3 in tree crowns. `neighbours` is (samples, k) indices into `points`.
#[pyfunction]
fn surface_variation<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    neighbours: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (pts, nb) = (points.as_array(), neighbours.as_array());
    if pts.ncols() < 3 {
        return Err(PyValueError::new_err("points need x, y and z columns"));
    }
    let n = pts.nrows() as i64;
    if nb.iter().any(|&i| i < 0 || i >= n) {
        return Err(PyValueError::new_err(
            "a neighbour index is outside the points",
        ));
    }
    let k = nb.ncols();
    let out: Vec<f64> = py.allow_threads(|| {
        (0..nb.nrows())
            .into_par_iter()
            .map(|s| {
                let mut mean = [0.0f64; 3];
                for c in 0..k {
                    let i = nb[[s, c]] as usize;
                    for d in 0..3 {
                        mean[d] += pts[[i, d]];
                    }
                }
                for m in mean.iter_mut() {
                    *m /= k as f64;
                }
                let mut cov = [[0.0f64; 3]; 3];
                for c in 0..k {
                    let i = nb[[s, c]] as usize;
                    let v = [
                        pts[[i, 0]] - mean[0],
                        pts[[i, 1]] - mean[1],
                        pts[[i, 2]] - mean[2],
                    ];
                    for r in 0..3 {
                        for q in r..3 {
                            cov[r][q] += v[r] * v[q];
                        }
                    }
                }
                for r in 0..3 {
                    for q in r..3 {
                        cov[r][q] /= k as f64;
                        cov[q][r] = cov[r][q];
                    }
                }
                let trace = cov[0][0] + cov[1][1] + cov[2][2];
                let (smallest, _) = sym3_extreme_eigen(cov);
                smallest.max(0.0) / trace.max(1e-12)
            })
            .collect()
    });
    Ok(out.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "__doc__",
        "Fast parts of PostTerra SketchMapper, written in Rust.",
    )?;
    m.add_function(wrap_pyfunction!(grid_index, m)?)?;
    m.add_function(wrap_pyfunction!(grid_min, m)?)?;
    m.add_function(wrap_pyfunction!(grid_max, m)?)?;
    m.add_function(wrap_pyfunction!(surface_variation, m)?)?;
    m.add_function(wrap_pyfunction!(csg::csg, m)?)?;
    m.add_function(wrap_pyfunction!(draft::hidden_spans, m)?)?;
    Ok(())
}
