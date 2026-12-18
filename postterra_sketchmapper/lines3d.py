"""Free lines in space: lines and curves that belong to no building (no Qt here; the window part is ui/more_drawing.py).

A run of lines is a ModelObject like any other, so it is saved, undone, copied, moved, turned, grouped, tagged and
listed without any special code. Its geometry is one or more mesh parts named PART_NAME whose "triangles" have no
area: a piece from corner a to corner b is the triangle (a, b, the point midway). Programs (and older versions of
this one) that know nothing about lines see a model with no surface. ``Project.model_objects`` leaves line models out,
so no export gets empty triangles; the window draws them itself, as lines.

A *run* is ``(points, closed)``: an (N, 3) array in world coordinates and whether the last point joins the first.
Pieces that follow each other in a part and share their corner are one run.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .loaders import MeshPart
from . import group_tags
from .modeling import arc_steps

PART_NAME = "3D lines"
SOURCE = "lines:"
DRAWN = SOURCE + "drawn"  # a line the Line or 3D Line tool drew: it shows its start and finish pins (ui/line_pins.py)
MAX_PIECES = 4000  # in one part (compact.py thins out parts of more than 5,000 triangles: a line part never gets there)
SAME = 1e-4  # m: two ends this close are one point
MEET = 2e-3  # m: lines passing this close to each other meet


# ---------------------------------------------------------------------------------------------- lines as model parts
def is_lines_part(p) -> bool:
    return str(getattr(p, "name", "")) == PART_NAME and len(p.faces) > 0


def is_lines(m) -> bool:
    """Is the model made of free lines?"""
    return bool(m.parts) and all(is_lines_part(p) for p in m.parts)


def line_models(prj, ids=None) -> list:
    want = None if ids is None else {int(i) for i in ids}
    return [m for m in prj.models if (want is None or m.id in want) and is_lines(m)]


def clean_run(points, closed: bool = False, tol: float = SAME) -> tuple:
    """The run without points that repeat the one before; raises ValueError when nothing is left to draw."""
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3 or not np.all(np.isfinite(P)):
        raise ValueError("A line needs points with three numbers: x, y and z.")
    keep = [0] if len(P) else []
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > tol:
            keep.append(i)
    P = P[keep]
    if len(P) > 2 and np.linalg.norm(P[0] - P[-1]) <= tol:
        P, closed = P[:-1], True
    if len(P) < 2:
        raise ValueError("A line needs two points in different places.")
    return P, bool(closed) and len(P) > 2


def line_parts(runs, color=None) -> list:
    """Mesh parts (coordinates as given) for the runs; see the module text."""
    V, F, k, parts = [], [], 0, []

    def flush():
        nonlocal V, F, k
        if F:
            parts.append(MeshPart(vertices=np.vstack(V), faces=np.vstack(F).astype(np.int64), color=color,
                                  name=PART_NAME))
        V, F, k = [], [], 0

    for points, closed in runs:
        P, closed = clean_run(points, closed)
        n, start = len(P), 0
        pieces = n if closed else n - 1
        while start < pieces:  # a very long run goes on in the next part
            room = MAX_PIECES - sum(len(f) for f in F)
            if room < 1:
                flush()
                continue
            take = min(room, pieces - start)
            idx = np.arange(start, start + take + 1) % n
            whole_ring = closed and take == n
            pts = P if whole_ring else P[idx]
            a = np.arange(take)
            b = (a + 1) % n if whole_ring else a + 1
            mids = (pts[a] + pts[b]) / 2.0
            V += [pts, mids]
            F.append(np.column_stack([a, b, len(pts) + a]) + k)
            k += len(pts) + len(mids)
            start += take
    flush()
    if not parts:
        raise ValueError("There is no line to make.")
    return parts


def part_runs(p) -> list:
    """The runs of one line part, in the part's own coordinates."""
    V, F = np.asarray(p.vertices, float), np.asarray(p.faces, np.int64)
    out, k = [], 0
    if p.image is not None and len(F):  # painted with a picture: every piece has corners of its own then
        A, B = V[F[:, 0]], V[F[:, 1]]
        V, one = np.unique(np.round(np.vstack([A, B]), 9), axis=0, return_inverse=True)
        one = one.reshape(-1)
        F = np.column_stack([one[:len(A)], one[len(A):]])
    while k < len(F):
        j = k
        while j + 1 < len(F) and F[j, 1] == F[j + 1, 0]:
            j += 1
        closed = j - k >= 2 and F[j, 1] == F[k, 0]
        idx = list(F[k:j + 1, 0]) + ([] if closed else [F[j, 1]])
        out.append((V[idx], bool(closed)))
        k = j + 1
    return out


def runs_of(m) -> list:
    """The runs of a line model, in world coordinates (a run cut in two parts is one again)."""
    runs = []
    for p in m.parts:
        if not is_lines_part(p):
            continue
        for points, closed in part_runs(p):
            points = m._to_world(points)
            if (runs and len(p.faces) and not closed and not runs[-1][1] and len(m.parts) > 1
                    and np.linalg.norm(runs[-1][0][-1] - points[0]) < 1e-9):
                joined = np.vstack([runs[-1][0], points[1:]])
                ring = len(joined) > 3 and np.linalg.norm(joined[0] - joined[-1]) < 1e-9
                runs[-1] = (joined[:-1] if ring else joined, ring)
            else:
                runs.append((points, closed))
    return runs


def segments(runs) -> tuple:
    """(starts, ends) of every piece of the runs."""
    A, B = [], []
    for P, closed in runs:
        A.append(P if closed else P[:-1])
        B.append(np.roll(P, -1, axis=0) if closed else P[1:])
    if not A:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(A), np.vstack(B)


def run_length(points, closed=False) -> float:
    a, b = segments([(np.asarray(points, float), closed)])
    return float(np.linalg.norm(b - a, axis=1).sum())


def add_lines(prj, runs, name: str = "Line", layer: str | None = None, color=None):
    """A new line model (no undo step of its own). Returns it."""
    parts = line_parts(runs, color)
    m = prj._add_geo_model(name, parts, SOURCE)
    m.parts = [replace(p, name=PART_NAME) for p in m.parts]
    if layer is not None:
        m.layer = layer
    return m


def _based(parts) -> tuple:
    """Parts moved so that the middle of their base is (0, 0, 0), and the matrix that puts them back."""
    allv = np.vstack([p.vertices for p in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    m = np.eye(4)
    m[:3, 3] = base
    return [replace(p, vertices=p.vertices - base) for p in parts], m


def _need_free(prj, ids) -> list:
    """The models *ids*, all of them there and not locked."""
    locked = prj.locked_items()[1]
    out = []
    for i in ids:
        m = prj.model(int(i))
        if m is None:
            raise ValueError("That is not in the design any more.")
        if m.id in locked:
            raise ValueError(f"'{m.name}' is locked (its tag or its group): unlock it first.")
        out.append(m)
    return out


def swap_models(prj, old_ids, new_parts: list, names=None, source: str = SOURCE) -> list:
    """The models *old_ids* become one model per entry of *new_parts* (lists of world-coordinate parts). The first
    keeps the id, name, tag, colour and group of the first old one. One undo step. Returns the new ids."""
    from .solid_ops import _OneStep, _unique_for

    olds = _need_free(prj, old_ids)
    with _OneStep(prj):
        _unique_for(prj, mids=[m.id for m in olds])
        first = olds[0]
        owner = prj.group(prj.owner_of("model", first.id))
        made, next_id = [], prj._next_model_id()
        for k, parts in enumerate(new_parts):
            parts, place = _based(parts)
            name = names[k] if names else (first.name if k == 0 else prj._unique_model_name(first.name))
            if k == 0:
                made.append(replace(first, name=name, parts=parts, matrix=place, source=source))
                prj.models = [made[0] if m is first else m for m in prj.models]
            else:
                made.append(replace(first, id=next_id, name=name, parts=parts, matrix=place, source=source))
                next_id += 1
                prj.models.append(made[-1])
        if owner is not None:
            owner.models = list(owner.models) + [m.id for m in made[1:]]
        gone = {m.id for m in olds[1:]}
        if gone:
            prj.remove_items([], gone)
    return [m.id for m in made]


def picked_runs(prj, ids) -> list:
    """Every run of the line models *ids*; ValueError when there is none."""
    runs = [r for m in line_models(prj, ids) for r in runs_of(m)]
    if not runs:
        raise ValueError("Select one or more 3D lines first (draw them with 3D Line).")
    return runs


def _colour(m):
    return m.color if m.color is not None else (m.parts[0].color if m.parts else None)


# ---------------------------------------------------------------------------------------------- joining and cutting
def weld_runs(runs, tol: float = 1e-3) -> list:
    """Runs whose ends touch become one run, as far as only two meet at a point (three or more stay apart there)."""
    runs = [(np.asarray(P, float), c) for P, c in runs]
    done = [r for r in runs if r[1]]
    rest = [P for P, c in runs if not c]
    moved = True
    while moved:
        moved = False
        ends = [(i, e) for i in range(len(rest)) for e in (0, -1)]
        at = np.array([rest[i][e] for i, e in ends]) if ends else np.zeros((0, 3))
        for k, (i, e) in enumerate(ends):
            near = np.flatnonzero(np.linalg.norm(at - at[k], axis=1) <= tol)
            if len(near) != 2:
                continue
            j, f = ends[int(near[0] if near[0] != k else near[1])]
            if i == j:
                if len(rest[i]) > 3:
                    done.append((rest[i][:-1], True))
                    rest.pop(i)
                    moved = True
                    break
                continue
            a = rest[i] if e == -1 else rest[i][::-1]
            b = rest[j] if f == 0 else rest[j][::-1]
            joined = np.vstack([a, b[1:]])
            rest = [r for n, r in enumerate(rest) if n not in (i, j)] + [joined]
            moved = True
            break
    return done + [(P, False) for P in rest]


def weld(prj, ids) -> list:
    """Join the selected lines into one object, whose touching runs are one curve. Returns [model id]."""
    models = line_models(prj, ids)
    if not models:
        raise ValueError("Select the 3D lines to join first.")
    runs = [r for m in models for r in runs_of(m)]
    out = weld_runs(runs)
    if len(out) == len(runs) and len(models) == 1:
        raise ValueError("This is one line already.")
    if len(out) == len(runs):
        raise ValueError("These lines do not touch: their ends must be on the same point.")
    if len(out) > 1 and len(models) > 1:
        raise ValueError(f"These lines do not make one curve: they would stay {len(out)} separate ones. "
                         "Select only lines that follow each other, end to end.")
    return swap_models(prj, [m.id for m in models], [line_parts(out, _colour(models[0]))])


def explode(prj, ids) -> list:
    """Every piece of the selected lines becomes a line of its own. Returns the new ids."""
    models = line_models(prj, ids)
    if not models:
        raise ValueError("Select a 3D line or curve first.")
    todo = [(m, *segments(runs_of(m))) for m in models]
    if all(len(a) == 1 for _m, a, _b in todo):
        raise ValueError("This is one straight line already: there is nothing to take apart. "
                         "Divide into Equal Parts cuts it.")
    count = sum(len(a) for _m, a, _b in todo)
    if count > 2000:
        raise ValueError(f"That would make {count:,} separate lines, more than 2,000: select fewer.")
    return _one_to_many(prj, [(m.id, [line_parts([(np.array([p, q]), False)], _colour(m)) for p, q in zip(a, b)])
                              for m, a, b in todo])


def _one_to_many(prj, rows) -> list:
    from .solid_ops import _OneStep

    _need_free(prj, [i for i, _p in rows])
    out = []
    with _OneStep(prj):
        for mid, parts in rows:
            out += swap_models(prj, [mid], parts)
    return out


def divide_run(points, closed: bool, n: int) -> list:
    """*n* runs of the same length; corners of the run stay in them."""
    n = int(n)
    if n < 2:
        raise ValueError("Divide into 2 parts or more.")
    if n > 500:
        raise ValueError("Divide into 500 parts at most.")
    P = np.asarray(points, float)
    if closed:
        P = np.vstack([P, P[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    cuts = np.linspace(0.0, s[-1], n + 1)
    at = np.column_stack([np.interp(cuts, s, P[:, k]) for k in range(3)])
    out, eps = [], s[-1] * 1e-9
    for k in range(n):
        inside = P[(s > cuts[k] + eps) & (s < cuts[k + 1] - eps)]
        out.append((np.vstack([at[k:k + 1], inside, at[k + 1:k + 2]]), False))
    return out


def divide(prj, ids, n: int) -> list:
    """The selected lines cut into *n* equal parts each, every part a line of its own."""
    models = line_models(prj, ids)
    if not models:
        raise ValueError("Select a 3D line or curve to divide first.")
    rows = []
    for m in models:
        runs = runs_of(m)
        rows.append((m.id, [line_parts([r], _colour(m)) for P, c in runs for r in divide_run(P, c, n)]))
    return _one_to_many(prj, rows)


# ---------------------------------------------------------------------------------------------- arcs and circles
def circle_through(a, b, c):
    """(centre, radius, unit normal) of the circle through three points, or None when they are on a line."""
    a, b, c = (np.asarray(p, float) for p in (a, b, c))
    u, v = b - a, c - a
    n = np.cross(u, v)
    nn, lu, lv = float(n @ n), float(u @ u), float(v @ v)
    if nn <= 1e-12 * max(lu * lv, 1e-30):
        return None
    centre = a + np.cross(lu * v - lv * u, n) / (2.0 * nn)
    return centre, float(np.linalg.norm(a - centre)), n / math.sqrt(nn)


def arcs_in(points, closed: bool = False) -> list:
    """[(centre, radius, number of pieces)] of the round stretches of a run: four points or more on one circle."""
    P = np.asarray(points, float)
    if closed:
        P = np.vstack([P, P[:2]])
    found, k = [], 0
    while k + 3 < len(P):
        c = circle_through(P[k], P[k + 1], P[k + 2])
        if c is None:
            k += 1
            continue
        centre, r, n = c
        j = k + 2
        while (j + 1 < len(P) and abs(np.linalg.norm(P[j + 1] - centre) - r) < max(1e-3 * r, 1e-4)
               and abs((P[j + 1] - centre) @ n) < max(1e-3 * r, 1e-4)):
            j += 1
        if j - k >= 3:
            found.append((centre, r, j - k))
            k = j
        else:
            k += 1
    return found


def centres(runs) -> list:
    """[(centre, radius)] of every arc and circle in the runs, each once."""
    out = []
    for P, closed in runs:
        for c, r, _n in arcs_in(P, closed):
            if not any(np.linalg.norm(c - c2) < 1e-3 and abs(r - r2) < 1e-3 for c2, r2 in out):
                out.append((c, r))
    return out


# ---------------------------------------------------------------------------------------------- two lines that meet
def _closest(p, u, q, v) -> tuple:
    """Parameters s, t of the nearest points p + s u and q + t v of two endless lines, and how far apart they are.
    None for parallel lines."""
    a, b, c, w = u @ u, u @ v, v @ v, p - q
    d, e = u @ w, v @ w
    den = a * c - b * b
    if den <= 1e-10 * a * c:
        return None
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    return float(s), float(t), float(np.linalg.norm(p + s * u - q - t * v))


def _along(P) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _options(P, i, s) -> tuple | None:
    """What it takes for an open run to end at p_i + s (p_i+1 - p_i): ("extend" | "trim" | "touch", change in
    length, the run afterwards with the crossing as its last point)."""
    n = len(P)
    x = P[i] + s * (P[i + 1] - P[i])
    L = _along(P)
    here = L[i] + s * (L[i + 1] - L[i])
    if s < 0.0 and i == 0:
        return ("touch" if -here < SAME else "extend"), -here, np.vstack([P[:0:-1], x[None]])
    if s > 1.0 and i == n - 2:
        more = here - L[-1]
        return ("touch" if more < SAME else "extend"), more, np.vstack([P[:-1], x[None]])
    if not 0.0 <= s <= 1.0:
        return None
    before, after = here, L[-1] - here
    if min(before, after) < SAME:  # an end is there already
        return "touch", 0.0, (np.vstack([P[:0:-1], x[None]]) if before < after else np.vstack([P[:-1], x[None]]))
    if before >= after:
        return "trim", after, np.vstack([P[:i + 1], x[None]])
    return "trim", before, np.vstack([P[:i:-1], x[None]])


def crossing(Pa, Pb, tol: float = MEET) -> dict:
    """Where two open runs meet, or would if their ends went on: {"point", "a", "b"} with _options of each. The
    crossing with the least to change wins. ValueError says why there is none."""
    Pa, Pb = np.asarray(Pa, float), np.asarray(Pb, float)
    best, miss = None, None
    for i in range(len(Pa) - 1):
        for j in range(len(Pb) - 1):
            u, v = Pa[i + 1] - Pa[i], Pb[j + 1] - Pb[j]
            got = _closest(Pa[i], u, Pb[j], v)
            if got is None:
                continue
            s, t, gap = got
            a, b = _options(Pa, i, s), _options(Pb, j, t)
            if a is None or b is None:
                continue
            if gap > tol:
                miss = gap if miss is None else min(miss, gap)
                continue
            cost = a[1] + b[1]
            if best is None or cost < best[0] - 1e-9:
                best = (cost, (Pa[i] + s * u + Pb[j] + t * v) / 2.0, a, b)
    if best is None:
        raise ValueError("These two lines are parallel: they never meet." if miss is None else
                         f"These two lines do not meet: they pass {miss:.3f} m from each other.")
    return {"point": best[1], "a": best[2], "b": best[3]}


def _two_open(prj, ids) -> list:
    models = line_models(prj, ids)
    if len(models) != 2:
        raise ValueError("Select exactly two 3D lines first.")
    out = []
    for m in models:
        runs = runs_of(m)
        if len(runs) != 1 or runs[0][1]:
            raise ValueError(f"'{m.name}' is closed or in several pieces: use two plain lines with free ends.")
        out.append((m, runs[0][0]))
    return out


def meet(prj, ids, trim: bool = True) -> dict:
    """Two lines to the point where they cross: what is too short goes on to it, and with *trim* what goes past it
    is cut off (the longer side stays). Without *trim* only lines that are too short change."""
    (ma, Pa), (mb, Pb) = _two_open(prj, ids)
    x = crossing(Pa, Pb)
    rows, words = [], []
    for m, (what, size, run) in ((ma, x["a"]), (mb, x["b"])):
        if what == "extend" or (what == "trim" and trim):
            rows.append((m.id, [line_parts([(run, False)], _colour(m))]))
            words.append(f"{size:.2f} m {'added' if what == 'extend' else 'cut off'}")
    if not rows:
        raise ValueError("These two lines meet already: there is nothing to " + ("change." if trim else "extend."))
    return {"ids": _one_to_many(prj, rows), "words": words, "point": x["point"]}


def corner_arc(p, x, q, r: float, per_turn: int = 24) -> tuple:
    """The rounding of radius *r* at corner *x* between the lines to *p* and *q*: (points from the p side to the
    q side, how far from the corner it starts). None when the lines go straight on."""
    p, x, q = (np.asarray(v, float) for v in (p, x, q))
    a, b = p - x, q - x
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    theta = math.acos(float(np.clip(a @ b, -1.0, 1.0)))
    if math.pi - theta < 1e-4:
        return None
    if theta < 1e-4:
        raise ValueError("The lines fold back on each other: there is no corner to round.")
    back = r / math.tan(theta / 2.0)
    h = (a + b) / np.linalg.norm(a + b)
    centre = x + h * (r / math.sin(theta / 2.0))
    e1 = (x + a * back - centre) / r
    to = (x + b * back - centre) / r
    sweep = math.pi - theta
    e2 = to - (to @ e1) * e1
    e2 /= np.linalg.norm(e2)
    k = max(2, arc_steps(sweep, per_turn))
    w = np.linspace(0.0, sweep, k + 1)
    pts = centre + r * (np.cos(w)[:, None] * e1 + np.sin(w)[:, None] * e2)
    pts[0], pts[-1] = x + a * back, x + b * back
    return pts, back


def round_run(points, closed: bool, r: float, per_turn: int = 24) -> tuple:
    """Every corner of the run rounded with radius *r*, where it fits: (points, rounded, left sharp)."""
    P = np.asarray(points, float)
    n = len(P)
    if r <= 0:
        raise ValueError("The radius must be more than 0.")
    out, done, sharp = [], 0, 0
    for i in range(n):
        if not closed and i in (0, n - 1):
            out.append(P[i:i + 1])
            continue
        a, b = P[i - 1], P[(i + 1) % n]
        got = corner_arc(a, P[i], b, r, per_turn)
        if got is None:
            out.append(P[i:i + 1])
            continue
        arc, back = got
        # a neighbour that is a corner too needs its own half of the side
        ra = np.linalg.norm(P[i] - a) * (1.0 if not closed and i - 1 == 0 else 0.5)
        rb = np.linalg.norm(P[i] - b) * (1.0 if not closed and i + 1 == n - 1 else 0.5)
        if back > min(ra, rb) + 1e-9:
            out.append(P[i:i + 1])
            sharp += 1
        else:
            out.append(arc)
            done += 1
    return clean_run(np.vstack(out), closed)[0], done, sharp


def fillet(prj, ids, r: float, per_turn: int = 24) -> dict:
    """Two lines joined by an arc of radius *r* (0: by a sharp corner) into one curve; or every corner of the one
    selected line rounded."""
    r = float(r)
    if not math.isfinite(r) or r < 0:
        raise ValueError("The radius must be 0 or more.")
    models = line_models(prj, ids)
    if len(models) == 1:
        m = models[0]
        rows, done, sharp = [], 0, 0
        for P, closed in runs_of(m):
            if r == 0:
                raise ValueError("Type a radius bigger than 0 to round the corners of one line.")
            Q, d, s = round_run(P, closed, r, per_turn)
            rows.append((Q, closed))
            done, sharp = done + d, sharp + s
        if not done:
            raise ValueError(f"A radius of {r:g} m does not fit at any corner of this line: type a smaller one."
                             if sharp else "This line has no corner to round: select two lines, or one with corners.")
        ids = swap_models(prj, [m.id], [line_parts(rows, _colour(m))])
        return {"ids": ids, "corners": done, "sharp": sharp}
    (ma, Pa), (mb, Pb) = _two_open(prj, ids)
    x = crossing(Pa, Pb)
    corner = x["point"][None]
    A, B = x["a"][2][:-1], x["b"][2][-2::-1]  # the first up to the corner, the second from the corner on
    if r > 0:
        got = corner_arc(A[-1], corner[0], B[0], r, per_turn)
        if got is not None:
            corner, back = got
            room = min(np.linalg.norm(x["point"] - A[-1]), np.linalg.norm(x["point"] - B[0]))
            if back > room + 1e-9:
                raise ValueError(f"A radius of {r:g} m is too big for these lines: at most {r * room / back:.2f} m "
                                 "fits.")
    run = np.vstack([A, corner, B])
    ids = swap_models(prj, [ma.id, mb.id], [line_parts([(run, False)], _colour(ma))])
    return {"ids": ids, "corners": 1, "sharp": 0}


# ---------------------------------------------------------------------------------------------- drawing exchange
def _dxf_layer(name: str) -> str:
    text = "".join(c if c.isascii() and (c.isalnum() or c in "-_$") else "_" for c in str(name))
    return "LINES" if text in ("", "0") else text[:31].upper()


def dxf_rows(prj, ids=None, offset=(0.0, 0.0, 0.0)) -> list:
    """Group codes of the free lines (hidden tags left out) for an R12 DXF: LINE for one piece, else a 3D
    POLYLINE, on a layer named after the tag (LINES when it has none)."""
    off = np.asarray(offset, float)[:3]
    hidden = prj.hidden_items()[1]
    out = []
    for m in line_models(prj, ids):
        if m.id in hidden:
            continue
        layer = _dxf_layer(group_tags.tag_of(prj, "model", m.id))
        for P, closed in runs_of(m):
            P = P + off
            if len(P) == 2:
                (x1, y1, z1), (x2, y2, z2) = P
                out += ["0", "LINE", "8", layer, "10", f"{x1:.6f}", "20", f"{y1:.6f}", "30", f"{z1:.6f}",
                        "11", f"{x2:.6f}", "21", f"{y2:.6f}", "31", f"{z2:.6f}"]
                continue
            out += ["0", "POLYLINE", "8", layer, "66", "1", "10", "0.0", "20", "0.0", "30", "0.0",
                    "70", "9" if closed else "8"]
            for x, y, z in P:
                out += ["0", "VERTEX", "8", layer, "10", f"{x:.6f}", "20", f"{y:.6f}", "30", f"{z:.6f}", "70", "32"]
            out += ["0", "SEQEND", "8", layer]
    return out


def save_dxf(prj, path, ids=None, offset=(0.0, 0.0, 0.0)) -> int:
    """The free lines (or just those of *ids*) as a 3D DXF drawing, in metres. Returns how many runs were written."""
    from pathlib import Path

    rows = dxf_rows(prj, ids, offset)
    if not rows:
        raise ValueError("There are no 3D lines to save: draw some with 3D Line first.")
    text = ["0", "SECTION", "2", "ENTITIES", *rows, "0", "ENDSEC", "0", "EOF"]
    Path(path).write_text("\n".join(text) + "\n", encoding="utf-8")
    return sum(len(runs_of(m)) for m in line_models(prj, ids) if m.id not in prj.hidden_items()[1])


def add_to_dxf(path, prj, offset=(0.0, 0.0, 0.0)) -> int:
    """Put the free lines into a DXF this program just wrote (export.export_dxf_3d). Returns how many rows."""
    from pathlib import Path

    rows = dxf_rows(prj, None, offset)
    if not rows:
        return 0
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    end = "0\nENDSEC\n0\nEOF\n"
    if not text.endswith(end):
        raise ValueError("The 3D lines could not be added to this drawing.")
    path.write_text(text[:-len(end)] + "\n".join(rows) + "\n" + end, encoding="utf-8")
    return len(rows)
