"""A ground through surveyed points that keeps break lines: no triangle crosses one (no Qt).

Where the plain triangles cross a break line, a point is put in the middle of that stretch, at the height the line has
there, and the triangles are made again, until every stretch of every line is a side of a triangle. The line itself
stays as it was drawn: the points put in lie on it."""
from __future__ import annotations

import numpy as np
import shapely

from .survey.ground import ground_from_points

SAME = 0.001  # m: points nearer than this in plan are one point
ROUNDS = 40
MAX_ADDED = 200_000


def ground(points, lines, max_edge=None) -> tuple:
    """(V, F, how many points were put in). *points* (N, 3); *lines*: [(M, 3)], each a break line.
    Raises ValueError, in plain words, when two lines cross at different heights or no ground can be made."""
    P = np.asarray(points, float).reshape(-1, 3)
    lines = [np.asarray(ln, float).reshape(-1, 3) for ln in lines]
    P = np.vstack([P, *lines]) if lines else P
    if not np.isfinite(P).all():
        raise ValueError("Some points have no place or height.")
    if len(P) < 3:
        raise ValueError("The ground needs at least three points.")
    o = P.min(axis=0) * [1, 1, 0]
    V, at = _merge(P - o)
    S, k = [], len(P) - sum(map(len, lines))
    for ln in lines:
        i = at[k:k + len(ln)]
        S.append(np.column_stack([i[:-1], i[1:]]))
        k += len(ln)
    S = np.vstack(S) if S else np.zeros((0, 2), np.int64)
    V, S = _node(V, _tidy(S), o)
    n = len(V)
    for _round in range(ROUNDS):
        V, F = ground_from_points(V)
        if not len(F):
            raise ValueError("Those points give no triangles: they all lie in one line.")
        gone = _not_sides(S, F, len(V))
        if not gone.any():
            break
        mid = (V[S[gone, 0]] + V[S[gone, 1]]) / 2
        if len(V) - n + len(mid) > MAX_ADDED:
            raise ValueError("The break lines are too close together to keep them all. Use fewer of them.")
        new = np.arange(len(V), len(V) + len(mid))
        V = np.vstack([V, mid])
        S = np.vstack([S[~gone], np.column_stack([S[gone, 0], new]), np.column_stack([new, S[gone, 1]])])
    else:
        raise ValueError("Two break lines run too close together to keep them both.")
    if max_edge is not None:
        a, b, c = (V[F[:, i], :2] for i in range(3))
        F = F[np.maximum.reduce([np.hypot(*(p - q).T) for p, q in ((a, b), (b, c), (c, a))]) <= float(max_edge)]
        if not len(F):
            raise ValueError("The longest triangle side is too short: no triangles are left.")
    return V + o, F, len(V) - n


def _merge(P) -> tuple:
    """(the points without doubles in plan (the first one's height stays), each point's number among them)"""
    from scipy.spatial import cKDTree

    pairs = cKDTree(P[:, :2]).query_pairs(SAME, output_type="ndarray")
    first = np.arange(len(P))
    if len(pairs):
        for a, b in np.sort(pairs, axis=1)[np.argsort(pairs.min(axis=1), kind="stable")]:
            first[b] = min(first[b], first[a])
        while (first[first] != first).any():
            first = first[first]
    keep = np.flatnonzero(first == np.arange(len(P)))
    return P[keep], np.searchsorted(keep, first)


def _tidy(S) -> np.ndarray:
    S = np.sort(S[S[:, 0] != S[:, 1]], axis=1)
    return np.unique(S, axis=0) if len(S) else S


def _node(V, S, o) -> tuple:
    """The stretches cut where a point lies on one, and where two cross."""
    if not len(S):
        return V, S
    for _again in range(20):
        segs = shapely.linestrings(V[S][:, :, :2])
        tree = shapely.STRtree(segs)
        p, s = tree.query(shapely.points(V[:, :2]), predicate="dwithin", distance=SAME)
        ok = (S[s, 0] != p) & (S[s, 1] != p)
        cuts = {}
        for a, b in zip(p[ok].tolist(), s[ok].tolist()):
            cuts.setdefault(b, []).append(a)
        if not cuts:
            a, b = tree.query(segs, predicate="crosses")
            new = []
            for i, j in zip(a.tolist(), b.tolist()):
                if i >= j or i in cuts or j in cuts:
                    continue
                q = shapely.get_coordinates(shapely.intersection(segs[i], segs[j]))[0]
                z = [_height(V[S[k]], q) for k in (i, j)]
                if abs(z[0] - z[1]) > 0.01:
                    e, n_ = q + o[:2]
                    raise ValueError(f"Two break lines cross at {e:,.2f}, {n_:,.2f} with {abs(z[0] - z[1]):.2f} m between "
                                     "their heights. Leave one of them out, or give them a point in common there.")
                cuts[i] = cuts[j] = [len(V) + len(new)]
                new.append([*q, sum(z) / 2])
            if not cuts:
                return V, S
            V = np.vstack([V, new])
        out = [S[[k for k in range(len(S)) if k not in cuts]]]
        for k, ids in cuts.items():
            a, b = S[k]
            d = V[b, :2] - V[a, :2]
            row = [a, *sorted(ids, key=lambda i: float((V[i, :2] - V[a, :2]) @ d)), b]
            out.append(np.column_stack([row[:-1], row[1:]]))
        S = _tidy(np.vstack(out))
    raise ValueError("The break lines cross each other too often to make a ground.")


def _height(seg, q) -> float:
    d = seg[1, :2] - seg[0, :2]
    return float(seg[0, 2] + (seg[1, 2] - seg[0, 2]) * ((q - seg[0, :2]) @ d) / (d @ d))


def _not_sides(S, F, n) -> np.ndarray:
    """Which stretches are no side of a triangle."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    s = np.sort(S, axis=1)
    return ~np.isin(s[:, 0] * n + s[:, 1], e[:, 0] * n + e[:, 1])


def coded_lines(items, codes, longest=None) -> list:
    """The survey points with each of *codes*, joined in the order they were measured: [(M, 3)]. *items*: things with
    xyz and codes (survey/model.py SurveyPoints). A step longer than *longest* starts a new line."""
    out = []
    for s in items:
        P = np.asarray(s.xyz, float).reshape(-1, 3)
        C = np.array([str(c).strip() for c in s.codes] + [""] * (len(P) - len(s.codes)), dtype=object)
        for code in codes:
            Q = P[np.flatnonzero(C[:len(P)] == code)]
            if len(Q) < 2:
                continue
            step = np.hypot(*np.diff(Q[:, :2], axis=0).T)
            at = np.flatnonzero(step > longest) + 1 if longest else []
            out += [part for part in np.split(Q, at) if len(part) > 1]
    return out
