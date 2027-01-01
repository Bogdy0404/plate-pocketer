from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _clean_ring(coords: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for c in coords:
        x, y = float(c[0]), float(c[1])
        if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 1e-5:
            pts.append((x, y))
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-5:
        pts.pop()
    return pts


def _fit_full_circle(pts: list[tuple[float, float]], tol: float = 0.03) -> tuple[float, float, float] | None:
    if len(pts) < 12:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    rs = np.hypot(arr[:, 0] - cx, arr[:, 1] - cy)
    r = float(rs.mean())
    if r < 0.3 or float(np.max(np.abs(rs - r))) > tol:
        return None
    return cx, cy, r


def _fit_line(pts: list[tuple[float, float]], i: int, j: int, line_tol: float) -> bool:
    x0, y0 = pts[i]
    x1, y1 = pts[j]
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return False
    inv_l = 1.0 / length
    ux, uy = dx * inv_l, dy * inv_l
    prev_t = 0.0
    for k in range(i + 1, j):
        px, py = pts[k][0] - x0, pts[k][1] - y0
        t = px * ux + py * uy
        perp = abs(px * uy - py * ux)
        if perp > line_tol or t < prev_t - 1e-4 or t > length + 1e-4:
            return False
        prev_t = t
    return True


def _fit_arc_bulge(
    pts: list[tuple[float, float]],
    i: int,
    j: int,
    arc_tol: float,
) -> float | None:
    """Calculează DXF bulge = tan(theta/4) garantând deviație <= arc_tol și la vârfuri, și la mijlocul coardelor."""
    if j - i < 3:
        return None

    ax, ay = pts[i]
    bx, by = pts[(i + j) // 2]
    cx, cy = pts[j]

    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None

    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    if r < 0.4 or r > 400.0:
        return None

    two_pi = 2.0 * math.pi
    a0 = math.atan2(ay - uy, ax - ux)
    am = math.atan2(by - uy, bx - ux)
    a1 = math.atan2(cy - uy, cx - ux)

    dm_ccw = (am - a0) % two_pi
    d1_ccw = (a1 - a0) % two_pi
    theta = d1_ccw if dm_ccw < d1_ccw else -(two_pi - d1_ccw)

    abs_theta = abs(theta)
    if abs_theta < math.radians(6.0) or abs_theta > math.radians(200.0):
        return None

    sagitta = r * (1.0 - math.cos(0.5 * abs_theta))
    if sagitta < 0.04:
        return None

    prev_d = 0.0
    for k in range(i, j):
        p_cur, p_nxt = pts[k], pts[k + 1]
        # Mijlocul fiecărei coarde trebuie să stea la <= arc_tol de cerc (împiedică curbarea laturilor drepte)
        mx = 0.5 * (p_cur[0] + p_nxt[0])
        my = 0.5 * (p_cur[1] + p_nxt[1])
        if abs(math.hypot(mx - ux, my - uy) - r) > arc_tol:
            return None
        if math.hypot(p_nxt[0] - p_cur[0], p_nxt[1] - p_cur[1]) > 1.4 * r:
            return None

        if k > i:
            pk_r = math.hypot(p_cur[0] - ux, p_cur[1] - uy)
            if abs(pk_r - r) > arc_tol:
                return None
            ak = math.atan2(p_cur[1] - uy, p_cur[0] - ux)
            dk = (ak - a0) % two_pi if theta > 0.0 else (a0 - ak) % two_pi
            if dk <= prev_d or dk >= abs_theta:
                return None
            prev_d = dk

    return math.tan(0.25 * theta)


def ring_to_xyb(
    coords: Sequence[Sequence[float]],
    line_tol: float = 0.015,
    arc_tol: float = 0.04,
) -> list[tuple[float, float, float]]:
    """Convertește un contur închis din segmente scurte în vârfuri DXF (x, y, bulge) cu arce G02/G03."""
    pts = _clean_ring(coords)
    n = len(pts)
    if n < 3:
        return [(x, y, 0.0) for x, y in pts]

    seg_lens = [
        math.hypot(pts[(k + 1) % n][0] - pts[k][0], pts[(k + 1) % n][1] - pts[k][1]) for k in range(n)
    ]
    start_idx = int(np.argmax(seg_lens))
    pts = pts[start_idx:] + pts[:start_idx]
    pts_closed = [*pts, pts[0]]

    out: list[tuple[float, float, float]] = []
    i = 0
    while i < n:
        best_line_j = i + 1
        for j in range(i + 2, n + 1):
            if _fit_line(pts_closed, i, j, line_tol):
                best_line_j = j
            else:
                break

        best_arc_j = -1
        best_bulge = 0.0
        for j in range(i + 3, n + 1):
            b = _fit_arc_bulge(pts_closed, i, j, arc_tol)
            if b is not None:
                best_arc_j = j
                best_bulge = b
            elif best_arc_j != -1 and j - best_arc_j >= 2:
                break

        if best_arc_j >= i + 3 and best_arc_j >= best_line_j + 2:
            out.append((pts_closed[i][0], pts_closed[i][1], best_bulge))
            i = best_arc_j
        else:
            out.append((pts_closed[i][0], pts_closed[i][1], 0.0))
            i = best_line_j

    return out


def add_arc_lwpolyline(
    msp,
    coords: Sequence[Sequence[float]],
    *,
    close: bool = True,
    dxfattribs: dict | None = None,
    allow_circle: bool = False,
    line_tol: float = 0.015,
    arc_tol: float = 0.04,
):
    """Adaugă în modelspace un LWPOLYLINE cu arce BULGE (G02/G03) sau CIRCLE nativ pentru găuri rotunde."""
    attrs = dict(dxfattribs or {})
    pts = _clean_ring(coords)
    if not pts:
        return None

    layer_name = str(attrs.get("layer", "")).upper()
    if allow_circle or "HOLE" in layer_name:
        circ = _fit_full_circle(pts, tol=0.03)
        if circ is not None:
            cx, cy, r = circ
            return msp.add_circle((cx, cy), r, dxfattribs=attrs)

    xyb = ring_to_xyb(pts, line_tol=line_tol, arc_tol=arc_tol)
    return msp.add_lwpolyline(xyb, format="xyb", close=close, dxfattribs=attrs)
