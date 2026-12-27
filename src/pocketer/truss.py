from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
from shapely import prepare
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from pocketer.models import OptimizeRequest, Plate2D


def _extract_polygons(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub))
        return out
    return []


def _sample_ring_arclength(ring_coords, spacing: float) -> list[tuple[float, float]]:
    """Eșantionează conturul pe lungime de arc (fără aglomerare pe arce/curbe) păstrând colțurile reale."""
    line = LineString(ring_coords)
    total_len = float(line.length)
    if total_len < 1e-3:
        return []

    step = min(2.0, max(0.75, spacing / 12.0))
    n_scan = max(24, int(np.ceil(total_len / step)))
    s_vals = np.linspace(0.0, total_len, n_scan, endpoint=False)
    win = min(3.5, total_len * 0.04)

    angles = np.zeros(n_scan, dtype=np.float64)
    for i, s in enumerate(s_vals):
        p_prev = line.interpolate((s - win) % total_len)
        p_cur = line.interpolate(s)
        p_next = line.interpolate((s + win) % total_len)
        v1 = np.array([p_cur.x - p_prev.x, p_cur.y - p_prev.y])
        v2 = np.array([p_next.x - p_cur.x, p_next.y - p_cur.y])
        n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angles[i] = float(np.degrees(np.arccos(cos_a)))

    # Extragem colțurile reale (maxime locale > 38°), separate la distanță rezonabilă
    min_sep = max(8.0, min(spacing * 0.35, 18.0))
    order = np.argsort(angles)[::-1]
    corner_s: list[float] = []
    for idx in order:
        if angles[idx] < 38.0:
            break
        s_cand = float(s_vals[idx])
        if all(min(abs(s_cand - cs), total_len - abs(s_cand - cs)) >= min_sep for cs in corner_s):
            corner_s.append(s_cand)

    corner_s.sort()
    out_s: list[float] = []
    if not corner_s:
        n_pts = max(6, int(round(total_len / spacing)))
        out_s = list(np.linspace(0.0, total_len, n_pts, endpoint=False))
    else:
        for k, s_start in enumerate(corner_s):
            s_end = corner_s[k + 1] if k + 1 < len(corner_s) else corner_s[0] + total_len
            span = s_end - s_start
            n_sub = max(1, int(round(span / spacing)))
            for j in range(n_sub):
                out_s.append((s_start + span * j / n_sub) % total_len)

    return [(float(p.x), float(p.y)) for p in (line.interpolate(s) for s in out_s)]


def _deduplicate_tagged(
    pts: list[tuple[float, float, bool]], min_dist: float
) -> tuple[np.ndarray, list[bool]]:
    kept_xy: list[tuple[float, float]] = []
    kept_hole: list[bool] = []
    min_d2 = min_dist**2
    for x, y, is_hole in pts:
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_d2 for kx, ky in kept_xy):
            kept_xy.append((x, y))
            kept_hole.append(is_hole)
    if not kept_xy:
        return np.empty((0, 2), dtype=np.float64), []
    return np.array(kept_xy, dtype=np.float64), kept_hole


def _sample_edge_stress(
    p1: np.ndarray,
    p2: np.ndarray,
    vm_grid: np.ndarray,
    in_plate: np.ndarray,
    x0: float,
    y0: float,
    res: float,
) -> float:
    nely, nelx = vm_grid.shape
    ts = np.linspace(0.1, 0.9, 9)
    xs = p1[0] + ts * (p2[0] - p1[0])
    ys = p1[1] + ts * (p2[1] - p1[1])
    ix = np.clip(np.floor((xs - x0) / res).astype(int), 0, nelx - 1)
    iy = np.clip(np.floor((ys - y0) / res).astype(int), 0, nely - 1)
    valid = in_plate[iy, ix]
    if not valid.any():
        return 0.0
    return float(np.percentile(vm_grid[iy[valid], ix[valid]], 75.0))


def generate_adaptive_truss_pockets(
    plate: Plate2D,
    req: OptimizeRequest,
    plate_shape: Polygon,
    keepout_geom: Polygon,
    design_geom: Polygon,
    vm_grid: np.ndarray,
    in_plate: np.ndarray,
    x0: float,
    y0: float,
    res: float,
) -> tuple[list[Polygon], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Ground-Structure Adaptive Truss ghidat de FEA (îngroașă căile de forță și elimină nervurile inutile)."""
    minx, miny, maxx, maxy = plate.outer.bounds
    plate_min_dim = min(maxx - minx, maxy - miny)
    # Pe plăci compacte, adaptăm pasul efectiv ca să rămână proporțional cu geometria
    cell = min(req.cell_size_mm, max(22.0, plate_min_dim * 0.95))
    cfg_by_id = {c.id: c for c in req.holes}

    # 1. Nodurile structurale din găuri (au prioritate maximă la deduplicare)
    hole_anchors: list[tuple[float, float, bool]] = []
    large_holes = []
    for h in plate.holes:
        cfg = cfg_by_id.get(h.id)
        if cfg and cfg.role == "ignore":
            continue
        if h.radius_eq > 9.5:
            large_holes.append(h)
        else:
            hole_anchors.append((h.cx, h.cy, True))

    # 2. Ancore pe inelul decupajelor mari (ex. motoare) doar departe de șuruburi
    ring_anchors: list[tuple[float, float, bool]] = []
    bolt_clear_d2 = max(16.0, cell * 0.45) ** 2
    for h in large_holes:
        cfg = cfg_by_id.get(h.id)
        margin = cfg.margin_mm if (cfg and cfg.margin_mm is not None) else req.default_hole_margin_mm
        ring_r = h.radius_eq + margin
        n_ring = max(6, int(np.ceil(2.0 * np.pi * ring_r / max(cell * 0.85, 22.0))))
        for k in range(n_ring):
            ang = 2.0 * np.pi * k / n_ring
            px, py = h.cx + ring_r * np.cos(ang), h.cy + ring_r * np.sin(ang)
            if all((px - bx) ** 2 + (py - by) ** 2 >= bolt_clear_d2 for bx, by, _ in hole_anchors):
                ring_anchors.append((px, py, False))

    # 3. Ancore pe perimetru eșantionate pe lungime de arc (rezolvă plăcile curbe din STEP)
    perim_anchors: list[tuple[float, float, bool]] = []
    inner_outer = plate.outer.buffer(-req.wall_margin_mm)
    for poly in _extract_polygons(inner_outer):
        for px, py in _sample_ring_arclength(poly.exterior.coords, spacing=cell):
            perim_anchors.append((px, py, False))

    base_pts, base_is_hole = _deduplicate_tagged(
        [*hole_anchors, *ring_anchors, *perim_anchors],
        min_dist=max(8.0, min(cell * 0.35, 16.0)),
    )

    # 4. Puncte interioare pe grilă triunghiulară în zonele largi deschise
    cx_mid, cy_mid = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    dy = cell * np.sqrt(3.0) / 2.0
    n_rows = int(np.ceil((maxy - miny) / dy)) + 2
    n_cols = int(np.ceil((maxx - minx) / cell)) + 2

    safe_interior = design_geom.buffer(-cell * 0.28)
    prepare(safe_interior)
    interior_pts: list[tuple[float, float]] = []
    min_sep2 = (cell * 0.62) ** 2

    for r_i in range(-n_rows // 2, n_rows // 2 + 1):
        y = cy_mid + r_i * dy
        x_shift = (0.5 * cell) if (r_i % 2 != 0) else 0.0
        for c_i in range(-n_cols // 2, n_cols // 2 + 1):
            x = cx_mid + c_i * cell + x_shift
            if not safe_interior.contains(Point(x, y)):
                continue
            if len(base_pts) > 0:
                d2 = np.min((base_pts[:, 0] - x) ** 2 + (base_pts[:, 1] - y) ** 2)
                if d2 < min_sep2:
                    continue
            interior_pts.append((x, y))

    if interior_pts:
        all_pts = np.vstack([base_pts, np.array(interior_pts, dtype=np.float64)])
        is_hole_node = [*base_is_hole, *([False] * len(interior_pts))]
    else:
        all_pts = base_pts
        is_hole_node = base_is_hole

    if len(all_pts) < 4:
        return [], []

    # 5. Triangulare Delaunay + filtrare muchii valide
    tri = Delaunay(all_pts)
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in tri.simplices:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_set.add((int(min(u, v)), int(max(u, v))))

    outer_cov = plate.outer.buffer(1.0)
    prepare(outer_cov)
    large_union = unary_union([h.polygon for h in large_holes]) if large_holes else None
    if large_union is not None:
        prepare(large_union)

    edges: list[tuple[int, int, LineString, float]] = []
    raw_stresses: list[float] = []
    for u, v in edge_set:
        p1, p2 = all_pts[u], all_pts[v]
        seg = LineString([(p1[0], p1[1]), (p2[0], p2[1])])
        if seg.length < 1e-2 or seg.length > cell * 2.5:
            continue
        if not outer_cov.covers(seg):
            continue
        if large_union is not None and large_union.contains(seg.interpolate(0.5, normalized=True)):
            continue
        s = _sample_edge_stress(p1, p2, vm_grid, in_plate, x0, y0, res)
        edges.append((u, v, seg, s))
        raw_stresses.append(s)

    if not edges:
        return [], []

    s_arr = np.array(raw_stresses, dtype=np.float64)
    s_hi = max(float(np.percentile(s_arr, 95.0)), float(s_arr.max()), 1e-12)
    s_norm = np.clip(s_arr / s_hi, 0.0, 1.0)

    # Protejăm cele mai solicitate 2 nervuri ale fiecărei găuri (ca nicio gaură să nu rămână flotantă)
    incident: dict[int, list[int]] = {}
    for ei, (u, v, _, _) in enumerate(edges):
        incident.setdefault(u, []).append(ei)
        incident.setdefault(v, []).append(ei)

    protected: set[int] = set()
    for node_idx, is_h in enumerate(is_hole_node):
        if is_h and node_idx in incident:
            top_e = sorted(incident[node_idx], key=lambda idx: s_norm[idx], reverse=True)[:2]
            protected.update(top_e)

    # 6. Parametri CNC realiști după diametrul frezei
    r_fillet = req.endmill_diameter_mm / 2.0 + 0.35
    min_inscribed_r = req.endmill_diameter_mm * 0.60
    min_pocket_area = max(np.pi * (req.endmill_diameter_mm * 1.15) ** 2, 32.0)
    max_rib = min(req.min_rib_mm * 3.0, cell * 0.42)
    target_area = (req.target_mass_pct / 100.0) * plate_shape.area

    def build_pockets(
        beta: float, drop_thresh: float = 0.0
    ) -> tuple[list[Polygon], float, list[tuple[np.ndarray, np.ndarray, float]]]:
        rib_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
        rib_geoms = []
        for ei, (_, _, seg, _) in enumerate(edges):
            sn = float(s_norm[ei])
            if drop_thresh > 0.0 and ei not in protected and sn < drop_thresh:
                continue
            w_rib = float(min(max_rib, req.min_rib_mm + beta * (sn**0.8)))
            c0, c1 = seg.coords[0], seg.coords[-1]
            rib_specs.append((np.array(c0, dtype=np.float64), np.array(c1, dtype=np.float64), w_rib))
            rib_geoms.append(seg.buffer(0.5 * w_rib, cap_style="round", quad_segs=8))

        ribs = unary_union(rib_geoms) if rib_geoms else Polygon()
        raw_void = design_geom.difference(ribs)
        cnc_void = raw_void.buffer(-r_fillet, join_style="round", quad_segs=16).buffer(
            r_fillet, join_style="round", quad_segs=16
        )
        cnc_void = cnc_void.intersection(design_geom)

        pockets: list[Polygon] = []
        for poly in _extract_polygons(cnc_void):
            if poly.area < min_pocket_area or poly.buffer(-min_inscribed_r).is_empty:
                continue
            valid_holes = [ring for ring in poly.interiors if Polygon(ring).area >= 20.0]
            clean = Polygon(poly.exterior, valid_holes).simplify(0.06, preserve_topology=True)
            for p in _extract_polygons(clean):
                if p.area >= min_pocket_area:
                    pockets.append(p)
        kept_area = plate_shape.area - sum(p.area for p in pockets)
        return pockets, kept_area, rib_specs

    # 7. Evaluare: îngroșăm nervurile pe căile de forță dacă avem buget, sau tăiem nervurile moarte dacă suntem peste țintă
    best_pockets, best_area, best_ribs = build_pockets(0.0, 0.0)

    if best_area < target_area:
        lo, hi = 0.0, max(0.0, (max_rib - req.min_rib_mm) * 1.4)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            p_cand, a_cand, r_cand = build_pockets(mid, 0.0)
            if abs(a_cand - target_area) < abs(best_area - target_area):
                best_pockets, best_area, best_ribs = p_cand, a_cand, r_cand
            if a_cand < target_area:
                lo = mid
            else:
                hi = mid
    elif best_area > target_area * 1.04:
        # Placă densă/mică: eliminăm progresiv nervurile neîncărcate ca să deschidem buzunare curate
        lo, hi = 0.0, 0.72
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            p_cand, a_cand, r_cand = build_pockets(0.0, mid)
            if abs(a_cand - target_area) < abs(best_area - target_area):
                best_pockets, best_area, best_ribs = p_cand, a_cand, r_cand
            if a_cand > target_area:
                lo = mid
            else:
                hi = mid

    return best_pockets, best_ribs


def generate_fea_isogrid_pockets(
    plate: Plate2D,
    req: OptimizeRequest,
    plate_shape: Polygon,
    design_geom: Polygon,
    vm_grid: np.ndarray,
    in_plate: np.ndarray,
    x0: float,
    y0: float,
    res: float,
) -> tuple[list[Polygon], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Rețea isogrid echilaterală (0°, ±60°) cu grosimea nervurilor adaptată din stresul FEA."""
    s = req.cell_size_mm
    dy = s * np.sqrt(3.0) / 2.0
    minx, miny, maxx, maxy = plate.outer.bounds
    cx_mid, cy_mid = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    n_rows = int(np.ceil((maxy - miny) / dy)) + 4
    n_cols = int(np.ceil((maxx - minx) / s)) + 4
    r_min, r_max = -n_rows // 2, n_rows // 2 + 1
    c_min, c_max = -n_cols // 2, n_cols // 2 + 1

    def node_xy(r: int, c: int) -> np.ndarray:
        x_off = 0.5 * s if (r % 2 != 0) else 0.0
        return np.array([cx_mid + c * s + x_off, cy_mid + r * dy], dtype=np.float64)

    prepare(design_geom)
    edges: list[tuple[LineString, np.ndarray, np.ndarray, float]] = []
    raw_stresses: list[float] = []

    for r in range(r_min, r_max):
        for c in range(c_min, c_max):
            p1 = node_xy(r, c)
            neighbors = [(r, c + 1)]
            if r % 2 == 0:
                neighbors.extend([(r + 1, c - 1), (r + 1, c)])
            else:
                neighbors.extend([(r + 1, c), (r + 1, c + 1)])

            for nr, nc in neighbors:
                p2 = node_xy(nr, nc)
                seg = LineString([(p1[0], p1[1]), (p2[0], p2[1])])
                if not design_geom.intersects(seg):
                    continue
                stress = _sample_edge_stress(p1, p2, vm_grid, in_plate, x0, y0, res)
                edges.append((seg, p1, p2, stress))
                raw_stresses.append(stress)

    if not edges:
        return [], []

    s_arr = np.array(raw_stresses, dtype=np.float64)
    s_hi = max(float(np.percentile(s_arr, 95.0)), float(s_arr.max()), 1e-12)
    s_norm = np.clip(s_arr / s_hi, 0.0, 1.0)

    r_fillet = req.endmill_diameter_mm / 2.0 + 0.35
    min_inscribed_r = req.endmill_diameter_mm * 0.60
    min_pocket_area = max(np.pi * (req.endmill_diameter_mm * 1.15) ** 2, 32.0)
    max_rib = min(req.min_rib_mm * 2.8, s * 0.40)
    target_area = (req.target_mass_pct / 100.0) * plate_shape.area

    def build_pockets(
        beta: float,
    ) -> tuple[list[Polygon], float, list[tuple[np.ndarray, np.ndarray, float]]]:
        rib_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
        rib_geoms = []
        for (seg, p1, p2, _), sn in zip(edges, s_norm):
            w_rib = float(min(max_rib, req.min_rib_mm + beta * (sn**0.85)))
            rib_specs.append((p1, p2, w_rib))
            rib_geoms.append(seg.buffer(0.5 * w_rib, cap_style="round", quad_segs=8))

        ribs = unary_union(rib_geoms)
        raw_void = design_geom.difference(ribs)
        cnc_void = raw_void.buffer(-r_fillet, join_style="round", quad_segs=16).buffer(
            r_fillet, join_style="round", quad_segs=16
        )
        cnc_void = cnc_void.intersection(design_geom)

        pockets: list[Polygon] = []
        for poly in _extract_polygons(cnc_void):
            if poly.area < min_pocket_area or poly.buffer(-min_inscribed_r).is_empty:
                continue
            valid_holes = [ring for ring in poly.interiors if Polygon(ring).area >= 20.0]
            clean = Polygon(poly.exterior, valid_holes).simplify(0.06, preserve_topology=True)
            for p in _extract_polygons(clean):
                if p.area >= min_pocket_area:
                    pockets.append(p)
        kept_area = plate_shape.area - sum(p.area for p in pockets)
        return pockets, kept_area, rib_specs

    best_pockets, best_area, best_ribs = build_pockets(0.0)
    if best_area < target_area:
        lo, hi = 0.0, max(0.0, (max_rib - req.min_rib_mm) * 1.5)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            p_cand, a_cand, r_cand = build_pockets(mid)
            if abs(a_cand - target_area) < abs(best_area - target_area):
                best_pockets, best_area, best_ribs = p_cand, a_cand, r_cand
            if a_cand < target_area:
                lo = mid
            else:
                hi = mid

    return best_pockets, best_ribs
