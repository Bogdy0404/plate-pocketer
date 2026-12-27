from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
from shapely import prepare
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from pocketer.models import OptimizeRequest, Plate2D


def _extract_polygons(geom) -> tuple[list[Polygon], list[tuple[np.ndarray, np.ndarray, float]]]:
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


def _sample_ring(ring_coords, spacing: float) -> list[tuple[float, float]]:
    pts = list(ring_coords)
    if len(pts) < 3:
        return []
    out: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        seg_len = float(np.hypot(x2 - x1, y2 - y1))
        if seg_len < 1e-3:
            continue
        n = max(1, int(np.ceil(seg_len / spacing)))
        for k in range(n):
            t = k / n
            out.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    return out


def _deduplicate_pts(pts: list[tuple[float, float]], min_dist: float) -> np.ndarray:
    kept: list[tuple[float, float]] = []
    min_d2 = min_dist**2
    for x, y in pts:
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_d2 for kx, ky in kept):
            kept.append((x, y))
    return np.array(kept, dtype=np.float64) if kept else np.empty((0, 2), dtype=np.float64)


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
) -> list[Polygon]:
    """Generează buzunare triunghiulare CNC curate cu grosimea nervurilor adaptată din FEA."""
    cell = req.cell_size_mm
    cfg_by_id = {c.id: c for c in req.holes}

    # 1. Mai întâi găurile mici/medii (șuruburi, rulmenți) — ele sunt nodurile structurale reale
    hole_anchors: list[tuple[float, float]] = []
    large_holes = []
    for h in plate.holes:
        cfg = cfg_by_id.get(h.id)
        if cfg and cfg.role == "ignore":
            continue
        if h.radius_eq > 9.5:
            large_holes.append(h)
        else:
            hole_anchors.append((h.cx, h.cy))

    # 2. Pentru decupaje mari (ex. motoare), adăugăm puncte pe inel DOAR unde nu există deja șuruburi vecine
    ring_anchors: list[tuple[float, float]] = []
    bolt_clear_d2 = max(18.0, cell * 0.45) ** 2
    for h in large_holes:
        cfg = cfg_by_id.get(h.id)
        margin = cfg.margin_mm if (cfg and cfg.margin_mm is not None) else req.default_hole_margin_mm
        ring_r = h.radius_eq + margin
        n_ring = max(6, int(np.ceil(2.0 * np.pi * ring_r / max(cell * 0.85, 24.0))))
        for k in range(n_ring):
            ang = 2.0 * np.pi * k / n_ring
            px, py = h.cx + ring_r * np.cos(ang), h.cy + ring_r * np.sin(ang)
            if all((px - bx) ** 2 + (py - by) ** 2 >= bolt_clear_d2 for bx, by in hole_anchors):
                ring_anchors.append((px, py))

    # 3. Ancore pe conturul interior al peretelui exterior
    perim_anchors: list[tuple[float, float]] = []
    inner_outer = plate.outer.buffer(-req.wall_margin_mm)
    for poly in _extract_polygons(inner_outer):
        perim_anchors.extend(_sample_ring(poly.exterior.coords, spacing=cell))

    base_pts = _deduplicate_pts(
        [*hole_anchors, *ring_anchors, *perim_anchors],
        min_dist=max(10.0, cell * 0.28),
    )

    # 4. Puncte interioare pe grilă triunghiulară centrată în zonele deschise
    minx, miny, maxx, maxy = plate.outer.bounds
    cx_mid, cy_mid = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    dy = cell * np.sqrt(3.0) / 2.0
    n_rows = int(np.ceil((maxy - miny) / dy)) + 2
    n_cols = int(np.ceil((maxx - minx) / cell)) + 2

    safe_interior = design_geom.buffer(-cell * 0.25)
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

    all_pts = (
        np.vstack([base_pts, np.array(interior_pts, dtype=np.float64)])
        if interior_pts
        else base_pts
    )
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

    edges: list[tuple[LineString, float]] = []
    raw_stresses: list[float] = []
    for u, v in edge_set:
        p1, p2 = all_pts[u], all_pts[v]
        seg = LineString([(p1[0], p1[1]), (p2[0], p2[1])])
        if seg.length < 1e-2 or seg.length > cell * 2.4:
            continue
        if not outer_cov.covers(seg):
            continue
        if large_union is not None and large_union.contains(seg.interpolate(0.5, normalized=True)):
            continue
        s = _sample_edge_stress(p1, p2, vm_grid, in_plate, x0, y0, res)
        edges.append((seg, s))
        raw_stresses.append(s)

    if not edges:
        return [], []

    s_arr = np.array(raw_stresses, dtype=np.float64)
    s_hi = max(float(np.percentile(s_arr, 95.0)), float(s_arr.max()), 1e-12)
    s_norm = np.clip(s_arr / s_hi, 0.0, 1.0)

    # 6. Îngroșare adaptivă din FEA (garantat minim +75% pe căile de forță) + filtrare buzunare minuscule
    r_fillet = req.endmill_diameter_mm / 2.0 + 0.55
    min_inscribed_r = req.endmill_diameter_mm * 0.85
    min_pocket_area = max(np.pi * (req.endmill_diameter_mm * 1.65) ** 2, 75.0)
    max_rib = min(req.min_rib_mm * 3.2, cell * 0.44)
    target_area = (req.target_mass_pct / 100.0) * plate_shape.area

    def build_pockets(beta: float) -> tuple[list[Polygon], float, list[tuple[np.ndarray, np.ndarray, float]]]:
        rib_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
        rib_geoms = []
        for (seg, _), sn in zip(edges, s_norm):
            w_rib = float(min(max_rib, req.min_rib_mm + beta * (sn**0.8)))
            c0, c1 = seg.coords[0], seg.coords[-1]
            rib_specs.append((np.array(c0, dtype=np.float64), np.array(c1, dtype=np.float64), w_rib))
            rib_geoms.append(seg.buffer(0.5 * w_rib, cap_style="round", quad_segs=8))
        ribs = unary_union(rib_geoms)
        raw_void = design_geom.difference(ribs)
        cnc_void = raw_void.buffer(-r_fillet, join_style="round", quad_segs=16).buffer(
            r_fillet, join_style="round", quad_segs=16
        )
        cnc_void = cnc_void.intersection(design_geom)

        pockets: list[Polygon] = []
        for poly in _extract_polygons(cnc_void):
            # Elimină buzunarele minuscule sau fantele înguste inutile la CNC
            if poly.area < min_pocket_area or poly.buffer(-min_inscribed_r).is_empty:
                continue
            valid_holes = [ring for ring in poly.interiors if Polygon(ring).area >= 25.0]
            clean = Polygon(poly.exterior, valid_holes).simplify(0.06, preserve_topology=True)
            for p in _extract_polygons(clean):
                if p.area >= min_pocket_area:
                    pockets.append(p)
        kept_area = plate_shape.area - sum(p.area for p in pockets)
        return pockets, kept_area, rib_specs

    beta_min = 0.75 * req.min_rib_mm
    hi = max(beta_min, (max_rib - req.min_rib_mm) * 1.4)
    best_pockets, best_area, best_ribs = build_pockets(beta_min)

    if best_area < target_area and hi > beta_min + 0.1:
        lo = beta_min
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
